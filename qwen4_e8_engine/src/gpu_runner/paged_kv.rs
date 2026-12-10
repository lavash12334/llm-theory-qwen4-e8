use crate::loader::create_buffer;
use serde::Serialize;
use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use wgpu::BufferUsages as Usage;

pub(crate) const MAX_DENSE_SEQ: usize = 2048;
pub(super) const TARGET_LAYERS: usize = 10;
pub(super) const PAGE_TOKENS: usize = 64;
// Per KV head: 256 int8s + 8 fp16 scales, no alignment padding. Two heads,
// two planes (K/V). The shader stores scales together after each vector.
const VECTOR_BYTES: usize = 256 + 8 * 2;
pub(super) const ROW_BYTES: usize = 4 * VECTOR_BYTES;
pub(super) const LAYER_PAGE_BYTES: usize = PAGE_TOKENS * ROW_BYTES;
pub(super) const SHADER: &str = include_str!("../shaders/gpu_paged_kv.wgsl");
pub(super) const QK_ENTRY: &str = "paged_q8_qk_rope";
pub(super) const GQA_ENTRY: &str = "paged_q8_gqa";

#[derive(Clone, Copy)]
pub(super) struct Layout {
    pub(super) max_seq: usize,
    has_mtp: bool,
}

impl Layout {
    pub(super) fn new(max_seq: usize, has_mtp: bool) -> Self {
        assert!((1..=MAX_DENSE_SEQ).contains(&max_seq));
        Self { max_seq, has_mtp }
    }

    fn page_bytes(self) -> usize {
        (TARGET_LAYERS + usize::from(self.has_mtp)) * LAYER_PAGE_BYTES
    }

    pub(super) fn page_words(self) -> u32 {
        (self.page_bytes() / 4) as u32
    }

    pub(super) fn layer_words(layer: usize) -> u32 {
        (layer * LAYER_PAGE_BYTES / 4) as u32
    }

    fn gpu_bytes(self) -> usize {
        self.max_seq.div_ceil(PAGE_TOKENS) * self.page_bytes()
    }

    fn copy_span(self, page: usize, part: Part) -> (u64, u64) {
        assert!(page < self.max_seq / PAGE_TOKENS);
        let base = page * self.page_bytes();
        let target = TARGET_LAYERS * LAYER_PAGE_BYTES;
        match part {
            Part::Target => (base as u64, target as u64),
            Part::Mtp => {
                assert!(self.has_mtp);
                ((base + target) as u64, LAYER_PAGE_BYTES as u64)
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Part { Target, Mtp }

struct PendingPage {
    staging: wgpu::Buffer,
    ready: Receiver<Result<(), wgpu::BufferAsyncError>>,
}

#[derive(Default)]
struct Backing {
    // These are ordinary process RAM, not Vulkan's possibly device-local
    // "host visible" heap. Start empty and grow only for confirmed full pages.
    pages: Vec<Box<[u8]>>,
    pending: VecDeque<PendingPage>,
}

impl Backing {
    fn unsealed(&self, committed: usize) -> std::ops::Range<usize> {
        self.pages.len() + self.pending.len()..committed / PAGE_TOKENS
    }

    fn collect_ready(&mut self) -> Result<(), String> {
        while let Some(page) = self.pending.front() {
            match page.ready.try_recv() {
                Ok(result) => result.map_err(|e| format!("Cannot map Q8 KV page: {e}"))?,
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return Err("Q8 KV page readback was dropped".into()),
            }
            let page = self.pending.pop_front().unwrap();
            let slice = page.staging.slice(..);
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(page.staging.size() as usize)
                .map_err(|e| format!("Cannot allocate RAM for Q8 KV page: {e}"))?;
            bytes.extend_from_slice(&slice.get_mapped_range());
            page.staging.unmap();
            self.pages.push(bytes.into_boxed_slice());
        }
        Ok(())
    }

    fn seal(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, gpu: &wgpu::Buffer,
            layout: Layout, part: Part, end: usize) -> Result<(), String> {
        self.collect_ready()?;
        for page in self.unsealed(end) {
            let (src, size) = layout.copy_span(page, part);
            let staging = create_buffer(device, "Q8 KV page readback", size, Usage::COPY_DST | Usage::MAP_READ)
                .map_err(|e| format!("Cannot allocate Q8 KV page staging ({size} bytes): {e}"))?;
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("Seal Q8 KV page") });
            enc.copy_buffer_to_buffer(gpu, src, &staging, 0, size);
            queue.submit(Some(enc.finish()));
            let (tx, ready) = mpsc::channel();
            staging.slice(..).map_async(wgpu::MapMode::Read, move |result| { let _ = tx.send(result); });
            self.pending.push_back(PendingPage { staging, ready });
        }
        Ok(())
    }

    fn ram_bytes(&self) -> usize {
        self.pages.iter().map(|bytes| bytes.len()).sum()
    }
}

/// Dense / validation backend. The entire active prefix fits in a bounded GPU
/// pool, so shaders never access system RAM. Sealed pages are written back once
/// and retained for this request. Eviction/reload requires sparse selection.
pub(super) struct PagedKv {
    pub(super) layout: Layout,
    pub(super) gpu: wgpu::Buffer,
    target: Backing,
    mtp: Backing,
}

#[derive(Serialize)]
pub(crate) struct PagedKvReport {
    max_seq: usize,
    page_tokens: usize,
    gpu_bytes: usize,
    ram_bytes: usize,
    target_ram_pages: usize,
    mtp_ram_pages: usize,
}

impl PagedKv {
    pub(super) fn new(device: &wgpu::Device, layout: Layout) -> Result<Self, String> {
        let bytes = layout.gpu_bytes() as u64;
        if bytes > u64::from(device.limits().max_storage_buffer_binding_size) {
            return Err(format!("Q8 KV GPU pool ({bytes} bytes) exceeds the storage binding limit"));
        }
        let gpu = create_buffer(device, "paged Q8 KV GPU pool", bytes, Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST)
            .map_err(|e| format!("Cannot allocate Q8 KV GPU pool ({bytes} bytes): {e}"))?;
        eprintln!("[KV] Dense paged Q8_0: max_seq={}, {} tokens/page, {:.3} MiB GPU pool, RAM backing on seal",
            layout.max_seq, PAGE_TOKENS, bytes as f64 / 1048576.0);
        Ok(Self { layout, gpu, target: Backing::default(), mtp: Backing::default() })
    }

    pub(super) fn reset(&mut self) {
        self.target = Backing::default();
        self.mtp = Backing::default();
    }

    pub(super) fn truncate(&mut self, target: usize, mtp: usize) {
        // finish() drained the readbacks. The GPU pool is directly addressed;
        // only the sealed host copies have an explicit length to trim.
        debug_assert!(self.target.pending.is_empty() && self.mtp.pending.is_empty());
        self.target.pages.truncate(target / PAGE_TOKENS);
        self.mtp.pages.truncate(mtp / PAGE_TOKENS);
    }

    pub(super) fn checkpoint(&mut self, device: &wgpu::Device, queue: &wgpu::Queue,
                             target_end: usize, mtp_end: usize) -> Result<(), String> {
        assert!(mtp_end <= target_end && target_end <= self.layout.max_seq);
        self.target.seal(device, queue, &self.gpu, self.layout, Part::Target, target_end)?;
        if self.layout.has_mtp {
            self.mtp.seal(device, queue, &self.gpu, self.layout, Part::Mtp, mtp_end)?;
        }
        Ok(())
    }

    pub(super) fn finish(&mut self, device: &wgpu::Device) -> Result<PagedKvReport, String> {
        self.target.collect_ready()?;
        self.mtp.collect_ready()?;
        if !self.target.pending.is_empty() || !self.mtp.pending.is_empty() {
            // Usually prior forward/readback fences already delivered the maps.
            // Never wait per layer or per page. Drain once at request end.
            device.poll(wgpu::Maintain::Wait);
            self.target.collect_ready()?;
            self.mtp.collect_ready()?;
            if !self.target.pending.is_empty() || !self.mtp.pending.is_empty() {
                return Err("Q8 KV page readback did not complete".into());
            }
        }
        Ok(PagedKvReport {
            max_seq: self.layout.max_seq,
            page_tokens: PAGE_TOKENS,
            gpu_bytes: self.layout.gpu_bytes(),
            ram_bytes: self.target.ram_bytes() + self.mtp.ram_bytes(),
            target_ram_pages: self.target.pages.len(),
            mtp_ram_pages: self.mtp.pages.len(),
        })
    }
}

#[cfg(test)]
mod tests;
