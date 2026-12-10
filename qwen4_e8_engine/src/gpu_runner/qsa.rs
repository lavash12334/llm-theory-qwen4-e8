//! Opt-in sparse GQA. Keep a logical prefix resident per layer when possible,
//! then use a CPU-managed hot pool to fetch selected host-backed rows.

mod prefix;
mod ram;
mod sparse;

use super::paged_kv::{self, PAGE_TOKENS, ROW_BYTES};
use super::qsa_index::{self, Index, GROUP, TOP};
use super::qsa_index::hot::{GpuSlots, SlotTable, LANE_ROWS, MAP_WORDS, RECORD_BYTES};
use super::qsa_index::resident::{ResidentMap, RESIDENT_ROWS};
use super::{GpuRunner, LayerOp, MtpPass, OpCmd, RecursiveHead, VerifierKernels, MAX_BATCH, OFF_ATTN_CORE,
    OFF_QKV_ACT, OFF_Q_ROT, OPS_STRIDE, QSA_PREFILL_BATCH};
use crate::loader::{create_buffer, GpuAllocError};
use prefix::PrefixBatch;
use ram::{Backing, Format};
use serde::Serialize;
use std::{collections::HashMap, num::NonZeroU64, ops::Range, sync::mpsc};
use wgpu::BufferUsages as Usage;

pub(crate) const DEFAULT_QSA_SEQ: usize = 32768;
pub(crate) const MAX_QSA_SEQ: usize = 524288;
pub(crate) const EXPERIMENTAL_QSA_SEQ: usize = 1048576;
pub(crate) const DEFAULT_QSA_RAM_MB: usize = 4096;
pub(super) const PROJECTION: u32 = super::OFF_QKV_RAW; // Unused at full-attention layers.
const MIB: usize = 1024 * 1024;
const RAM_HEADROOM: usize = 256 * MIB;
const KV_BATCH_BYTES: usize = QSA_PREFILL_BATCH * ROW_BYTES;
const _: () = assert!(RESIDENT_ROWS * (paged_kv::TARGET_LAYERS + 1) <= (1 << 16)); // Packed GQA slot cache.

pub(super) struct Qsa {
    max_seq: usize,
    ram_budget: usize,
    ram_format: Format,
    kv_backing: Backing,
    layer_norms: Vec<[u32; 2]>,
    pages: Vec<ram::RamPages>,
    index: Index,
    hot: GpuSlots,
    hot_capacity: usize,
    slots: Vec<SlotTable>,
    prefix_mapped: Vec<bool>,
    resident_map: Option<ResidentMap>,
    new_rows: wgpu::Buffer,
    readback: wgpu::Buffer,
    staging: wgpu::Buffer,
    gqa_op: wgpu::Buffer,
    qk: [wgpu::ComputePipeline; 2],
    gqa: wgpu::ComputePipeline,
    prefix_gqa: Option<wgpu::ComputePipeline>,
    write_group: wgpu::BindGroup,
    gqa_group: wgpu::BindGroup,
    traffic: Traffic,
}

#[derive(Default, Clone, Copy, Serialize)]
struct Traffic {
    scored_batches: usize,
    resident_scored_batches: usize,
    split_batches: usize,
    wide_prefill_batches: usize,
    reordered_batches: usize,
    sparse_staging_batches: usize,
    prefix_readbacks: usize, // One readback per resident prefix graph, not per layer.
    selected_rows: usize, // Deduplicated within CPU-planned or dense dispatches only.
    hit_rows: usize,
    evicted_rows: usize,
    upload_rows: usize,
    upload_kv_bytes: usize,
    upload_total_bytes: usize, // Scatter/GQA payload + slot IDs + lane maps + GQA uniforms.
    gpu_local_rows: usize,
    readback_kv_bytes: usize, // Newly packed rows only, including tentative.
    readback_indices_bytes: usize,
}

#[derive(Serialize)]
pub(crate) struct QsaReport {
    max_seq: usize,
    page_tokens: usize,
    hot_rows: usize,
    hot_bytes: usize,
    hot_pools: usize,
    compact_key_bytes: usize,
    index_bytes: usize,
    ram_bytes: usize,
    file_bytes: usize,
    ram_budget_bytes: usize,
    kv_backing: Backing,
    ram_format: Format,
    target_full_pages: usize,
    mtp_full_pages: usize,
    #[serde(flatten)]
    traffic: Traffic,
}

fn shader() -> String {
    format!("{}\n{}", paged_kv::SHADER, include_str!("../shaders/gpu_qsa.wgsl"))
}

struct PageRam {
    physical: usize,
    commit: usize,
}

impl PageRam {
    fn admission_capacity(&self) -> usize { self.physical.min(self.commit).saturating_sub(RAM_HEADROOM) }

    // Once admitted, clean mmap model/Engram pages can be reclaimed as KV
    // pages grow. A transient physical dip must not abort the request or
    // change its quantization; keep commit headroom for actual allocations.
    fn growth_capacity(&self) -> usize { self.commit.saturating_sub(RAM_HEADROOM) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StoreMode { Auto, Ram, File }

impl StoreMode {
    fn from_env() -> Result<Self, String> {
        use std::env::VarError::NotPresent;
        match std::env::var("QWEN4_QSA_KV_STORE") {
            Err(NotPresent) => Ok(Self::Auto),
            Ok(value) if value == "auto" => Ok(Self::Auto),
            Ok(value) if value == "ram" => Ok(Self::Ram),
            Ok(value) if value == "file" => Ok(Self::File),
            _ => Err("QWEN4_QSA_KV_STORE expects auto, ram or file".into()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Admission {
    format: Format,
    mtp: bool,
    backing: Backing,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct RamPrefix {
    format: Format,
    mapped_layers: u16,
}

#[cfg(windows)]
fn available_page_ram() -> Result<PageRam, String> {
    #[repr(C)]
    struct MemoryStatus {
        len: u32, load: u32, total_phys: u64, avail_phys: u64, total_commit: u64, avail_commit: u64, rest: [u64; 3],
    }
    #[link(name = "kernel32")]
    extern "system" { fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32; }
    let mut status = MemoryStatus { len: std::mem::size_of::<MemoryStatus>() as u32, load: 0,
        total_phys: 0, avail_phys: 0, total_commit: 0, avail_commit: 0, rest: [0; 3] };
    // SAFETY: writable, correctly sized MEMORYSTATUSEX with dwLength set.
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
        return Err(format!("Cannot query available QSA RAM: {}", std::io::Error::last_os_error()));
    }
    Ok(PageRam { physical: status.avail_phys as usize, commit: status.avail_commit as usize })
}

#[cfg(not(windows))]
fn available_page_ram() -> Result<PageRam, String> { Ok(PageRam { physical: usize::MAX, commit: usize::MAX }) }

fn mapped(device: &wgpu::Device, buffer: &wgpu::Buffer, bytes: usize, mode: wgpu::MapMode)
    -> Result<(), String>
{
    let (tx, rx) = mpsc::channel();
    buffer.slice(..bytes as u64).map_async(mode, move |result| { let _ = tx.send(result); });
    device.poll(wgpu::Maintain::Wait);
    rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("Cannot map QSA staging: {e}"))
}

impl Qsa {
    pub(super) fn new(device: &wgpu::Device, state: &wgpu::Buffer, fp: &wgpu::Buffer, ops: &wgpu::Buffer,
        new_rows: wgpu::Buffer, max_seq: usize, ram_budget: usize, layer_norms: Vec<[u32; 2]>) -> Result<Self, GpuAllocError>
    {
        let layers = layer_norms.len();
        assert!((paged_kv::TARGET_LAYERS..=paged_kv::TARGET_LAYERS + 1).contains(&layers));
        let index = Index::new(device, state, fp, max_seq, layers)?;
        let readback = buffer(device, "QSA KV rows and selected IDs or argmax",
            (QSA_PREFILL_BATCH * TOP * 4 + KV_BATCH_BYTES).max(layers * KV_BATCH_BYTES + MAX_BATCH * 4),
            Usage::MAP_READ | Usage::COPY_DST)?;
        let staging = buffer(device, "QSA reusable miss and map staging", sparse::STAGING_BYTES,
            Usage::MAP_WRITE | Usage::COPY_SRC)?;
        let gqa_op = buffer(device, "QSA GQA ops", (1 + layers) * OPS_STRIDE as usize, Usage::UNIFORM | Usage::COPY_DST)?;
        let preferred = if std::env::var("QWEN4_QSA_RESIDENT").as_deref() == Ok("0") {
            LANE_ROWS
        } else { max_seq.clamp(LANE_ROWS, RESIDENT_ROWS) };
        let (hot, hot_capacity, pools) = allocate_hot(device, preferred, layers)?;
        let resident_map = (hot_capacity > LANE_ROWS).then(|| ResidentMap::new(device, index.candidates(), &hot.lane_map, &gqa_op));

        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("QSA Q8 attention"), entries: &[0, 1, 2, 5, 6].map(|binding| wgpu::BindGroupLayoutEntry {
                binding, visibility: wgpu::ShaderStages::COMPUTE, count: None,
                ty: wgpu::BindingType::Buffer {
                    ty: if binding == 5 { wgpu::BufferBindingType::Uniform }
                        else { wgpu::BufferBindingType::Storage { read_only: binding == 1 || binding == 6 } },
                    has_dynamic_offset: binding == 5,
                    min_binding_size: if binding == 5 { NonZeroU64::new(OPS_STRIDE) } else { None },
                },
            }),
        });
        let bind = |rows: &wgpu::Buffer, uniform: &wgpu::Buffer| device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("QSA Q8 attention"), layout: &layout,
            entries: &[(0, state), (1, fp), (2, rows), (5, uniform), (6, &hot.lane_map)].map(|(binding, buf)| wgpu::BindGroupEntry {
                binding, resource: if binding == 5 {
                    wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: buf, offset: 0, size: NonZeroU64::new(OPS_STRIDE) })
                } else { buf.as_entire_binding() },
            }),
        });
        let write_group = bind(&new_rows, ops);
        let gqa_group = bind(&hot.rows, &gqa_op);
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("QSA Q8 attention"), bind_group_layouts: &[&layout], push_constant_ranges: &[],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("QSA Q8 attention"), source: wgpu::ShaderSource::Wgsl(shader().into()),
        });
        let constants = HashMap::from([("PAGE_WORDS".to_owned(), 1.0), ("QSA_WRITE".to_owned(), 1.0)]);
        let make = |entry, constants: &HashMap<String, f64>| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry), layout: Some(&pl), module: &module, entry_point: Some(entry), cache: None,
            compilation_options: wgpu::PipelineCompilationOptions { constants, ..Default::default() },
        });
        let specialize = |name: &str| {
            let mut specialized = constants.clone();
            specialized.insert(name.to_owned(), 1.0);
            specialized
        };
        let mut gqa_constants = constants.clone();
        let mut dense_constants = specialize("QSA_DENSE");
        if std::env::var_os("QWEN4_QSA_V_PREFETCH").as_deref() != Some(std::ffi::OsStr::new("0")) {
            gqa_constants.insert("QSA_V_PREFETCH".to_owned(), 1.0);
            dense_constants.insert("QSA_V_PREFETCH".to_owned(), 1.0);
            eprintln!("[QSA] V prefetch enabled");
        }
        eprintln!("[QSA] max_seq={max_seq}, prefill B<={QSA_PREFILL_BATCH}, {} MiB KV page budget, {pools} hot pool(s) of {hot_capacity} rows, {:.2} MiB index ({:.2} MiB keys)",
            ram_budget / MIB, index.allocated_bytes as f64 / MIB as f64, index.key_bytes as f64 / MIB as f64);
        Ok(Self { max_seq, ram_budget, ram_format: Format::Q8, kv_backing: Backing::Ram, layer_norms,
            pages: (0..layers).map(|_| Default::default()).collect(), index, hot, hot_capacity, resident_map,
            slots: (0..pools).map(|_| SlotTable::new(hot_capacity)).collect(), prefix_mapped: vec![false; layers],
            new_rows, readback, staging, gqa_op,
            qk: [make(paged_kv::QK_ENTRY, &constants), make(paged_kv::QK_ENTRY, &specialize("QSA_Q4"))],
            gqa: make("qsa_gqa", &gqa_constants), prefix_gqa: (pools == layers).then(|| make("qsa_gqa", &dense_constants)),
            write_group, gqa_group, traffic: Traffic::default() })
    }

    pub(super) fn new_rows(device: &wgpu::Device) -> Result<wgpu::Buffer, GpuAllocError> {
        buffer(device, "QSA new KV rows", KV_BATCH_BYTES, Usage::STORAGE | Usage::COPY_SRC)
    }

    pub(super) fn reset(&mut self) {
        for pages in &mut self.pages { *pages = ram::RamPages::default(); }
        self.kv_backing = Backing::Ram;
        for slots in &mut self.slots { slots.clear(); }
        self.prefix_mapped.fill(false);
        self.traffic = Traffic::default();
        // No GPU clear: logical positions mask old keys and every group is
        // overwritten when closed. The raw ring is written before pooling.
    }

    pub(super) fn release_files(&mut self) {
        if self.kv_backing == Backing::File { self.reset(); }
    }

    pub(super) fn ram_prefix(&self) -> Option<RamPrefix> {
        (self.kv_backing == Backing::Ram).then(|| {
            let mapped_layers = self.prefix_mapped.iter().enumerate().fold(0, |mask, (layer, &mapped)| {
                mask | (u16::from(mapped) << layer)
            });
            RamPrefix { format: self.ram_format, mapped_layers }
        })
    }

    pub(super) fn can_reuse_ram_prefix(&self, saved: RamPrefix, end: usize, mtp: bool) -> bool {
        self.ram_prefix() == Some(saved)
            && StoreMode::from_env().is_ok_and(|mode| mode != StoreMode::File)
            && available_page_ram().is_ok_and(|memory| {
                same_ram_format(saved.format, end, mtp, self.ram_budget, memory.admission_capacity())
            })
    }

    pub(super) fn rewind_ram_prefix(&mut self, saved: RamPrefix, target: usize, mtp: usize) -> bool {
        // If the tail switched from direct to mapped storage, the original
        // direct positions may have been evicted. Don't resurrect that layout.
        if self.ram_prefix() != Some(saved) || target % GROUP != 0 || (mtp != 0 && mtp != target) { return false; }
        let end = |layer| if layer < paged_kv::TARGET_LAYERS { target } else { mtp };
        for (layer, pages) in self.pages.iter_mut().enumerate() {
            if !pages.truncate_ram(end(layer)) { return false; }
        }
        let stride = self.max_seq;
        for slots in &mut self.slots {
            slots.retain_rows(|key| key % stride < end(key / stride));
        }
        // Only closed index groups are retained. Scoring masks the old groups
        // after this boundary; forming new groups never reads the old raw ring.
        self.traffic = Traffic::default();
        true
    }

    pub(super) fn admit(&mut self, end: usize, mtp: bool, allow_no_mtp: bool) -> Result<bool, String> {
        let Admission { format, mtp: use_mtp, backing } = self.admission(end, mtp, allow_no_mtp)?;
        self.ram_format = format;
        self.kv_backing = backing;
        for pages in &mut self.pages { pages.set_format(format); }
        if backing == Backing::File {
            let dir: std::sync::Arc<std::path::Path> = std::env::temp_dir().into();
            for (layer, pages) in self.pages.iter_mut().enumerate() {
                let limit = if layer < paged_kv::TARGET_LAYERS { end } else { mtp_end(end, use_mtp) };
                pages.use_file(dir.clone(), limit);
            }
            eprintln!("[QSA] File-backed KV for this request at {} (lazy extents, 3 GiB disk reserve)", dir.display());
        }
        if mtp && !use_mtp { eprintln!("[QSA] KV budget too small for MTP; using n-gram for this request"); }
        if format == Format::Q4 {
            eprintln!("[QSA] Using Q4_0 KV for this request (compact index remains Q8_0)");
        }
        Ok(use_mtp)
    }

    fn admission(&self, end: usize, mtp: bool, allow_no_mtp: bool) -> Result<Admission, String> {
        assert!(end <= self.max_seq);
        let mode = StoreMode::from_env()?;
        if mode == StoreMode::File && !cfg!(windows) { return Err("QSA temporary file backing is only supported on Windows".into()); }
        let available = available_page_ram()?;
        let memory = if mode == StoreMode::File { 0 } else { self.ram_budget.min(available.admission_capacity()) };
        // No filesystem query on the usual short RAM-backed path.
        if let Some(plan) = choose_store(end, mtp, false, memory, 0) { return Ok(plan); }
        let need = Format::Q4.bytes_for(end, mtp_end(end, mtp && !allow_no_mtp));
        let disk = (mode != StoreMode::Ram && cfg!(windows) && need <= self.ram_budget).then(|| {
            if available.physical.min(available.commit) < RAM_HEADROOM {
                Err(format!("less than {} MiB headroom for private working memory", RAM_HEADROOM / MIB))
            } else {
                ram::file_capacity(&std::env::temp_dir())
            }
        });
        let file = disk.as_ref().and_then(|n| n.as_ref().ok().copied()).unwrap_or(0).min(self.ram_budget);
        if let Some(plan) = choose_store(end, mtp, allow_no_mtp, memory, file) { return Ok(plan); }
        let disk = match disk {
            Some(Ok(_)) => format!("; {} MiB file-backed usable (3 GiB temporary disk reserve)", file / MIB),
            Some(Err(e)) => format!("; file backing unavailable: {e}"),
            None => String::new(),
        };
        Err(format!("QSA KV needs at least {} MiB in Q4_0{}; {} MiB RAM usable (budget {} MiB, physical {} MiB, commit {} MiB, headroom {} MiB){disk}",
            need.div_ceil(MIB), if mtp && !allow_no_mtp { " with explicit MTP" } else { "" }, memory / MIB,
            self.ram_budget / MIB, available.physical / MIB, available.commit / MIB, RAM_HEADROOM / MIB))
    }

    pub(super) fn probe_window(&self, mtp: bool) {
        let end = self.max_seq;
        match self.admission(end, mtp, true) {
            Ok(Admission { format, mtp, backing }) => {
                let bytes = format.bytes_for(end, mtp_end(end, mtp));
                let format = if format == Format::Q4 { "q4_0" } else { "q8_0" };
                let backing = if backing == Backing::File { "file" } else { "ram" };
                eprintln!("[QSA admission] max_seq={end} admitted: format={format}, mtp={mtp}, backing={backing}, {} MiB KV pages (not allocated)", bytes.div_ceil(MIB));
            }
            Err(error) => eprintln!("[QSA admission] max_seq={end} rejected: {error}"),
        }
    }

    pub(super) fn checkpoint(&mut self, target: usize, mtp: usize) -> Result<(), String> {
        assert!(mtp <= target && target <= self.max_seq);
        let bytes = self.ram_format.bytes_for(target, mtp);
        if bytes > self.ram_budget { return Err("QSA KV exceeded its admitted page budget".into()); }
        if self.kv_backing == Backing::Ram {
            let fresh = bytes.saturating_sub(self.pages.iter().map(ram::RamPages::bytes).sum());
            if fresh != 0 && fresh > available_page_ram()?.growth_capacity() {
                return Err("Available commit fell below QSA headroom during the request; retry with a smaller window or QWEN4_QSA_KV_STORE=file on Windows".into());
            }
        }
        for (layer, pages) in self.pages.iter_mut().enumerate() {
            pages.commit(if layer < paged_kv::TARGET_LAYERS { target } else { mtp })?;
        }
        Ok(())
    }

    pub(super) fn report(&self) -> QsaReport {
        let allocated = self.pages.iter().map(ram::RamPages::bytes).sum();
        let (ram_bytes, file_bytes) = if self.kv_backing == Backing::File { (0, allocated) } else { (allocated, 0) };
        QsaReport { max_seq: self.max_seq, page_tokens: PAGE_TOKENS, hot_rows: self.hot_capacity,
            hot_bytes: self.hot.rows.size() as usize, hot_pools: self.slots.len(), compact_key_bytes: self.index.key_bytes,
            index_bytes: self.index.allocated_bytes,
            ram_bytes, file_bytes, ram_budget_bytes: self.ram_budget, kv_backing: self.kv_backing, ram_format: self.ram_format,
            target_full_pages: self.pages[0].full_pages(), mtp_full_pages: self.pages.get(paged_kv::TARGET_LAYERS).map_or(0, ram::RamPages::full_pages),
            traffic: self.traffic }
    }

    /// Finish the prefix at its QK dispatch, capture new rows plus only top-k
    /// IDs, then encode sparse attention. No scan of cold KV enters the plan.
    pub(super) fn layer(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mut enc: wgpu::CommandEncoder,
        layer: usize, pos: usize, batch: usize, qk_slot: u32, kv_only: bool) -> Result<wgpu::CommandEncoder, String>
    {
        self.enter_mapped_pool(layer, pos);
        let staged = self.index.stage(queue, layer, pos, batch, PROJECTION, self.layer_norms[layer]);
        let select = !kv_only && (pos + batch) / GROUP > TOP;
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(self.qk_pipeline());
            pass.set_bind_group(0, &self.write_group, &[qk_slot * OPS_STRIDE as u32]);
            pass.dispatch_workgroups(if kv_only { 2 } else { 18 }, batch as u32, 1);
            self.index.prepare(&mut pass, &staged);
            if select {
                self.index.score(&mut pass, &staged);
                self.index.select(&mut pass, &staged);
            }
        }
        let id_bytes = if select { batch * TOP * 4 } else { 0 };
        if select { self.index.copy_selected(&mut enc, &staged, &self.readback); }
        let row_bytes = batch * ROW_BYTES;
        enc.copy_buffer_to_buffer(&self.new_rows, 0, &self.readback, id_bytes as u64, row_bytes as u64);
        queue.submit(Some(enc.finish()));
        let size = id_bytes + row_bytes;
        mapped(device, &self.readback, size, wgpu::MapMode::Read)?;
        let lanes = {
            let view = self.readback.slice(..size as u64).get_mapped_range();
            self.pages[layer].stage(pos, &view[id_bytes..]).and_then(|()| {
                if kv_only { Ok(Vec::new()) }
                else if select {
                    bytemuck::cast_slice::<u8, u32>(&view[..id_bytes]).chunks_exact(TOP).enumerate()
                        .map(|(b, groups)| qsa_index::selected_rows(groups, pos + b + 1).map_err(str::to_owned)).collect()
                } else { Ok((0..batch).map(|b| (0..=pos + b).collect()).collect()) }
            })
        };
        self.readback.unmap();
        let lanes = lanes?;
        self.traffic.readback_kv_bytes += row_bytes;
        self.traffic.readback_indices_bytes += id_bytes;
        self.traffic.scored_batches += usize::from(select);
        let base = layer * self.max_seq;
        let pool = self.pool(layer);
        for row in pos..pos + batch { self.slots[pool].invalidate(base + row); }

        self.attend(device, queue, layer, pos..pos + batch, &lanes, select)
    }

    fn qk_pipeline(&self) -> &wgpu::ComputePipeline { &self.qk[usize::from(self.ram_format == Format::Q4)] }

    fn pool(&self, layer: usize) -> usize { if self.slots.len() == 1 { 0 } else { layer } }
}

fn allocate_hot(device: &wgpu::Device, preferred: usize, layers: usize) -> Result<(GpuSlots, usize, usize), GpuAllocError> {
    let options = [(preferred, layers), (LANE_ROWS, layers), (LANE_ROWS, 1)];
    for &(capacity, pools) in &options[usize::from(preferred == LANE_ROWS)..] {
        match GpuSlots::allocate(device, capacity, (pools - 1) * capacity) {
            Ok(hot) => return Ok((hot, capacity, pools)),
            Err(e) if pools > 1 && e.is_oom() => {
                eprintln!("[QSA] {e}; retrying with a smaller hot pool (MTP unchanged)");
                device.poll(wgpu::Maintain::Wait);
            }
            Err(e) => return Err(e),
        }
    }
    unreachable!("the final allocation returns an error or a shared pool")
}

impl GpuRunner {
    fn encode_qsa_schedule(&self, qsa: &mut Qsa, cmds: &[OpCmd], first_layer: usize, pos: usize, batch: usize,
        ssm: &wgpu::ComputePipeline) -> Result<(wgpu::CommandEncoder, Option<(PrefixBatch, usize)>), String>
    {
        let mut enc = self.device.create_command_encoder(&Default::default());
        let mut start = 0;
        let mut layer = first_layer;
        let prefix = qsa.prefix_batch(first_layer, pos, batch);
        for (i, cmd) in cmds.iter().enumerate() {
            let OpCmd::FullAttnQkRope { slot, kv_only } = *cmd else { continue };
            self.encode_cmds(&mut enc.begin_compute_pass(&Default::default()), &cmds[start..i], batch as u32, ssm);
            if let Some(prefix) = prefix { qsa.encode_prefix_layer(&self.queue, &mut enc, prefix, layer, slot, kv_only); }
            else { enc = qsa.layer(&self.device, &self.queue, enc, layer, pos, batch, slot, kv_only)?; }
            layer += 1;
            debug_assert!(kv_only || matches!(cmds.get(i + 1), Some(OpCmd::FullAttnGqa { .. })));
            start = i + 1 + usize::from(!kv_only);
        }
        if start < cmds.len() {
            self.encode_cmds(&mut enc.begin_compute_pass(&Default::default()), &cmds[start..], batch as u32, ssm);
        }
        Ok((enc, prefix.map(|prefix| (prefix, layer))))
    }

    pub(super) fn forward_qsa(&mut self, qsa: &mut Qsa, batch: usize, pos: usize, logits: bool, kernels: VerifierKernels)
        -> Result<Vec<usize>, String>
    {
        let cmds = if logits { &self.commands[..] } else { &self.commands[..self.head_start] };
        let ssm = if kernels.retain_ssm { self.p_dn_ssm_retain.as_ref().unwrap_or(&self.p_dn_ssm) } else { &self.p_dn_ssm };
        qsa.traffic.wide_prefill_batches += usize::from(batch > MAX_BATCH);
        let (enc, prefix) = self.encode_qsa_schedule(qsa, cmds, 0, pos, batch, ssm)?;
        self.finish_qsa_graph(qsa, enc, prefix, if logits { batch } else { 0 })
    }

    pub(super) fn run_qsa_mtp(&mut self, qsa: &mut Qsa, batch: usize, pos: usize, pass: MtpPass) -> Result<Vec<usize>, String> {
        let mtp = self.mtp.as_ref().unwrap();
        let (cmds, shortlist) = match pass {
            MtpPass::Cache => (&mtp.kv_commands[..], &[][..]),
            MtpPass::Draft(RecursiveHead::Full) => (&mtp.commands[..], &[][..]),
            MtpPass::Draft(head) => mtp.draft_parts(head),
        };
        let (mut enc, prefix) = self.encode_qsa_schedule(qsa, cmds, paged_kv::TARGET_LAYERS, pos, batch, &self.p_dn_ssm)?;
        if !shortlist.is_empty() {
            self.encode_cmds(&mut enc.begin_compute_pass(&Default::default()), shortlist, batch as u32, &self.p_dn_ssm);
        }
        self.finish_qsa_graph(qsa, enc, prefix, if pass == MtpPass::Cache { 0 } else { batch })
    }

    fn finish_qsa_graph(&mut self, qsa: &mut Qsa, mut enc: wgpu::CommandEncoder,
        prefix: Option<(PrefixBatch, usize)>, outputs: usize) -> Result<Vec<usize>, String>
    {
        if outputs != 0 {
            let (dst, offset) = prefix.map_or((&self.readback_buf, 0), |(prefix, end)| (&qsa.readback, prefix.kv_bytes(end) as u64));
            enc.copy_buffer_to_buffer(&self.argmax_buf, 0, dst, offset, (outputs * 4) as u64);
        }
        self.queue.submit(Some(enc.finish()));
        if let Some((prefix, end)) = prefix { return qsa.read_prefix(&self.device, prefix, end, outputs); }
        Ok(if outputs != 0 { self.read_argmax(outputs) } else { Vec::new() })
    }
}

fn buffer(device: &wgpu::Device, label: &str, bytes: usize, usage: Usage) -> Result<wgpu::Buffer, GpuAllocError> {
    create_buffer(device, label, bytes as u64, usage)
}

fn mtp_end(end: usize, mtp: bool) -> usize { if mtp { end.saturating_sub(1) } else { 0 } }

fn same_ram_format(format: Format, end: usize, mtp: bool, budget: usize, capacity: usize) -> bool {
    let draft_end = mtp_end(end, mtp);
    // Retaining pages changes available RAM/commit. A Q4 hit is safe only
    // when the configured budget, not this transient pressure, ruled out Q8.
    format.bytes_for(end, draft_end) <= capacity.min(budget)
        && (format == Format::Q8 || Format::Q8.bytes_for(end, draft_end) > budget)
}

fn choose_store(end: usize, mtp: bool, allow_no_mtp: bool, memory: usize, file: usize) -> Option<Admission> {
    let try_mode = |enabled: bool| [(Backing::Ram, memory), (Backing::File, file)].into_iter().find_map(|(backing, budget)| {
        [Format::Q8, Format::Q4].into_iter().find(|&format| format.bytes_for(end, mtp_end(end, enabled)) <= budget)
            .map(|format| Admission { format, mtp: enabled, backing })
    });
    try_mode(mtp).or_else(|| if mtp && allow_no_mtp { try_mode(false) } else { None })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_reuse_never_locks_in_a_pressure_induced_format() {
        assert!(same_ram_format(Format::Q4, 512, true, 4 * MIB, 9 * MIB));
        assert!(!same_ram_format(Format::Q4, 512, true, 9 * MIB, 4 * MIB));
        assert!(!same_ram_format(Format::Q4, 512, true, 4 * MIB, 3 * MIB));
        assert!(same_ram_format(Format::Q8, 512, true, 9 * MIB, 9 * MIB));
        assert!(!same_ram_format(Format::Q8, 512, true, 9 * MIB, 4 * MIB));
    }

    #[test]
    fn sparse_packer_and_attention_compile_without_gpu() {
        let compile = super::super::shader_compiler(&shader());
        for entry in [paged_kv::QK_ENTRY, "qsa_gqa"] { compile(entry, &[("PAGE_WORDS", 1.0), ("QSA_WRITE", 1.0)]); }
        compile(paged_kv::QK_ENTRY, &[("PAGE_WORDS", 1.0), ("QSA_WRITE", 1.0), ("QSA_Q4", 1.0)]);
        compile("qsa_gqa", &[("PAGE_WORDS", 1.0), ("QSA_DENSE", 1.0)]);
        compile("qsa_gqa", &[("PAGE_WORDS", 1.0), ("QSA_V_PREFETCH", 1.0)]);
    }

    #[test]
    #[ignore = "requires a Vulkan GPU with subgroups"]
    fn gqa_v_prefetch_preserves_fp32_on_vulkan() {
        use super::super::BATCH_STRIDE;
        use bytemuck::{bytes_of, cast_slice};
        const WIDTH: usize = 16 * 256;
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..Default::default() });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default()
        })).expect("Vulkan adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::SUBGROUP, required_limits: adapter.limits(), ..Default::default()
        }, None)).unwrap();
        let alloc = |bytes, usage| buffer(&device, "QSA GQA fixture", bytes, usage).unwrap();
        let mut input = vec![0.0f32; MAX_BATCH * BATCH_STRIDE as usize];
        let mut seed = 0x1942_7a13u32;
        let mut draw = |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed % n) as i32 - (n / 2) as i32
        };
        for lane in input.chunks_exact_mut(BATCH_STRIDE as usize) {
            for (off, len) in [(OFF_Q_ROT as usize, WIDTH), (OFF_QKV_ACT as usize, 2 * WIDTH)] {
                for x in &mut lane[off..off + len] { *x = draw(255) as f32 / 128.0; }
            }
        }
        let state = alloc(input.len() * 4, Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC);
        queue.write_buffer(&state, 0, cast_slice(&input));
        let fp = alloc(128, Usage::STORAGE);
        let ops = alloc(OPS_STRIDE as usize, Usage::UNIFORM);
        let qsa = Qsa::new(&device, &state, &fp, &ops, Qsa::new_rows(&device).unwrap(), RESIDENT_ROWS,
            DEFAULT_QSA_RAM_MB * MIB, vec![[0; 2]; paged_kv::TARGET_LAYERS]).unwrap();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("QSA GQA fixture"), source: wgpu::ShaderSource::Wgsl(shader().into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None, bind_group_layouts: &[&qsa.gqa.get_bind_group_layout(0)], push_constant_ranges: &[],
        });
        let mut map = vec![0u32; MAX_BATCH * MAP_WORDS];
        let slot_base = qsa.hot.rows.size() as usize / ROW_BYTES - RESIDENT_ROWS;
        let op = LayerOp { p0: OFF_Q_ROT, p1: OFF_QKV_ACT, p2: slot_base as u32, p3: 2047, p4: OFF_ATTN_CORE, p5: 0, p6: 0, p7: 0 };
        queue.write_buffer(&qsa.gqa_op, 0, bytes_of(&op));
        for (i, (lane, &len)) in map.chunks_exact_mut(MAP_WORDS).zip([2019, 2048, 2050, 2051].iter()).enumerate() {
            lane[0] = ((MAX_BATCH - 1 - i) as u32) << 16 | len as u32;
            for (t, slot) in lane[1..1 + len].iter_mut().enumerate() { *slot = (slot_base + (t * 17 + i * 23) % RESIDENT_ROWS) as u32; }
        }
        queue.write_buffer(&qsa.hot.lane_map, 0, cast_slice(&map));
        let readback = alloc(MAX_BATCH * WIDTH * 4, Usage::COPY_DST | Usage::MAP_READ);
        let run = |dense: bool, prefetch: bool| -> Vec<u32> {
            let constants = HashMap::from([("PAGE_WORDS".into(), 1.0), ("QSA_WRITE".into(), 1.0),
                ("QSA_DENSE".into(), dense as u8 as f64), ("QSA_V_PREFETCH".into(), prefetch as u8 as f64)]);
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None, layout: Some(&pl), module: &module, entry_point: Some("qsa_gqa"), cache: None,
                compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() },
            });
            let mut enc = device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &qsa.gqa_group, &[0]);
                pass.dispatch_workgroups(16, MAX_BATCH as u32, 1);
            }
            for b in 0..MAX_BATCH {
                let src = b * BATCH_STRIDE as usize + OFF_ATTN_CORE as usize;
                enc.copy_buffer_to_buffer(&state, (src * 4) as u64, &readback, (b * WIDTH * 4) as u64, (WIDTH * 4) as u64);
            }
            queue.submit(Some(enc.finish()));
            mapped(&device, &readback, MAX_BATCH * WIDTH * 4, wgpu::MapMode::Read).unwrap();
            let result = cast_slice::<u8, u32>(&readback.slice(..).get_mapped_range()).to_vec();
            readback.unmap();
            result
        };
        for quant_range in [255, 16] {
            let mut rows = vec![0u32; RESIDENT_ROWS * ROW_BYTES / 4];
            for vector in rows.chunks_exact_mut(68) {
                for word in &mut vector[..64] { *word = u32::from_le_bytes(std::array::from_fn(|_| draw(quant_range) as i8 as u8)); }
                for word in &mut vector[64..] {
                    let scales: [u16; 2] = std::array::from_fn(|_| half::f16::from_f32((draw(63) as f32 + 32.0) / 1024.0).to_bits());
                    *word = u32::from(scales[0]) | (u32::from(scales[1]) << 16);
                }
            }
            queue.write_buffer(&qsa.hot.rows, (slot_base * ROW_BYTES) as u64, cast_slice(&rows));
            for dense in [false, true] {
                let original = run(dense, false);
                let tuned = run(dense, true);
                assert!(original.iter().any(|&bits| f32::from_bits(bits).abs() > 0.001));
                assert!(tuned.iter().all(|&bits| f32::from_bits(bits).is_finite()));
                assert!(original == tuned, "nonidentical FP32 (dense={dense}, quant_range={quant_range})");
            }
        }
    }

    #[test]
    fn pressure_prefers_q8_then_q4_with_mtp_then_target_only() {
        use Format::{Q4, Q8};
        let choose_ram = |end, mtp, allow_no_mtp, budget| choose_store(end, mtp, allow_no_mtp, budget, 0)
            .map(|p| (p.format, p.mtp));
        let end = DEFAULT_QSA_SEQ;
        assert_eq!(choose_ram(end, true, true, 374 * MIB), Some((Q8, true)));
        assert_eq!(choose_ram(end, true, true, 340 * MIB), Some((Q4, true)));
        assert_eq!(choose_ram(end, true, true, 180 * MIB), Some((Q4, false)));
        assert_eq!(choose_ram(end, true, false, 180 * MIB), None);
        assert_eq!(choose_ram(end, true, true, 179 * MIB), None);
        assert_eq!(choose_ram(end, false, false, 340 * MIB), Some((Q8, false)));
        assert_eq!(choose_ram(MAX_QSA_SEQ, true, true, 4096 * MIB), Some((Q4, true)));
        assert_eq!(choose_ram(MAX_QSA_SEQ, true, false, 3167 * MIB), None);
        assert_eq!(choose_ram(EXPERIMENTAL_QSA_SEQ, false, false, 6144 * MIB), Some((Q4, false)));
        assert_eq!(choose_ram(EXPERIMENTAL_QSA_SEQ, false, false, 5759 * MIB), None);
    }

    #[test]
    fn disk_backing_only_after_memory_and_before_dropping_mtp() {
        let plan = |format, mtp, backing| Some(Admission { format, mtp, backing });
        assert_eq!(choose_store(DEFAULT_QSA_SEQ, true, true, 374 * MIB, 0), plan(Format::Q8, true, Backing::Ram));
        assert_eq!(choose_store(DEFAULT_QSA_SEQ, true, true, 340 * MIB, 4096 * MIB), plan(Format::Q4, true, Backing::Ram));
        assert_eq!(choose_store(MAX_QSA_SEQ, true, true, 3000 * MIB, 4096 * MIB), plan(Format::Q4, true, Backing::File));
        assert_eq!(choose_store(EXPERIMENTAL_QSA_SEQ, false, false, 1020 * MIB, 6144 * MIB), plan(Format::Q4, false, Backing::File));
        assert_eq!(choose_store(MAX_QSA_SEQ, true, false, 713 * MIB, 3167 * MIB), None);
        assert_eq!(choose_store(EXPERIMENTAL_QSA_SEQ, false, false, 1020 * MIB, 5759 * MIB), None);
    }

    #[test]
    fn admitted_pages_can_grow_under_physical_pressure_but_keep_commit_headroom() {
        let ram = PageRam { physical: 240 * MIB, commit: 640 * MIB };
        assert_eq!(ram.admission_capacity(), 0);
        assert_eq!(ram.growth_capacity(), 384 * MIB);
        let ram = PageRam { physical: 1024 * MIB, commit: 240 * MIB };
        assert_eq!(ram.admission_capacity(), 0);
        assert_eq!(ram.growth_capacity(), 0);
    }

    #[test]
    fn invalidation_reloads_overwritten_rows_without_aliasing_other_layers() {
        let mut slots = SlotTable::new(3);
        let row = 16;
        let other_layer = DEFAULT_QSA_SEQ + row;
        let rows = [row, other_layer];
        assert_eq!(slots.pin(&rows).0.len(), 2);
        assert!(slots.pin(&rows).0.is_empty());
        let hit = slots.slot(other_layer);
        slots.invalidate(row); // Target rollback or MTP repair replaces the bytes.
        let (misses, evicted) = slots.pin(&rows);
        assert_eq!(misses, [(row, slots.slot(row))]);
        assert_eq!(evicted, 0);
        assert_eq!(slots.slot(other_layer), hit);
    }
}
