//! Opt-in sparse GQA. Each layer keeps at most one 2051-row hot set, or
//! shares that pool with the other layers if the larger allocation fails.

mod prefix;
mod ram;
mod sparse;

use super::paged_kv::{self, PAGE_TOKENS, ROW_BYTES};
use super::qsa_index::{self, Index, GROUP, TOP};
use super::qsa_index::hot::{GpuSlots, SlotTable, LANE_ROWS, MAP_WORDS, RECORD_BYTES};
use super::{GpuRunner, LayerOp, MtpPass, OpCmd, RecursiveHead, VerifierKernels, MAX_BATCH, OFF_ATTN_CORE,
    OFF_QKV_ACT, OFF_Q_ROT, OPS_STRIDE, QSA_PREFILL_BATCH};
use crate::loader::{create_buffer, GpuAllocError};
use prefix::PrefixBatch;
use serde::Serialize;
use std::{collections::HashMap, num::NonZeroU64, ops::Range, sync::mpsc};
use wgpu::BufferUsages as Usage;

pub(crate) const DEFAULT_QSA_SEQ: usize = 32768;
pub(crate) const MAX_QSA_SEQ: usize = 131072;
pub(crate) const DEFAULT_QSA_RAM_MB: usize = 4096;
pub(super) const PROJECTION: u32 = super::OFF_QKV_RAW; // Unused at full-attention layers.
const MIB: usize = 1024 * 1024;
const RAM_HEADROOM: usize = 256 * MIB;
const KV_BATCH_BYTES: usize = QSA_PREFILL_BATCH * ROW_BYTES;

pub(super) struct Qsa {
    max_seq: usize,
    ram_budget: usize,
    ram_format: ram::Format,
    layer_norms: Vec<[u32; 2]>,
    pages: Vec<ram::RamPages>,
    index: Index,
    hot: GpuSlots,
    slots: Vec<SlotTable>,
    prefix_mapped: Vec<bool>,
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
    split_batches: usize,
    wide_prefill_batches: usize,
    reordered_batches: usize,
    sparse_staging_batches: usize,
    prefix_readbacks: usize, // One readback per resident prefix graph, not per layer.
    selected_rows: usize, // Deduplicated within each attention dispatch.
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
    ram_bytes: usize,
    ram_budget_bytes: usize,
    ram_format: ram::Format,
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
        let readback = buffer(device, "QSA selected IDs and new KV rows", (QSA_PREFILL_BATCH * TOP * 4 + KV_BATCH_BYTES).max(layers * KV_BATCH_BYTES),
            Usage::MAP_READ | Usage::COPY_DST)?;
        let staging = buffer(device, "QSA reusable miss and map staging", sparse::STAGING_BYTES,
            Usage::MAP_WRITE | Usage::COPY_SRC)?;
        let gqa_op = buffer(device, "QSA GQA ops", (1 + layers) * OPS_STRIDE as usize, Usage::UNIFORM | Usage::COPY_DST)?;
        let (hot, pools) = match GpuSlots::allocate(device, LANE_ROWS, (layers - 1) * LANE_ROWS) {
            Ok(hot) => (hot, layers),
            Err(e) if e.is_oom() => {
                eprintln!("[QSA] {e}; using one shared hot pool, with MTP unchanged");
                device.poll(wgpu::Maintain::Wait);
                (GpuSlots::allocate(device, LANE_ROWS, 0)?, 1)
            }
            Err(e) => return Err(e),
        };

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
        eprintln!("[QSA] max_seq={max_seq}, prefill B<={QSA_PREFILL_BATCH}, {} MiB RAM page budget, {pools} hot pool(s) of {LANE_ROWS} rows, {:.2} MiB index keys",
            ram_budget / MIB, index.key_bytes as f64 / MIB as f64);
        Ok(Self { max_seq, ram_budget, ram_format: ram::Format::Q8, layer_norms,
            pages: (0..layers).map(|_| Default::default()).collect(), index, hot,
            slots: (0..pools).map(|_| SlotTable::new(LANE_ROWS)).collect(), prefix_mapped: vec![false; layers],
            new_rows, readback, staging, gqa_op,
            qk: [make(paged_kv::QK_ENTRY, &constants), make(paged_kv::QK_ENTRY, &specialize("QSA_Q4"))],
            gqa: make("qsa_gqa", &constants), prefix_gqa: (pools == layers).then(|| make("qsa_gqa", &specialize("QSA_DENSE"))),
            write_group, gqa_group, traffic: Traffic::default() })
    }

    pub(super) fn new_rows(device: &wgpu::Device) -> Result<wgpu::Buffer, GpuAllocError> {
        buffer(device, "QSA new KV rows", KV_BATCH_BYTES, Usage::STORAGE | Usage::COPY_SRC)
    }

    pub(super) fn reset(&mut self) {
        for pages in &mut self.pages { *pages = ram::RamPages::default(); }
        for slots in &mut self.slots { slots.clear(); }
        self.prefix_mapped.fill(false);
        self.traffic = Traffic::default();
        // No GPU clear: logical positions mask old keys and every group is
        // overwritten when closed. The raw ring is written before pooling.
    }

    pub(super) fn admit(&mut self, end: usize, mtp: bool, allow_no_mtp: bool) -> Result<bool, String> {
        let available = available_page_ram()?.admission_capacity();
        let budget = self.ram_budget.min(available);
        let Some((format, use_mtp)) = choose_ram(end, mtp, allow_no_mtp, budget) else {
            let mtp_end = if mtp && !allow_no_mtp { end.saturating_sub(1) } else { 0 };
            let need = ram::Format::Q4.bytes_for(end, mtp_end).div_ceil(MIB);
            return Err(format!("QSA KV needs at least {need} MiB in Q4_0{}; {} MiB usable after policy and RAM headroom",
                if mtp_end != 0 { " with explicit MTP" } else { "" }, budget / MIB));
        };
        self.ram_format = format;
        for pages in &mut self.pages { pages.set_format(format); }
        if mtp && !use_mtp { eprintln!("[QSA] RAM budget too small for MTP KV; using n-gram for this request"); }
        if format == ram::Format::Q4 {
            eprintln!("[QSA] RAM pressure: using Q4_0 KV for this request (compact index remains Q8_0)");
        }
        Ok(use_mtp)
    }

    pub(super) fn checkpoint(&mut self, target: usize, mtp: usize) -> Result<(), String> {
        assert!(mtp <= target && target <= self.max_seq);
        let bytes = self.ram_format.bytes_for(target, mtp);
        if bytes > self.ram_budget { return Err("QSA KV exceeded its admitted RAM budget".into()); }
        let fresh = bytes.saturating_sub(self.pages.iter().map(ram::RamPages::bytes).sum());
        if fresh != 0 && fresh > available_page_ram()?.growth_capacity() {
            return Err("Available commit fell below QSA headroom during the request; retry with a smaller window or reply limit".into());
        }
        for (layer, pages) in self.pages.iter_mut().enumerate() {
            pages.commit(if layer < paged_kv::TARGET_LAYERS { target } else { mtp })?;
        }
        Ok(())
    }

    pub(super) fn report(&self) -> QsaReport {
        QsaReport { max_seq: self.max_seq, page_tokens: PAGE_TOKENS, hot_rows: LANE_ROWS,
            hot_bytes: self.hot.rows.size() as usize, hot_pools: self.slots.len(), compact_key_bytes: self.index.key_bytes,
            ram_bytes: self.pages.iter().map(ram::RamPages::bytes).sum(), ram_budget_bytes: self.ram_budget, ram_format: self.ram_format,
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

    fn qk_pipeline(&self) -> &wgpu::ComputePipeline { &self.qk[usize::from(self.ram_format == ram::Format::Q4)] }

    fn pool(&self, layer: usize) -> usize { if self.slots.len() == 1 { 0 } else { layer } }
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
        let (mut enc, prefix) = self.encode_qsa_schedule(qsa, cmds, 0, pos, batch, ssm)?;
        if logits { enc.copy_buffer_to_buffer(&self.argmax_buf, 0, &self.readback_buf, 0, (batch * 4) as u64); }
        self.queue.submit(Some(enc.finish()));
        if let Some((prefix, end)) = prefix { qsa.read_prefix(&self.device, prefix, end)?; }
        Ok(if logits { self.read_argmax(batch) } else { Vec::new() })
    }

    pub(super) fn run_qsa_mtp(&self, qsa: &mut Qsa, batch: usize, pos: usize, pass: MtpPass) -> Result<(), String> {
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
        if pass != MtpPass::Cache { enc.copy_buffer_to_buffer(&self.argmax_buf, 0, &self.readback_buf, 0, (batch * 4) as u64); }
        self.queue.submit(Some(enc.finish()));
        if let Some((prefix, end)) = prefix { qsa.read_prefix(&self.device, prefix, end)?; }
        Ok(())
    }
}

fn buffer(device: &wgpu::Device, label: &str, bytes: usize, usage: Usage) -> Result<wgpu::Buffer, GpuAllocError> {
    create_buffer(device, label, bytes as u64, usage)
}

fn choose_ram(end: usize, mtp: bool, allow_no_mtp: bool, budget: usize) -> Option<(ram::Format, bool)> {
    use ram::Format::{Q4, Q8};
    let try_mode = |enabled: bool| [Q8, Q4].into_iter().find(|&format| {
        format.bytes_for(end, if enabled { end.saturating_sub(1) } else { 0 }) <= budget
    }).map(|format| (format, enabled));
    try_mode(mtp).or_else(|| if mtp && allow_no_mtp { try_mode(false) } else { None })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_packer_and_attention_compile_without_gpu() {
        let compile = super::super::shader_compiler(&shader());
        for entry in [paged_kv::QK_ENTRY, "qsa_gqa"] { compile(entry, &[("PAGE_WORDS", 1.0), ("QSA_WRITE", 1.0)]); }
        compile(paged_kv::QK_ENTRY, &[("PAGE_WORDS", 1.0), ("QSA_WRITE", 1.0), ("QSA_Q4", 1.0)]);
        compile("qsa_gqa", &[("PAGE_WORDS", 1.0), ("QSA_DENSE", 1.0)]);
    }

    #[test]
    fn pressure_prefers_q8_then_q4_with_mtp_then_target_only() {
        use ram::Format::{Q4, Q8};
        let end = DEFAULT_QSA_SEQ;
        assert_eq!(choose_ram(end, true, true, 374 * MIB), Some((Q8, true)));
        assert_eq!(choose_ram(end, true, true, 340 * MIB), Some((Q4, true)));
        assert_eq!(choose_ram(end, true, true, 180 * MIB), Some((Q4, false)));
        assert_eq!(choose_ram(end, true, false, 180 * MIB), None);
        assert_eq!(choose_ram(end, true, true, 179 * MIB), None);
        assert_eq!(choose_ram(end, false, false, 340 * MIB), Some((Q8, false)));
        assert_eq!(choose_ram(MAX_QSA_SEQ, true, true, 4096 * MIB), Some((Q8, true)));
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
