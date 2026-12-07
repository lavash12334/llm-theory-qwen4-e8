mod csr_index;
mod e8_med;
mod routing;
mod timing;

pub(crate) use routing::RoutingStats;
use routing::{RoutingProbe, ROUTE_WORDS, TARGET_LAYERS};

use crate::loader::{ExpertMeta, LoadedModel, ModelIndex};
use bytemuck::{Pod, Zeroable};
use half::f16;
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::num::NonZeroU64;
use std::time::Instant;
use timing::{ForwardStats, ForwardTiming};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct MatvecOp {
    pub slab_idx: u32,
    pub scales_off: u32,
    pub quants_off: u32,
    pub m_rows: u32,
    pub k_cols: u32,
    pub x_off: u32,
    pub y_off: u32,
    pub aux_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct MultiMatvecOp {
    pub x_off: u32,
    pub k_cols: u32,
    pub n_targets: u32,
    pub total_rows: u32,
    pub slabs: [u32; 4],
    pub scales: [u32; 4],
    pub quants: [u32; 4],
    pub m_rows: [u32; 4],
    pub y_offs: [u32; 4],
    pub row_starts: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct MoeOp {
    pub tensor_base: u32,
    pub m_rows: u32,
    pub k_cols: u32,
    pub is_high: u32,
    pub signs_off: u32,
    pub x_off: u32,
    pub x_rot_off: u32,
    pub y_off: u32,
    pub sh_out_off: u32,
    pub top8_idx_off: u32,
    pub top8_w_off: u32,
    pub sub_gain_low: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct LayerOp {
    pub p0: u32,
    pub p1: u32,
    pub p2: u32,
    pub p3: u32,
    pub p4: u32,
    pub p5: u32,
    pub p6: u32,
    pub p7: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ExpertGpuMeta {
    pub slab_idx: u32,
    pub e8_off: u32,
    pub ms_off: u32,
    pub rs_off: u32,
    pub csr_rc_off: u32,
    pub csr_ent_off: u32,
    pub csr_vals_off: u32,
    pub packed24: u32,
    pub col_bits: u32,
    pub csr_prefix_off: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

impl ExpertGpuMeta {
    fn from_index(exp: &ExpertMeta, slab_idx: u32, e8_off: u32, csr_prefix_off: u32) -> Self {
        let ms_off = e8_off + exp.e8_bytes as u32;
        let rs_off = ms_off + exp.micro_scales_bytes as u32;
        let csr_rc_off = rs_off + exp.row_scale_bytes as u32;
        let (csr_ent_off, csr_vals_off, packed24) = if exp.csr.packed24 {
            (csr_rc_off + exp.csr.row_counts_bytes as u32, 0, 1)
        } else {
            let ent = csr_rc_off + exp.csr.row_ptr_bytes as u32;
            (ent, ent + exp.csr.col_idx_bytes as u32, 0)
        };
        Self {
            slab_idx, e8_off, ms_off, rs_off, csr_rc_off, csr_ent_off, csr_vals_off,
            packed24, col_bits: exp.csr.col_bits, csr_prefix_off, _pad1: 0, _pad2: 0,
        }
    }
}

// Fixed float32 offsets inside `state_buf`
const OFF_HYPER: u32 = 0;                 // 8192
const OFF_HC_NORMED: u32 = 8192;          // 8192
const OFF_HC_NORMED_DIV: u32 = 16384;     // 8192
const OFF_HC_DOWN: u32 = 24576;           // 256
const OFF_HC_UP: u32 = 24832;             // 8192
const OFF_INJ: u32 = 33024;               // 4
const OFF_MIXED_X: u32 = 33028;           // 2048
const OFF_ATTN_OUT: u32 = 35076;          // 2048
const OFF_QKV_RAW: u32 = 37124;           // 8192
const OFF_QKV_ACT: u32 = 45316;           // 8192 (also used for q_gate [8192] and core_out [4096])
const OFF_Z: u32 = 53508;                 // 4096
const OFF_B: u32 = 57604;                 // 32
const OFF_A: u32 = 57636;                 // 32
const OFF_K_RAW: u32 = 57668;             // 512
const OFF_V_RAW: u32 = 58180;             // 512
const OFF_Q_ROT: u32 = 58692;             // 4096
const OFF_ATTN_CORE: u32 = 62788;         // 4096
const OFF_SH_GATE: u32 = 66884;           // 512
const OFF_SH_UP: u32 = 67396;             // 512
const OFF_SH_ACT: u32 = 67908;            // 512
const OFF_SH_OUT: u32 = 68420;            // 2048
const OFF_SH_G_LOGIT: u32 = 70468;        // 1
const OFF_ROUTER_LOGITS: u32 = 70472;     // 256
const OFF_TOP8_W: u32 = 70728;            // 8
const OFF_X_ROT: u32 = 70736;             // 4096 (8 * 512 or 2048)
const OFF_MOE_GU: u32 = 74832;            // 8192 (8 * 1024)
const OFF_MOE_ACT: u32 = 83024;           // 4096 (8 * 512)
const OFF_MLP_OUT: u32 = 87120;           // 2048
const OFF_PLE_EMB: u32 = 105552;          // 2048 (after OFF_MLP_OUT + 2048 + 16384 tmp)
const OFF_PLE_K: u32 = 107600;            // 8192
const OFF_PLE_V: u32 = 115792;            // 2048
const BATCH_STRIDE: u32 = 128000;
const OFF_LOGITS: u32 = 512000;           // 4 * 262144
const OFF_BATCH_SIZE: u32 = 1560576;
const OFF_E8_PAIR_ROUTES: u32 = OFF_BATCH_SIZE + 16; // 16 f32 indices (gpu_e8.wgsl)
const STATE_TOTAL_F32: u64 = OFF_E8_PAIR_ROUTES as u64 + 16;

const OPS_STRIDE: u64 = 256;
pub const MAX_BATCH: usize = 4;
pub const MAX_SEQ: usize = 512;
pub const STOP_TOKENS: [usize; 2] = [248044, 248046];
const MTP_SHORTLIST_ROWS: usize = 32768;
const MAX_SLABS: usize = 12;
const KV_LAYER_FLOATS: u32 = 2 * MAX_SEQ as u32 * 512;
const E8_DOWN_TILE_ROWS: u32 = 4;

#[derive(Clone, Copy)]
struct MoeDirect {
    slab: usize,
    is_high: bool,
    tile_down: bool,
}

struct MoePipelines {
    gate_up: wgpu::ComputePipeline,
    down: wgpu::ComputePipeline,
    down_tiled: Option<wgpu::ComputePipeline>,
    pair: Option<[wgpu::ComputePipeline; 2]>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Q8Layout {
    RowMajor,
    Tiled,
    Packed,
}

#[derive(Clone, Copy)]
enum OpCmd {
    Q8Matvec { slot: u32, m: u32, slab: u32, layout: Q8Layout },
    Q8Multi { slot: u32, total_rows: u32, slab_group: usize, layout: Q8Layout },
    FpMatvec { slot: u32, m: u32 },
    Argmax { slot: u32 },
    Fwht { slot: u32, count: u32 },
    MoeGateUp8 { slot: u32, m: u32, direct: Option<MoeDirect> },
    MoeDown8 { slot: u32, m: u32, direct: Option<MoeDirect> },
    HcNormDiv { slot: u32 },
    SiluInplace { slot: u32, n: u32 },
    HcMix { slot: u32 },
    HyperAdd { slot: u32 },
    PleCombine { slot: u32 },
    DeltanetConv { slot: u32 },
    DeltanetSsm { slot: u32 },
    FullAttnQkRope { slot: u32, kv_only: bool },
    FullAttnGqa { slot: u32 },
    RouterTopk8 { slot: u32 },
    Swiglu8 { slot: u32 },
    ShSwiglu { slot: u32 },
    ShScale { slot: u32 },
    MtpPreFc { slot: u32 },
    MtpHidden { slot: u32, m: u32, slab: u32 },
}

struct MtpData {
    commands: Vec<OpCmd>,
    head_start: usize,
    shortlist_head: Vec<OpCmd>,
    kv_commands: Vec<OpCmd>,
    pre_fc_slot: (u32, LayerOp),
    fa_qk_slot: (u32, LayerOp),
    kv_slot: (u32, LayerOp),
    fa_gqa_slot: (u32, LayerOp),
    next_pos: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MtpPass {
    Cache,
    Draft,
    ShortDraft,
}

pub struct GpuRunner {
    pub model: LoadedModel,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub bin_mmap: Mmap,

    // Pipelines
    p_q8: wgpu::ComputePipeline,
    p_q8_1row: wgpu::ComputePipeline,
    p_q8_multi: wgpu::ComputePipeline,
    p_q8_multi_direct: wgpu::ComputePipeline,
    p_q8_multi_tiled: Option<[wgpu::ComputePipeline; MAX_BATCH]>,
    p_q8_matvec_tiled: Option<[wgpu::ComputePipeline; MAX_BATCH]>,
    p_q8_packed: Option<[[wgpu::ComputePipeline; MAX_BATCH]; 2]>,
    p_fp: wgpu::ComputePipeline,
    p_argmax: wgpu::ComputePipeline,
    p_fwht: wgpu::ComputePipeline,
    p_fwht_pair: Option<wgpu::ComputePipeline>,
    p_moe: MoePipelines,
    p_moe_direct: Option<[MoePipelines; 2]>,
    p_moe_reduce: wgpu::ComputePipeline,
    p_hc_norm: wgpu::ComputePipeline,
    p_silu: wgpu::ComputePipeline,
    p_hc_mix: wgpu::ComputePipeline,
    p_hyper_add: wgpu::ComputePipeline,
    p_ple: wgpu::ComputePipeline,
    p_dn_conv: wgpu::ComputePipeline,
    p_dn_ssm: wgpu::ComputePipeline,
    p_fa_qk: wgpu::ComputePipeline,
    p_fa_gqa: wgpu::ComputePipeline,
    p_router: wgpu::ComputePipeline,
    p_swiglu8: wgpu::ComputePipeline,
    p_sh_swiglu: wgpu::ComputePipeline,
    p_sh_scale: wgpu::ComputePipeline,
    p_mtp_pre_fc: wgpu::ComputePipeline,
    p_mtp_hidden: wgpu::ComputePipeline,

    // Persistent GPU buffers & BindGroups
    state_buf: wgpu::Buffer,
    kv_cache_buf: wgpu::Buffer,
    linear_state_buf: wgpu::Buffer,
    linear_state_snap_buf: wgpu::Buffer,
    ops_buf: wgpu::Buffer,
    argmax_buf: wgpu::Buffer,
    readback_buf: wgpu::Buffer,
    routing_probe: Option<RoutingProbe>,

    bg_q8_0: wgpu::BindGroup,
    bg_q8_slabs: Vec<wgpu::BindGroup>,
    bg_e8_0: wgpu::BindGroup,
    bg_layers_0: wgpu::BindGroup,
    bg_slabs_1: wgpu::BindGroup,
    bg_e8_direct_slabs: Vec<wgpu::BindGroup>,

    // Pre-compiled command schedule for 1 token
    commands: Vec<OpCmd>,
    head_start: usize,
    // Slots in `ops_data` that depend on `pos` / `seq_len` (10 full_attn layers)
    fa_qk_slots: Vec<(u32, LayerOp)>,
    fa_gqa_slots: Vec<(u32, LayerOp)>,

    // CPU PLE state
    ple_mults: Vec<i64>,
    ple_vocab_sizes: Vec<i64>,
    ple_offsets: Vec<i64>,
    ple_prev_tokens: [i64; 2],
    ple_snaps: [[i64; 2]; MAX_BATCH - 1],

    mtp: Option<MtpData>,
}

impl GpuRunner {
    pub fn new(
        model: LoadedModel,
        device: wgpu::Device,
        queue: wgpu::Queue,
        bin_path: std::path::PathBuf,
        enable_mtp: bool,
        trace_routing: bool,
        kv_host: bool,
    ) -> Result<Self, String> {
        if model.slabs.is_empty() || model.slabs.len() > MAX_SLABS {
            return Err(format!("GpuRunner needs 1..={MAX_SLABS} VRAM slabs, got {}", model.slabs.len()));
        }
        let bin_file = File::open(&bin_path).map_err(|e| e.to_string())?;
        let bin_mmap = unsafe { Mmap::map(&bin_file) }.map_err(|e| e.to_string())?;

        // 1) Pack all FP16/FP32 tensors into one contiguous f16 fp_weights_buf (saves 83.5 MiB VRAM!)
        let mut fp_data: Vec<u16> = Vec::new();
        let mut fp_map: HashMap<String, u32> = HashMap::new();
        for (name, meta) in &model.index.tensors {
            if meta.quant == "FP16" || meta.quant == "FP32" || (name.contains("conv1d.weight") && meta.quant == "Q8_0") {
                let off_f16 = fp_data.len() as u32;
                let off = meta.offset as usize;
                let len = meta.nbytes as usize;
                let slice = &bin_mmap[off..off + len];
                match meta.quant.as_str() {
                    "FP32" => {
                        for &v in bytemuck::cast_slice::<u8, f32>(slice) {
                            fp_data.push(f16::from_f32(v).to_bits());
                        }
                    }
                    "FP16" => {
                        for c in slice.chunks_exact(2) {
                            fp_data.push(u16::from_le_bytes([c[0], c[1]]));
                        }
                    }
                    "Q8_0" => {
                        let s_bytes = meta.scales_nbytes as usize;
                        let s_slice = &slice[..s_bytes];
                        let q_slice = &slice[s_bytes..];
                        let n_blocks = s_bytes / 2;
                        for b in 0..n_blocks {
                            let sc = f16::from_bits(u16::from_le_bytes([s_slice[b * 2], s_slice[b * 2 + 1]])).to_f32();
                            for j in 0..32 {
                                fp_data.push(f16::from_f32((q_slice[b * 32 + j] as i8 as f32) * sc).to_bits());
                            }
                        }
                    }
                    _ => {}
                }
                fp_map.insert(name.clone(), off_f16);
            }
        }
        // 1b) All MTP experts fit in one slab. Routing stays entirely on the GPU.
        let mtp_idx_path = bin_path.parent().unwrap().join("mtp_e8.index.json");
        let mtp_bin_path = bin_path.parent().unwrap().join("mtp_e8.bin");
        let mtp_slab_idx = model.slabs.len() as u32;
        let mut mtp_loaded = None;
        if enable_mtp && mtp_idx_path.exists() && mtp_bin_path.exists() {
            if model.slabs.len() == MAX_SLABS {
                return Err("No free storage binding for MTP; use --no-mtp".into());
            }
            let idx_str = std::fs::read_to_string(&mtp_idx_path).map_err(|e| e.to_string())?;
            let mtp_index: ModelIndex = serde_json::from_str(&idx_str).map_err(|e| e.to_string())?;
            let mtp_file = File::open(&mtp_bin_path).map_err(|e| e.to_string())?;
            let mtp_mmap = unsafe { Mmap::map(&mtp_file) }.map_err(|e| e.to_string())?;
            let size = mtp_mmap.len() as u64;
            if size == 0 || size % 4 != 0 || size > device.limits().max_storage_buffer_binding_size as u64 {
                return Err(format!("MTP weights do not fit in an aligned storage buffer ({size} bytes)"));
            }
            device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let slab = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mtp_weights"),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            if let Some(e) = pollster::block_on(device.pop_error_scope()) {
                return Err(format!("Cannot allocate MTP weights: {e}; use --no-mtp"));
            }
            const UPLOAD_CHUNK: usize = 32 * 1024 * 1024;
            for (i, chunk) in mtp_mmap.chunks(UPLOAD_CHUNK).enumerate() {
                queue.write_buffer(&slab, (i * UPLOAD_CHUNK) as u64, chunk);
                queue.submit(None);
                device.poll(wgpu::Maintain::Wait);
            }
            for (name, meta) in &mtp_index.tensors {
                if meta.quant == "FP16" {
                    let off = meta.offset as usize;
                    let slice = &mtp_mmap[off..off + meta.nbytes as usize];
                    let off_f16 = fp_data.len() as u32;
                    for c in slice.chunks_exact(2) {
                        fp_data.push(u16::from_le_bytes([c[0], c[1]]));
                    }
                    fp_map.insert(name.clone(), off_f16);
                }
            }
            eprintln!("[MTP] Loaded {:.1} MiB of resident weights (256 experts)", size as f64 / 1048576.0);
            mtp_loaded = Some((mtp_index, slab, mtp_mmap));
        }

        if fp_data.len() % 2 != 0 { fp_data.push(0); }
        let fp_bytes = (fp_data.len() * 2) as u64;
        let fp_weights_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fp_weights"),
            size: fp_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&fp_weights_buf, 0, bytemuck::cast_slice(&fp_data));
        queue.submit(None);
        device.poll(wgpu::Maintain::Wait);

        // 2) Pack expert metadata, Hadamard signs and packed CSR row offsets.
        let mut expert_metas: Vec<ExpertGpuMeta> = Vec::with_capacity(40 * 2 * 256);
        let mut expert_aux: Vec<u32> = Vec::new();
        let e8_fast = std::env::var("QWEN4_E8_FAST");
        let e8_direct = matches!(e8_fast.as_deref(), Ok("direct" | "all"));
        let e8_med_lut = matches!(e8_fast.as_deref(), Ok("med" | "all"));
        let e8_down_tile = std::env::var("QWEN4_E8_DOWN_TILE").as_deref() == Ok("1");
        let e8_pair = std::env::var("QWEN4_E8_PAIR").as_deref() == Ok("1");
        if e8_pair && !(e8_direct && e8_med_lut) {
            return Err("QWEN4_E8_PAIR=1 requires QWEN4_E8_FAST=all".into());
        }
        if e8_med_lut {
            // The shader addresses the digit table from the start of expert_aux.
            expert_aux.extend(e8_med::digit_table());
        }
        let mut signs_off_map: HashMap<String, u32> = HashMap::new();
        let mut is_high_map: HashMap<String, u32> = HashMap::new();

        for l in 0..TARGET_LAYERS {
            for proj in ["gate_up_proj", "down_proj"] {
                let name = format!("model.language_model.layers.{l}.mlp.experts.{proj}");
                let meta = model.index.tensors.get(&name).ok_or_else(|| format!("Missing {name}"))?;
                if meta.experts.len() != 256 {
                    return Err(format!("Expected 256 experts in {name}"));
                }
                is_high_map.insert(name.clone(), if meta.quant == "E8_HIGH" { 1 } else { 0 });
                signs_off_map.insert(name.clone(), expert_aux.len() as u32);
                expert_aux.extend(meta.hadamard_signs.iter().map(|&s| f32::from(s).to_bits()));
                for exp in &meta.experts {
                    let (slab_idx, loff) = model
                        .resolve_range(exp.offset, exp.nbytes)
                        .ok_or_else(|| format!("Expert in {name} not in VRAM slab"))?;
                    let prefix = if exp.csr.packed24 {
                        csr_index::append(&mut expert_aux, &bin_mmap, exp, meta.shape[1])?
                    } else { 0 };
                    expert_metas.push(ExpertGpuMeta::from_index(exp, slab_idx as u32, loff, prefix));
                }
            }
        }

        let mtp_expert_base = expert_metas.len() as u32;
        if let Some((ref mtp_index, ref slab, ref mtp_mmap)) = mtp_loaded {
            for proj in ["gate_up_proj", "down_proj"] {
                let name = format!("mtp.layers.0.mlp.experts.{proj}");
                let meta = mtp_index.tensors.get(&name).ok_or_else(|| format!("Missing {name}"))?;
                is_high_map.insert(name.clone(), if meta.quant == "E8_HIGH" { 1 } else { 0 });
                signs_off_map.insert(name.clone(), expert_aux.len() as u32);
                expert_aux.extend(meta.hadamard_signs.iter().map(|&s| f32::from(s).to_bits()));
                if meta.experts.len() != 256 {
                    return Err(format!("Expected 256 experts in {name}"));
                }
                for exp in &meta.experts {
                    if exp.offset + exp.nbytes > slab.size() {
                        return Err(format!("Expert in {name} is outside MTP weights"));
                    }
                    let prefix = if exp.csr.packed24 {
                        csr_index::append(&mut expert_aux, mtp_mmap, exp, meta.shape[1])?
                    } else { 0 };
                    expert_metas.push(ExpertGpuMeta::from_index(exp, mtp_slab_idx, exp.offset as u32, prefix));
                }
            }
        }

        let em_bytes = ((expert_metas.len() * std::mem::size_of::<ExpertGpuMeta>()) as u64 + 3) & !3;
        let expert_metas_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("expert_metas"),
            size: em_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&expert_metas_buf, 0, bytemuck::cast_slice(&expert_metas));
        let expert_aux_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("expert signs and CSR row index"),
            size: (expert_aux.len() * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&expert_aux_buf, 0, bytemuck::cast_slice(&expert_aux));

        // 3) Allocate working state, attention KV (20–22 MiB) and packed DeltaNet state.
        let state_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("state_buf"),
            size: STATE_TOTAL_F32 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let kv_layers: u64 = if mtp_loaded.is_some() { 11 } else { 10 };
        let mut kv_usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        if kv_host {
            // Vulkan wgpu-hal uses HOST_ACCESS | DOWNLOAD for a mappable
            // buffer and prefers a non-device-local heap. Never map it during
            // inference: the shaders read and write it in place over PCIe.
            kv_usage |= wgpu::BufferUsages::MAP_READ;
            eprintln!("[GPU] Host-visible KV: {} MiB (DeltaNet stays device-local)", kv_layers * 2);
        }
        let kv_cache_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("kv_cache"),
            size: kv_layers * u64::from(KV_LAYER_FLOATS) * 4, // 20-22 MiB
            usage: kv_usage,
            mapped_at_creation: false,
        });
        // linear_state: conv [30*3*8192] + ple_conv [9*8192] + ssm [30*32*128*128]
        let linear_total_f32: u64 = (30 * 3 * 8192) + (9 * 8192) + (30 * 32 * 128 * 128);
        let linear_state_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("linear_state"),
            size: linear_total_f32 * 2, // ~33.0 MB (f16)
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let linear_state_snap_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("linear_state_snap"),
            size: linear_state_buf.size() * (MAX_BATCH - 1) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let top8_idx_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("top8_idx"),
            size: (ROUTE_WORDS * if trace_routing { TARGET_LAYERS } else { 1 } * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | if trace_routing { wgpu::BufferUsages::COPY_SRC } else { wgpu::BufferUsages::empty() },
            mapped_at_creation: false,
        });
        let argmax_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("argmax_out"),
            size: 16, // 4 * 4 bytes
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback_u32"),
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // 4) Build static command list + ops_data
        let mut ops_data: Vec<u8> = Vec::new();
        let mut commands: Vec<OpCmd> = Vec::new();
        let mut fa_qk_slots = Vec::new();
        let mut fa_gqa_slots = Vec::new();

        let push_op = |ops_data: &mut Vec<u8>, bytes: &[u8]| -> u32 {
            let slot = (ops_data.len() as u64 / OPS_STRIDE) as u32;
            let start = ops_data.len();
            ops_data.resize(start + OPS_STRIDE as usize, 0);
            ops_data[start..start + bytes.len()].copy_from_slice(bytes);
            slot
        };

        let emit_moe = |op: MoeOp, down: bool, ops_data: &mut Vec<u8>, commands: &mut Vec<OpCmd>| {
            let start = op.tensor_base as usize;
            let experts = &expert_metas[start..start + 256];
            let slab = experts[0].slab_idx;
            let is_high = op.is_high == 1;
            let direct = (e8_direct && experts.iter().all(|em| em.slab_idx == slab)).then_some(MoeDirect {
                slab: slab as usize,
                is_high,
                tile_down: down && is_high && op.k_cols == 512 && op.m_rows % E8_DOWN_TILE_ROWS == 0,
            });
            let slot = push_op(ops_data, bytemuck::bytes_of(&op));
            let m = op.m_rows;
            commands.push(OpCmd::Fwht { slot, count: if down { 8 } else { 1 } });
            commands.push(if down {
                OpCmd::MoeDown8 { slot, m, direct }
            } else {
                OpCmd::MoeGateUp8 { slot, m, direct }
            });
        };

        let resolve_meta = |name: &str| -> Result<(&crate::loader::TensorMeta, Option<(u32, u32)>), String> {
            if let Some(meta) = model.index.tensors.get(name) {
                let loc = if meta.quant == "Q8_0" {
                    Some(model.resolve_range(meta.offset, meta.nbytes).map(|(s, o)| (s as u32, o)).ok_or_else(|| format!("{name} not in VRAM"))?)
                } else {
                    None
                };
                return Ok((meta, loc));
            }
            if let Some((ref mtp_idx, _, _)) = mtp_loaded {
                if let Some(meta) = mtp_idx.tensors.get(name) {
                    let loc = (meta.quant == "Q8_0").then_some((mtp_slab_idx, meta.offset as u32));
                    return Ok((meta, loc));
                }
            }
            Err(format!("Missing {name}"))
        };

        let emit_matvec_ex = |name: &str, x_off: u32, y_off: u32, do_silu: bool, ops_data: &mut Vec<u8>, commands: &mut Vec<OpCmd>| -> Result<(), String> {
            let (meta, q8_loc) = resolve_meta(name)?;
            let m = meta.shape[0] as u32;
            let k = meta.shape[1] as u32;
            if meta.quant == "Q8_0" {
                let (slab_idx, loff) = q8_loc.ok_or_else(|| format!("{name} not in VRAM"))?;
                let op = MatvecOp {
                    slab_idx,
                    scales_off: loff,
                    quants_off: loff + meta.scales_nbytes as u32,
                    m_rows: m,
                    k_cols: if do_silu { k | 0x8000_0000 } else { k },
                    x_off,
                    y_off,
                    aux_off: 0,
                };
                let slot = push_op(ops_data, bytemuck::bytes_of(&op));
                let tiled = !do_silu && m >= 1024 && (m | x_off | y_off) % 4 == 0 && k % 256 == 0;
                let layout = if slab_idx < mtp_slab_idx && model.packed_q8.contains(&meta.offset) {
                    if !tiled { return Err(format!("Cannot use packed Q8 matvec for {name}")); }
                    Q8Layout::Packed
                } else if tiled { Q8Layout::Tiled } else { Q8Layout::RowMajor };
                commands.push(OpCmd::Q8Matvec { slot, m, slab: slab_idx, layout });
            } else {
                let fp_off = *fp_map.get(name).ok_or_else(|| format!("Missing fp {name}"))?;
                let op = MatvecOp {
                    slab_idx: 0,
                    scales_off: fp_off,
                    quants_off: 0,
                    m_rows: m,
                    k_cols: k,
                    x_off,
                    y_off,
                    aux_off: 0,
                };
                let slot = push_op(ops_data, bytemuck::bytes_of(&op));
                commands.push(OpCmd::FpMatvec { slot, m });
            }
            Ok(())
        };

        let emit_matvec = |name: &str, x_off: u32, y_off: u32, ops_data: &mut Vec<u8>, commands: &mut Vec<OpCmd>| -> Result<(), String> {
            emit_matvec_ex(name, x_off, y_off, false, ops_data, commands)
        };

        // Single-slab groups always occupy slots 0..MAX_SLABS. A merged
        // projection that crosses slabs gets a group of just its own weights.
        let mut q8_slab_groups: Vec<[u32; 4]> = (0..MAX_SLABS as u32).map(|slab| [slab; 4]).collect();
        let mut emit_multi = |specs: &[(&str, u32)], x_off: u32, ops_data: &mut Vec<u8>, commands: &mut Vec<OpCmd>| -> Result<(), String> {
            let mut mop = MultiMatvecOp {
                x_off,
                k_cols: 0,
                n_targets: specs.len() as u32,
                total_rows: 0,
                slabs: [0; 4],
                scales: [0; 4],
                quants: [0; 4],
                m_rows: [0; 4],
                y_offs: [0; 4],
                row_starts: [0; 4],
            };
            let mut slabs = [0; 4];
            let mut packed = 0;
            for (idx, &(name, y_off)) in specs.iter().enumerate() {
                let (meta, q8_loc) = resolve_meta(name)?;
                let m = meta.shape[0] as u32;
                let k = meta.shape[1] as u32;
                let (slab_idx, loff) = q8_loc.ok_or_else(|| format!("{name} not in VRAM"))?;
                packed += usize::from(slab_idx < mtp_slab_idx && model.packed_q8.contains(&meta.offset));
                if idx == 0 { slabs.fill(slab_idx); }
                else if mop.k_cols != k { return Err(format!("Projection width mismatch for {name}")); }
                slabs[idx] = slab_idx;
                mop.k_cols = k;
                mop.row_starts[idx] = mop.total_rows;
                mop.slabs[idx] = idx as u32;
                mop.scales[idx] = loff;
                mop.quants[idx] = loff + meta.scales_nbytes as u32;
                mop.m_rows[idx] = m;
                mop.y_offs[idx] = y_off;
                mop.total_rows += m;
            }
            let slab_group = match q8_slab_groups.iter().position(|g| *g == slabs) {
                Some(i) => i,
                None => {
                    q8_slab_groups.push(slabs);
                    q8_slab_groups.len() - 1
                }
            };
            let total_rows = mop.total_rows;
            let tiled = slab_group < MAX_SLABS && mop.k_cols == 2048
                && x_off % 4 == 0 && mop.m_rows.iter().chain(&mop.y_offs).all(|x| x % 4 == 0);
            let layout = if packed > 0 {
                if !tiled || packed != specs.len() {
                    return Err(format!("Incompatible packed Q8 projection at {}", specs[0].0));
                }
                Q8Layout::Packed
            } else if tiled { Q8Layout::Tiled } else { Q8Layout::RowMajor };
            let slot = push_op(ops_data, bytemuck::bytes_of(&mop));
            commands.push(OpCmd::Q8Multi { slot, total_rows, slab_group, layout });
            Ok(())
        };

        let emit_hc = |prefix: &str, use_combine: bool, pending_add: Option<(u32, u32)>, ops_data: &mut Vec<u8>, commands: &mut Vec<OpCmd>| -> Result<(), String> {
            let nw = *fp_map.get(&format!("{prefix}.hc_norm.weight")).ok_or("Missing hc_norm")?;
            let (do_add, add_out, add_inj) = match pending_add {
                Some((out_off, inj_off)) => (1u32, out_off, inj_off),
                None => (0u32, 0u32, 0u32),
            };
            let s0 = push_op(ops_data, bytemuck::bytes_of(&LayerOp {
                p0: OFF_HYPER, p1: OFF_HC_NORMED, p2: OFF_HC_NORMED_DIV, p3: nw,
                p4: do_add, p5: add_out, p6: add_inj, p7: 0,
            }));
            commands.push(OpCmd::HcNormDiv { slot: s0 });
            emit_matvec_ex(&format!("{prefix}.input_mix_weight_down.weight"), OFF_HC_NORMED_DIV, OFF_HC_DOWN, true, ops_data, commands)?;
            emit_matvec(&format!("{prefix}.input_mix_weight_up.weight"), OFF_HC_DOWN, OFF_HC_UP, ops_data, commands)?;
            if use_combine {
                emit_matvec(&format!("{prefix}.block_inject_weight.weight"), OFF_HC_NORMED, OFF_INJ, ops_data, commands)?;
            }
            let s2 = push_op(ops_data, bytemuck::bytes_of(&LayerOp {
                p0: OFF_HC_NORMED, p1: OFF_HC_UP, p2: OFF_MIXED_X, p3: OFF_INJ,
                p4: if use_combine { 1 } else { 0 }, p5: 0, p6: 0, p7: 0,
            }));
            commands.push(OpCmd::HcMix { slot: s2 });
            Ok(())
        };

        let mut linear_idx = 0u32;
        let mut full_idx = 0u32;
        let ple_conv_off: u32 = 30 * 3 * 8192;
        let ssm_base_off: u32 = 30 * 3 * 8192 + 9 * 8192;

        let mut pending_add: Option<(u32, u32)> = None;
        for l in 0..TARGET_LAYERS {
            if l == 1 && model.engram_mmap.is_some() {
                if let Some((out_off, inj_off)) = pending_add.take() {
                    let sha = push_op(&mut ops_data, bytemuck::bytes_of(&LayerOp {
                        p0: OFF_HYPER, p1: out_off, p2: inj_off, p3: 0, p4: 0, p5: 0, p6: 0, p7: 0,
                    }));
                    commands.push(OpCmd::HyperAdd { slot: sha });
                }
                let p = "model.language_model.layers.1.ple";
                emit_matvec(&format!("{p}.key_proj.weight"), OFF_PLE_EMB, OFF_PLE_K, &mut ops_data, &mut commands)?;
                emit_matvec(&format!("{p}.value_proj.weight"), OFF_PLE_EMB, OFF_PLE_V, &mut ops_data, &mut commands)?;
                let sp = push_op(&mut ops_data, bytemuck::bytes_of(&LayerOp {
                    p0: OFF_HYPER,
                    p1: OFF_PLE_K,
                    p2: OFF_PLE_V,
                    p3: fp_map[&format!("{p}.norm_key.weight")],
                    p4: fp_map[&format!("{p}.norm_query.weight")],
                    p5: fp_map[&format!("{p}.norm_conv.weight")],
                    p6: fp_map[&format!("{p}.conv1d.weight")],
                    p7: ple_conv_off,
                }));
                commands.push(OpCmd::PleCombine { slot: sp });
            }

            emit_hc(&format!("model.language_model.layers.{l}.attn_hyper_connection"), true, pending_add.take(), &mut ops_data, &mut commands)?;

            let is_linear = (l % 4) != 3;
            if is_linear {
                let p = format!("model.language_model.layers.{l}.linear_attn");
                emit_multi(
                    &[
                        (&format!("{p}.in_proj_qkv.weight"), OFF_QKV_RAW),
                        (&format!("{p}.in_proj_z.weight"), OFF_Z),
                        (&format!("{p}.in_proj_b.weight"), OFF_B),
                        (&format!("{p}.in_proj_a.weight"), OFF_A),
                    ],
                    OFF_MIXED_X,
                    &mut ops_data,
                    &mut commands,
                )?;

                let sc = push_op(&mut ops_data, bytemuck::bytes_of(&LayerOp {
                    p0: OFF_QKV_RAW,
                    p1: OFF_QKV_ACT,
                    p2: fp_map[&format!("{p}.conv1d.weight")],
                    p3: linear_idx * 3 * 8192,
                    p4: 0, p5: 0, p6: 0, p7: 0,
                }));
                commands.push(OpCmd::DeltanetConv { slot: sc });

                let ss = push_op(&mut ops_data, bytemuck::bytes_of(&LayerOp {
                    p0: OFF_QKV_ACT,
                    p1: OFF_Z,
                    p2: OFF_B,
                    p3: OFF_A,
                    p4: fp_map[&format!("{p}.A_log")],
                    p5: fp_map[&format!("{p}.dt_bias")],
                    p6: fp_map[&format!("{p}.norm.weight")],
                    p7: ssm_base_off + linear_idx * 32 * 128 * 128,
                }));
                commands.push(OpCmd::DeltanetSsm { slot: ss });
                emit_matvec(&format!("{p}.out_proj.weight"), OFF_ATTN_CORE, OFF_ATTN_OUT, &mut ops_data, &mut commands)?;
                linear_idx += 1;
            } else {
                let p = format!("model.language_model.layers.{l}.self_attn");
                emit_multi(
                    &[
                        (&format!("{p}.q_proj.weight"), OFF_QKV_ACT),
                        (&format!("{p}.k_proj.weight"), OFF_K_RAW),
                        (&format!("{p}.v_proj.weight"), OFF_V_RAW),
                    ],
                    OFF_MIXED_X,
                    &mut ops_data,
                    &mut commands,
                )?;

                let kv_layer_base = full_idx * KV_LAYER_FLOATS;
                let qk_op = LayerOp {
                    p0: OFF_QKV_ACT,
                    p1: OFF_K_RAW,
                    p2: OFF_V_RAW,
                    p3: fp_map[&format!("{p}.q_norm.weight")],
                    p4: fp_map[&format!("{p}.k_norm.weight")],
                    p5: kv_layer_base,
                    p6: 0, // pos (updated per token)
                    p7: OFF_Q_ROT,
                };
                let s_qk = push_op(&mut ops_data, bytemuck::bytes_of(&qk_op));
                fa_qk_slots.push((s_qk, qk_op));
                commands.push(OpCmd::FullAttnQkRope { slot: s_qk, kv_only: false });

                let gqa_op = LayerOp {
                    p0: OFF_Q_ROT,
                    p1: OFF_QKV_ACT,
                    p2: kv_layer_base,
                    p3: 1, // seq_len (updated per token)
                    p4: OFF_ATTN_CORE,
                    p5: 0, p6: 0, p7: 0,
                };
                let s_gqa = push_op(&mut ops_data, bytemuck::bytes_of(&gqa_op));
                fa_gqa_slots.push((s_gqa, gqa_op));
                commands.push(OpCmd::FullAttnGqa { slot: s_gqa });

                emit_matvec(&format!("{p}.o_proj.weight"), OFF_ATTN_CORE, OFF_ATTN_OUT, &mut ops_data, &mut commands)?;
                full_idx += 1;
            }

            // MLP block
            emit_hc(&format!("model.language_model.layers.{l}.mlp_hyper_connection"), true, Some((OFF_ATTN_OUT, OFF_INJ)), &mut ops_data, &mut commands)?;
            let pm = format!("model.language_model.layers.{l}.mlp");
            emit_multi(
                &[
                    (&format!("{pm}.shared_expert.gate_proj.weight"), OFF_SH_GATE),
                    (&format!("{pm}.shared_expert.up_proj.weight"), OFF_SH_UP),
                ],
                OFF_MIXED_X,
                &mut ops_data,
                &mut commands,
            )?;
            let s_shsw = push_op(&mut ops_data, bytemuck::bytes_of(&LayerOp {
                p0: OFF_SH_GATE, p1: OFF_SH_UP, p2: OFF_SH_ACT, p3: 512, p4: 0, p5: 0, p6: 0, p7: 0,
            }));
            commands.push(OpCmd::ShSwiglu { slot: s_shsw });
            emit_matvec(&format!("{pm}.shared_expert.down_proj.weight"), OFF_SH_ACT, OFF_SH_OUT, &mut ops_data, &mut commands)?;
            emit_matvec(&format!("{pm}.shared_expert_gate.weight"), OFF_MIXED_X, OFF_SH_G_LOGIT, &mut ops_data, &mut commands)?;
            let s_shsc = push_op(&mut ops_data, bytemuck::bytes_of(&LayerOp {
                p0: OFF_SH_OUT, p1: OFF_SH_G_LOGIT, p2: 2048, p3: 0, p4: 0, p5: 0, p6: 0, p7: 0,
            }));
            commands.push(OpCmd::ShScale { slot: s_shsc });

            emit_matvec(&format!("{pm}.gate.weight"), OFF_MIXED_X, OFF_ROUTER_LOGITS, &mut ops_data, &mut commands)?;
            // With the oracle probe, retain the choices from all target layers.
            // The router and both expert passes must refer to the same slot.
            let route_off = if trace_routing { (l * ROUTE_WORDS) as u32 } else { 0 };
            let s_rt = push_op(&mut ops_data, bytemuck::bytes_of(&LayerOp {
                p0: OFF_ROUTER_LOGITS, p1: OFF_TOP8_W, p2: route_off, p3: 0, p4: 0, p5: 0, p6: 0, p7: 0,
            }));
            commands.push(OpCmd::RouterTopk8 { slot: s_rt });

            let gu_name = format!("{pm}.experts.gate_up_proj");
            let dn_name = format!("{pm}.experts.down_proj");
            emit_moe(MoeOp {
                tensor_base: ((l * 2) * 256) as u32,
                m_rows: 1024,
                k_cols: 2048,
                is_high: is_high_map[&gu_name],
                signs_off: signs_off_map[&gu_name],
                x_off: OFF_MIXED_X,
                x_rot_off: OFF_X_ROT,
                y_off: OFF_MOE_GU,
                sh_out_off: OFF_SH_OUT,
                top8_idx_off: route_off,
                top8_w_off: OFF_TOP8_W,
                sub_gain_low: 0.60,
            }, false, &mut ops_data, &mut commands);

            let s_sw8 = push_op(&mut ops_data, bytemuck::bytes_of(&LayerOp {
                p0: OFF_MOE_GU, p1: OFF_MOE_ACT, p2: 512, p3: 1024, p4: 0, p5: 0, p6: 0, p7: 0,
            }));
            commands.push(OpCmd::Swiglu8 { slot: s_sw8 });

            emit_moe(MoeOp {
                tensor_base: ((l * 2 + 1) * 256) as u32,
                m_rows: 2048,
                k_cols: 512,
                is_high: is_high_map[&dn_name],
                signs_off: signs_off_map[&dn_name],
                x_off: OFF_MOE_ACT,
                x_rot_off: OFF_X_ROT,
                y_off: OFF_MLP_OUT,
                sh_out_off: OFF_SH_OUT,
                top8_idx_off: route_off,
                top8_w_off: OFF_TOP8_W,
                sub_gain_low: 0.60,
            }, true, &mut ops_data, &mut commands);

            pending_add = Some((OFF_MLP_OUT, OFF_INJ));
        }

        // Final mixer + lm_head + argmax
        emit_hc("model.language_model.hyper_connection_mixer", false, pending_add.take(), &mut ops_data, &mut commands)?;
        let head_start = commands.len();
        emit_matvec("lm_head.weight", OFF_MIXED_X, OFF_LOGITS, &mut ops_data, &mut commands)?;
        let lm_m = model.index.tensors["lm_head.weight"].shape[0] as u32;
        let s_am = push_op(&mut ops_data, bytemuck::bytes_of(&MatvecOp {
            slab_idx: 0, scales_off: 0, quants_off: 0,
            m_rows: lm_m, k_cols: 0, x_off: OFF_LOGITS, y_off: 0, aux_off: 0,
        }));
        commands.push(OpCmd::Argmax { slot: s_am });

        // 4b) Optional MTP 1-layer speculative draft schedule
        let mtp = if mtp_loaded.is_some() {
            let mut mtp_cmds = Vec::new();
            // vLLM/SGLang residual_linear_shared: use all four streams before the
            // target's final mixer. The draft block has its own final mixer.
            let pre_fc = LayerOp {
                p0: OFF_PLE_EMB,
                p1: OFF_HC_NORMED_DIV,
                p2: fp_map["mtp.pre_fc_norm_embedding.weight"],
                p3: OFF_HYPER,
                p4: fp_map["mtp.pre_fc_norm_hidden.weight"],
                p5: OFF_HC_NORMED,
                p6: 0, p7: 0,
            };
            let s_pre = push_op(&mut ops_data, bytemuck::bytes_of(&pre_fc));
            mtp_cmds.push(OpCmd::MtpPreFc { slot: s_pre });
            emit_matvec("mtp.fc_embedding.weight", OFF_HC_NORMED_DIV, OFF_ATTN_OUT, &mut ops_data, &mut mtp_cmds)?;
            let (fh_meta, fh_loc) = resolve_meta("mtp.fc_hidden.weight")?;
            let (slab_idx, fh_off) = fh_loc.ok_or("MTP fc_hidden must be Q8_0")?;
            if fh_meta.shape != [2048, 2048] {
                return Err("MTP fc_hidden must be 2048x2048".into());
            }
            let s_hidden = push_op(&mut ops_data, bytemuck::bytes_of(&MatvecOp {
                slab_idx, scales_off: fh_off, quants_off: fh_off + fh_meta.scales_nbytes as u32,
                m_rows: 2048, k_cols: 2048, x_off: OFF_HC_NORMED, y_off: OFF_HYPER,
                aux_off: OFF_ATTN_OUT,
            }));
            mtp_cmds.push(OpCmd::MtpHidden { slot: s_hidden, m: 2048, slab: slab_idx });

            emit_hc("mtp.layers.0.attn_hyper_connection", true, None, &mut ops_data, &mut mtp_cmds)?;
            let p = "mtp.layers.0.self_attn";
            let mut kv_cmds = mtp_cmds.clone();
            let mtp_kv_base = 10 * KV_LAYER_FLOATS;
            let mqk_op = LayerOp {
                p0: OFF_QKV_ACT, p1: OFF_K_RAW, p2: OFF_V_RAW,
                p3: fp_map[&format!("{p}.q_norm.weight")],
                p4: fp_map[&format!("{p}.k_norm.weight")],
                p5: mtp_kv_base, p6: 0, p7: OFF_Q_ROT,
            };
            let kv_op = LayerOp { p0: u32::MAX, ..mqk_op };
            let s_kv = push_op(&mut ops_data, bytemuck::bytes_of(&kv_op));
            emit_multi(
                &[
                    (&format!("{p}.k_proj.weight"), OFF_K_RAW),
                    (&format!("{p}.v_proj.weight"), OFF_V_RAW),
                ],
                OFF_MIXED_X,
                &mut ops_data,
                &mut kv_cmds,
            )?;
            kv_cmds.push(OpCmd::FullAttnQkRope { slot: s_kv, kv_only: true });

            emit_multi(
                &[
                    (&format!("{p}.q_proj.weight"), OFF_QKV_ACT),
                    (&format!("{p}.k_proj.weight"), OFF_K_RAW),
                    (&format!("{p}.v_proj.weight"), OFF_V_RAW),
                ],
                OFF_MIXED_X,
                &mut ops_data,
                &mut mtp_cmds,
            )?;
            let s_mqk = push_op(&mut ops_data, bytemuck::bytes_of(&mqk_op));
            mtp_cmds.push(OpCmd::FullAttnQkRope { slot: s_mqk, kv_only: false });
            // QSA selects all causal tokens below the checkpoint's 2048-token
            // budget; MAX_SEQ=512 is therefore exactly dense GQA here.
            let mgqa_op = LayerOp {
                p0: OFF_Q_ROT, p1: OFF_QKV_ACT, p2: mtp_kv_base, p3: 1, p4: OFF_ATTN_CORE,
                p5: 0, p6: 0, p7: 0,
            };
            let s_mgqa = push_op(&mut ops_data, bytemuck::bytes_of(&mgqa_op));
            mtp_cmds.push(OpCmd::FullAttnGqa { slot: s_mgqa });
            emit_matvec(&format!("{p}.o_proj.weight"), OFF_ATTN_CORE, OFF_ATTN_OUT, &mut ops_data, &mut mtp_cmds)?;

            emit_hc("mtp.layers.0.mlp_hyper_connection", true, Some((OFF_ATTN_OUT, OFF_INJ)), &mut ops_data, &mut mtp_cmds)?;
            let pm = "mtp.layers.0.mlp";
            emit_multi(
                &[
                    (&format!("{pm}.shared_expert.gate_proj.weight"), OFF_SH_GATE),
                    (&format!("{pm}.shared_expert.up_proj.weight"), OFF_SH_UP),
                ],
                OFF_MIXED_X,
                &mut ops_data,
                &mut mtp_cmds,
            )?;
            let s_shsw = push_op(&mut ops_data, bytemuck::bytes_of(&LayerOp {
                p0: OFF_SH_GATE, p1: OFF_SH_UP, p2: OFF_SH_ACT, p3: 512, p4: 0, p5: 0, p6: 0, p7: 0,
            }));
            mtp_cmds.push(OpCmd::ShSwiglu { slot: s_shsw });
            emit_matvec(&format!("{pm}.shared_expert.down_proj.weight"), OFF_SH_ACT, OFF_SH_OUT, &mut ops_data, &mut mtp_cmds)?;
            emit_matvec(&format!("{pm}.shared_expert_gate.weight"), OFF_MIXED_X, OFF_SH_G_LOGIT, &mut ops_data, &mut mtp_cmds)?;
            let s_shsc = push_op(&mut ops_data, bytemuck::bytes_of(&LayerOp {
                p0: OFF_SH_OUT, p1: OFF_SH_G_LOGIT, p2: 2048, p3: 0, p4: 0, p5: 0, p6: 0, p7: 0,
            }));
            mtp_cmds.push(OpCmd::ShScale { slot: s_shsc });
            emit_matvec(&format!("{pm}.gate.weight"), OFF_MIXED_X, OFF_ROUTER_LOGITS, &mut ops_data, &mut mtp_cmds)?;
            let s_rt = push_op(&mut ops_data, bytemuck::bytes_of(&LayerOp {
                p0: OFF_ROUTER_LOGITS, p1: OFF_TOP8_W, p2: 0, p3: 0, p4: 0, p5: 0, p6: 0, p7: 0,
            }));
            mtp_cmds.push(OpCmd::RouterTopk8 { slot: s_rt });

            // Both projections read the GPU router's selected expert IDs directly.
            let gu_name = format!("{pm}.experts.gate_up_proj");
            let dn_name = format!("{pm}.experts.down_proj");
            emit_moe(MoeOp {
                tensor_base: mtp_expert_base,
                m_rows: 1024, k_cols: 2048,
                is_high: is_high_map[&gu_name],
                signs_off: signs_off_map[&gu_name],
                x_off: OFF_MIXED_X, x_rot_off: OFF_X_ROT, y_off: OFF_MOE_GU, sh_out_off: OFF_SH_OUT,
                top8_idx_off: 0, top8_w_off: OFF_TOP8_W, sub_gain_low: 0.60,
            }, false, &mut ops_data, &mut mtp_cmds);
            let s_sw8 = push_op(&mut ops_data, bytemuck::bytes_of(&LayerOp {
                p0: OFF_MOE_GU, p1: OFF_MOE_ACT, p2: 512, p3: 1024, p4: 0, p5: 0, p6: 0, p7: 0,
            }));
            mtp_cmds.push(OpCmd::Swiglu8 { slot: s_sw8 });
            emit_moe(MoeOp {
                tensor_base: mtp_expert_base + 256,
                m_rows: 2048, k_cols: 512,
                is_high: is_high_map[&dn_name],
                signs_off: signs_off_map[&dn_name],
                x_off: OFF_MOE_ACT, x_rot_off: OFF_X_ROT, y_off: OFF_MLP_OUT, sh_out_off: OFF_SH_OUT,
                top8_idx_off: 0, top8_w_off: OFF_TOP8_W, sub_gain_low: 0.60,
            }, true, &mut ops_data, &mut mtp_cmds);
            emit_hc("mtp.hyper_connection_mixer", false, Some((OFF_MLP_OUT, OFF_INJ)), &mut ops_data, &mut mtp_cmds)?;
            let mtp_head_start = mtp_cmds.len();
            emit_matvec("lm_head.weight", OFF_MIXED_X, OFF_LOGITS, &mut ops_data, &mut mtp_cmds)?;
            mtp_cmds.push(OpCmd::Argmax { slot: s_am });

            // Only recursive draft steps use the small vocabulary. Keep the
            // full head on the first draft and all target verification lanes.
            let (head_meta, head_loc) = resolve_meta("lm_head.weight")?;
            let (slab, head_off) = head_loc.ok_or("MTP shortlist requires Q8_0 lm_head")?;
            let k = head_meta.shape[1] as u32;
            let mut shortlist_head = Vec::with_capacity(2 + STOP_TOKENS.len());
            let mut row = 0u32;
            let ranges = std::iter::once((0, MTP_SHORTLIST_ROWS)).chain(STOP_TOKENS.map(|id| (id, 1)));
            for (start, rows) in ranges {
                if start + rows > lm_m as usize { return Err("MTP shortlist exceeds vocabulary".into()); }
                let m = rows as u32;
                let start = start as u32;
                let slot = push_op(&mut ops_data, bytemuck::bytes_of(&MatvecOp {
                    slab_idx: slab,
                    scales_off: head_off + start * (k / 32) * 2,
                    quants_off: head_off + head_meta.scales_nbytes as u32 + start * k,
                    m_rows: m, k_cols: k, x_off: OFF_MIXED_X, y_off: OFF_LOGITS + row, aux_off: 0,
                }));
                let tiled = m == MTP_SHORTLIST_ROWS as u32 && k % 256 == 0;
                let layout = if tiled { Q8Layout::Tiled } else { Q8Layout::RowMajor };
                shortlist_head.push(OpCmd::Q8Matvec { slot, m, slab, layout });
                row += m;
            }
            let slot = push_op(&mut ops_data, bytemuck::bytes_of(&MatvecOp {
                slab_idx: 0, scales_off: 0, quants_off: 0, m_rows: row,
                k_cols: 0, x_off: OFF_LOGITS, y_off: 0, aux_off: 0,
            }));
            shortlist_head.push(OpCmd::Argmax { slot });
            Some(MtpData {
                commands: mtp_cmds, head_start: mtp_head_start, shortlist_head, kv_commands: kv_cmds,
                pre_fc_slot: (s_pre, pre_fc), fa_qk_slot: (s_mqk, mqk_op),
                kv_slot: (s_kv, kv_op), fa_gqa_slot: (s_mgqa, mgqa_op), next_pos: 0,
            })
        } else {
            None
        };

        let ops_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ops_buf"),
            contents: &ops_data,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // 5) Create pipelines & explicit BindGroupLayouts with dynamic uniform offset
        let bgl_q8_0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_q8_0"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: NonZeroU64::new(OPS_STRIDE) }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: NonZeroU64::new(OPS_STRIDE) }, count: None },
            ],
        });
        let bgl_e8_0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_e8_0"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: NonZeroU64::new(OPS_STRIDE) }, count: None },
            ],
        });
        let bgl_layers_0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_layers_0"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 5, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: NonZeroU64::new(OPS_STRIDE) }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 6, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let slab_entries_layout: Vec<wgpu::BindGroupLayoutEntry> = (0..MAX_SLABS as u32)
            .map(|b| wgpu::BindGroupLayoutEntry {
                binding: b,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let bgl_slabs_1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_slabs_1"),
            entries: &slab_entries_layout,
        });
        let bgl_q8_slabs = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_q8_slabs"),
            entries: &slab_entries_layout[..4],
        });

        let bg_q8_0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_q8_0"),
            layout: &bgl_q8_0,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: state_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: fp_weights_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: argmax_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &ops_buf, offset: 0, size: NonZeroU64::new(OPS_STRIDE) }) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &ops_buf, offset: 0, size: NonZeroU64::new(OPS_STRIDE) }) },
            ],
        });
        let bg_e8_0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_e8_0"),
            layout: &bgl_e8_0,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: state_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: expert_metas_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: expert_aux_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: top8_idx_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &ops_buf, offset: 0, size: NonZeroU64::new(OPS_STRIDE) }) },
            ],
        });
        let bg_layers_0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_layers_0"),
            layout: &bgl_layers_0,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: state_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: fp_weights_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: kv_cache_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: linear_state_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: top8_idx_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &ops_buf, offset: 0, size: NonZeroU64::new(OPS_STRIDE) }) },
                wgpu::BindGroupEntry { binding: 6, resource: linear_state_snap_buf.as_entire_binding() },
            ],
        });
        let slab_bg_entries: Vec<wgpu::BindGroupEntry> = (0..MAX_SLABS)
            .map(|b| {
                let buf = model.slabs.get(b).map(|s| &s.buffer)
                    .or_else(|| mtp_loaded.as_ref().filter(|_| b as u32 == mtp_slab_idx).map(|(_, buf, _)| buf))
                    .unwrap_or(&model.slabs[0].buffer);
                wgpu::BindGroupEntry {
                    binding: b as u32,
                    resource: buf.as_entire_binding(),
                }
            })
            .collect();
        let bg_slabs_1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_slabs_1"),
            layout: &bgl_slabs_1,
            entries: &slab_bg_entries,
        });
        let bg_e8_direct_slabs = if e8_direct {
            slab_bg_entries.iter().map(|slab| {
                // Specialization reads only binding 0. Keep the same layout
                // for the unspecialized path, FWHT, and down reduction.
                let mut entries = slab_bg_entries.clone();
                entries[0].resource = slab.resource.clone();
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bg_e8_direct_slabs"),
                    layout: &bgl_slabs_1,
                    entries: &entries,
                })
            }).collect()
        } else {
            Vec::new()
        };
        let bg_q8_slabs = q8_slab_groups.iter().map(|slabs| {
            let entries = std::array::from_fn::<_, 4, _>(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: slab_bg_entries[slabs[i] as usize].resource.clone(),
            });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_q8_slabs"),
                layout: &bgl_q8_slabs,
                entries: &entries,
            })
        }).collect();

        let pl_q8 = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_q8"),
            bind_group_layouts: &[&bgl_q8_0, &bgl_q8_slabs],
            push_constant_ranges: &[],
        });
        let pl_q8_aux = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_q8_aux"),
            bind_group_layouts: &[&bgl_q8_0],
            push_constant_ranges: &[],
        });
        let pl_e8 = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_e8"),
            bind_group_layouts: &[&bgl_e8_0, &bgl_slabs_1],
            push_constant_ranges: &[],
        });
        let pl_layers = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pl_layers"),
            bind_group_layouts: &[&bgl_layers_0],
            push_constant_ranges: &[],
        });

        let m_q8 = device.create_shader_module(wgpu::include_wgsl!("shaders/gpu_q8.wgsl"));
        let m_e8 = device.create_shader_module(wgpu::include_wgsl!("shaders/gpu_e8.wgsl"));
        let m_ly = device.create_shader_module(wgpu::include_wgsl!("shaders/gpu_layers.wgsl"));

        let mk_with = |layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, entry: &str, compilation_options: wgpu::PipelineCompilationOptions<'_>| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(layout),
                module,
                entry_point: Some(entry),
                compilation_options,
                cache: None,
            })
        };
        let mk = |layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, entry: &str| {
            mk_with(layout, module, entry, Default::default())
        };
        let direct_slab = HashMap::from([("Q8_DIRECT_SLAB".to_owned(), 1.0)]);
        let mk_direct = |entry: &str| mk_with(&pl_q8, &m_q8, entry, wgpu::PipelineCompilationOptions {
            constants: &direct_slab,
            ..Default::default()
        });

        // Load PLE integer buffers on CPU
        let read_i64 = |name: &str| -> Result<Vec<i64>, String> {
            let meta = model.index.tensors.get(name).ok_or_else(|| format!("Missing {name}"))?;
            let off = meta.offset as usize;
            let len = meta.nbytes as usize;
            Ok(bytemuck::cast_slice::<u8, i64>(&bin_mmap[off..off + len]).to_vec())
        };
        let ple_mults = read_i64("model.language_model.layers.1.ple.ple_embedding.layer_multipliers")?;
        let ple_vocab_sizes = read_i64("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes")?;
        let ple_offsets = read_i64("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets")?;

        eprintln!(
            "[GpuRunner] Compiled 1-submit 40-layer pipeline ({} ops, {:.1} MiB fp_weights)",
            commands.len(),
            fp_bytes as f64 / (1024.0 * 1024.0),
        );

        let p_q8 = mk_direct("q8_matvec_state");
        let p_q8_1row = mk_direct("q8_matvec_1row");
        let p_q8_multi = mk(&pl_q8, &m_q8, "q8_matvec_multi");
        let p_q8_multi_direct = mk_direct("q8_matvec_multi");
        let q8_tiled = std::env::var("QWEN4_Q8_TILED");
        let mk_tiled = |entry, merged: bool| {
            std::array::from_fn(|i| mk_with(&pl_q8, &m_q8, entry, wgpu::PipelineCompilationOptions {
                constants: &HashMap::from([
                    ("Q8_DIRECT_SLAB".to_owned(), 1.0),
                    ("Q8_BATCH".to_owned(), (i + 1) as f64),
                    ("Q8_MERGED".to_owned(), f64::from(u8::from(merged))),
                ]),
                ..Default::default()
            }))
        };
        let p_q8_multi_tiled = matches!(q8_tiled.as_deref(), Ok("1" | "all")).then(|| mk_tiled("q8_matvec_tiled", true));
        let p_q8_matvec_tiled = (q8_tiled.as_deref() == Ok("all")).then(|| mk_tiled("q8_matvec_tiled", false));
        let p_q8_packed = (!model.packed_q8.is_empty()).then(|| {
            [mk_tiled("q8_matvec_packed", false), mk_tiled("q8_matvec_packed", true)]
        });
        let p_fp = mk(&pl_q8_aux, &m_q8, "fp_matvec_state");
        let p_argmax = mk(&pl_q8_aux, &m_q8, "argmax_state");
        let p_fwht = mk(&pl_e8, &m_e8, "fwht_batch");
        let p_fwht_pair = e8_pair.then(|| mk_with(&pl_e8, &m_e8, "fwht_batch", wgpu::PipelineCompilationOptions {
            constants: &HashMap::from([("E8_PAIR_ROUTES".to_owned(), 1.0)]),
            ..Default::default()
        }));
        let e8_shuffle = std::env::var("QWEN4_E8_SHUFFLE").as_deref() == Ok("1");
        let mk_moe = |direct: bool, quant_mode: u32| {
            let constants = HashMap::from([
                ("E8_SHUFFLE_REDUCE".to_owned(), f64::from(u8::from(e8_shuffle))),
                ("E8_DIRECT_SLAB".to_owned(), f64::from(u8::from(direct))),
                ("E8_QUANT_MODE".to_owned(), f64::from(quant_mode)),
                ("E8_MED_LUT".to_owned(), f64::from(u8::from(e8_med_lut))),
            ]);
            let mk_e8 = |entry| mk_with(&pl_e8, &m_e8, entry, wgpu::PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            });
            MoePipelines {
                gate_up: mk_e8("e8_moe_gate_up_8"),
                down: mk_e8("e8_moe_down_8"),
                down_tiled: (e8_down_tile && direct && quant_mode == 1).then(|| mk_e8("e8_moe_down_high_tile4")),
                pair: (e8_pair && direct).then(|| std::array::from_fn(|i| {
                    let mut constants = constants.clone();
                    constants.insert("E8_PAIR_DOWN".to_owned(), i as f64);
                    mk_with(&pl_e8, &m_e8, "e8_moe_pair_8", wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    })
                })),
            }
        };
        let p_moe = mk_moe(false, 0);
        let p_moe_direct = e8_direct.then(|| [mk_moe(true, 2), mk_moe(true, 1)]);
        let p_moe_reduce = mk(&pl_e8, &m_e8, "moe_reduce_8");
        let p_hc_norm = mk(&pl_layers, &m_ly, "hc_norm_div");
        let p_silu = mk(&pl_layers, &m_ly, "silu_inplace");
        let p_hc_mix = mk(&pl_layers, &m_ly, "hc_mix");
        let p_hyper_add = mk(&pl_layers, &m_ly, "hyper_add");
        let p_ple = mk(&pl_layers, &m_ly, "ple_layer_1_combine");
        let p_dn_conv = mk(&pl_layers, &m_ly, "deltanet_conv1d");
        let p_dn_ssm = mk(&pl_layers, &m_ly, "deltanet_ssm");
        let p_fa_qk = mk(&pl_layers, &m_ly, "full_attn_qk_rope");
        let p_fa_gqa = mk(&pl_layers, &m_ly, "full_attn_gqa");
        let p_router = mk(&pl_layers, &m_ly, "router_topk_8");
        let p_swiglu8 = mk(&pl_layers, &m_ly, "swiglu_batch");
        let p_sh_swiglu = mk(&pl_layers, &m_ly, "sh_swiglu");
        let p_sh_scale = mk(&pl_layers, &m_ly, "sh_scale");
        let p_mtp_pre_fc = mk(&pl_layers, &m_ly, "mtp_pre_fc");
        let p_mtp_hidden = mk_direct("q8_mtp_hidden");
        let routing_probe = trace_routing.then(|| RoutingProbe::new(&device, &model.index, top8_idx_buf)).transpose()?;

        Ok(Self {
            model,
            device,
            queue,
            bin_mmap,
            p_q8,
            p_q8_1row,
            p_q8_multi,
            p_q8_multi_direct,
            p_q8_multi_tiled,
            p_q8_matvec_tiled,
            p_q8_packed,
            p_fp,
            p_argmax,
            p_fwht,
            p_fwht_pair,
            p_moe,
            p_moe_direct,
            p_moe_reduce,
            p_hc_norm,
            p_silu,
            p_hc_mix,
            p_hyper_add,
            p_ple,
            p_dn_conv,
            p_dn_ssm,
            p_fa_qk,
            p_fa_gqa,
            p_router,
            p_swiglu8,
            p_sh_swiglu,
            p_sh_scale,
            p_mtp_pre_fc,
            p_mtp_hidden,
            state_buf,
            kv_cache_buf,
            linear_state_buf,
            linear_state_snap_buf,
            ops_buf,
            argmax_buf,
            readback_buf,
            routing_probe,
            bg_q8_0,
            bg_q8_slabs,
            bg_e8_0,
            bg_layers_0,
            bg_slabs_1,
            bg_e8_direct_slabs,
            commands,
            head_start,
            fa_qk_slots,
            fa_gqa_slots,
            ple_mults,
            ple_vocab_sizes,
            ple_offsets,
            ple_prev_tokens: [248044; 2],
            ple_snaps: [[248044; 2]; MAX_BATCH - 1],
            mtp,
        })
    }

    pub fn reset_state(&mut self) {
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.clear_buffer(&self.linear_state_buf, 0, None);
        self.queue.submit(Some(enc.finish()));
        self.ple_prev_tokens = [248044; 2];
        if let Some(mtp) = self.mtp.as_mut() {
            // KV caches only read the written prefix; stale entries are never visible.
            mtp.next_pos = 0;
        }
    }

    fn embed_token(&self, token_id: usize) -> Vec<f32> {
        let meta = &self.model.index.tensors["model.language_model.embed_tokens.weight"];
        let hidden = meta.shape[1];
        let blocks_per_row = hidden / 32;
        let scales_off = meta.offset as usize + token_id * blocks_per_row * 2;
        let quants_off = meta.offset as usize + meta.scales_nbytes as usize + token_id * hidden;
        let s_buf = &self.bin_mmap[scales_off..scales_off + blocks_per_row * 2];
        let q_buf = &self.bin_mmap[quants_off..quants_off + hidden];
        let mut out = vec![0.0f32; hidden];
        for b in 0..blocks_per_row {
            let sc = f16::from_bits(u16::from_le_bytes([s_buf[b * 2], s_buf[b * 2 + 1]])).to_f32();
            for j in 0..32 {
                out[b * 32 + j] = (q_buf[b * 32 + j] as i8 as f32) * sc;
            }
        }
        out
    }

    fn lookup_engram_2048(&mut self, token_id: usize) -> Vec<f32> {
        let eos: i64 = 248044;
        let t0 = token_id as i64;
        let t1 = if t0 == eos { eos } else { self.ple_prev_tokens[1] };
        let t2 = if t0 == eos || t1 == eos { eos } else { self.ple_prev_tokens[0] };
        self.ple_prev_tokens = [self.ple_prev_tokens[1], t0];

        let mmap = self.model.engram_mmap.as_ref().unwrap();
        let shard_dim = self.model.index.engram_table.shard_shape[1];
        let is_bf16 = self.model.index.engram_table.dtype == "bfloat16";

        let mut embeddings = Vec::with_capacity(2048);
        for ngram in 2..=3usize {
            let start_h = (ngram - 2) * 8;
            let mut mixed_id = t0.wrapping_mul(self.ple_mults[0]);
            if ngram >= 2 { mixed_id ^= t1.wrapping_mul(self.ple_mults[1]); }
            if ngram >= 3 { mixed_id ^= t2.wrapping_mul(self.ple_mults[2]); }
            for h in 0..8usize {
                let idx = start_h + h;
                let vs = self.ple_vocab_sizes[idx];
                let rem = mixed_id.rem_euclid(vs);
                let global_row = (self.ple_offsets[idx] + rem) as usize;
                let byte_off = global_row * shard_dim * 2;
                let slice = &mmap[byte_off..byte_off + shard_dim * 2];
                for chunk in slice.chunks_exact(2) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    let val = if is_bf16 { f32::from_bits((bits as u32) << 16) } else { f16::from_bits(bits).to_f32() };
                    embeddings.push(val);
                }
            }
        }
        embeddings
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    fn dispatch_experts(&self, cp: &mut wgpu::ComputePass, slot: u32, m: u32, bs: u32, direct: Option<MoeDirect>, down: bool) {
        let (pipes, slabs) = match (direct, &self.p_moe_direct) {
            (Some(d), Some(p)) => (&p[usize::from(d.is_high)], &self.bg_e8_direct_slabs[d.slab]),
            _ => (&self.p_moe, &self.bg_slabs_1),
        };
        let tiled = pipes.down_tiled.as_ref().filter(|_| direct.is_some_and(|d| d.tile_down));
        let pair = pipes.pair.as_ref().filter(|_| bs == 2);
        let (pipeline, rows_per_group) = match (down, pair, tiled) {
            (_, Some(p), _) => (&p[usize::from(down)], 1),
            (true, _, Some(p)) => (p, E8_DOWN_TILE_ROWS),
            (true, _, None) => (&pipes.down, 1),
            (false, _, _) => (&pipes.gate_up, 1),
        };
        cp.set_pipeline(pipeline);
        cp.set_bind_group(0, &self.bg_e8_0, &[slot * OPS_STRIDE as u32]);
        cp.set_bind_group(1, slabs, &[]);
        cp.dispatch_workgroups(m / rows_per_group, 8, bs);
    }

    fn encode_cmds(&self, cp: &mut wgpu::ComputePass, cmds: &[OpCmd], bs: u32) {
        for &cmd in cmds {
            match cmd {
                OpCmd::Q8Matvec { slot, m, slab, layout } => {
                    cp.set_bind_group(0, &self.bg_q8_0, &[slot * OPS_STRIDE as u32, 0]);
                    cp.set_bind_group(1, &self.bg_q8_slabs[slab as usize], &[]);
                    let tile = match layout {
                        Q8Layout::Packed => Some(&self.p_q8_packed.as_ref().unwrap()[0]),
                        Q8Layout::Tiled => self.p_q8_matvec_tiled.as_ref(),
                        Q8Layout::RowMajor => None,
                    };
                    if let Some(p) = tile {
                        cp.set_pipeline(&p[bs as usize - 1]);
                        let n_wg = m.div_ceil(8);
                        cp.dispatch_workgroups(n_wg.min(65535), n_wg.div_ceil(65535), 1);
                    } else if m <= 8192 {
                        cp.set_pipeline(&self.p_q8_1row);
                        cp.dispatch_workgroups(m, 1, 1);
                    } else {
                        cp.set_pipeline(&self.p_q8);
                        let n_wg = (m + 15) / 16;
                        cp.dispatch_workgroups(n_wg.min(65535), (n_wg + 65534) / 65535, 1);
                    }
                }
                OpCmd::Q8Multi { slot, total_rows, slab_group, layout } => {
                    let tile = match layout {
                        Q8Layout::Packed => Some(&self.p_q8_packed.as_ref().unwrap()[1]),
                        Q8Layout::Tiled => self.p_q8_multi_tiled.as_ref(),
                        Q8Layout::RowMajor => None,
                    };
                    let (pipeline, rows_per_group) = match tile {
                        Some(p) => (&p[bs as usize - 1], 8),
                        _ if slab_group < MAX_SLABS => (&self.p_q8_multi_direct, 16),
                        _ => (&self.p_q8_multi, 16),
                    };
                    cp.set_pipeline(pipeline);
                    cp.set_bind_group(0, &self.bg_q8_0, &[0, slot * OPS_STRIDE as u32]);
                    cp.set_bind_group(1, &self.bg_q8_slabs[slab_group], &[]);
                    let n_wg = total_rows.div_ceil(rows_per_group);
                    let wx = n_wg.min(65535);
                    let wy = (n_wg + 65534) / 65535;
                    cp.dispatch_workgroups(wx, wy, 1);
                }
                OpCmd::FpMatvec { slot, m } => {
                    cp.set_pipeline(&self.p_fp);
                    cp.set_bind_group(0, &self.bg_q8_0, &[slot * OPS_STRIDE as u32, 0]);
                    cp.dispatch_workgroups(m, 1, 1);
                }
                OpCmd::Argmax { slot } => {
                    cp.set_pipeline(&self.p_argmax);
                    cp.set_bind_group(0, &self.bg_q8_0, &[slot * OPS_STRIDE as u32, 0]);
                    cp.dispatch_workgroups(1, bs, 1);
                }
                OpCmd::Fwht { slot, count } => {
                    // The gate FWHT is after the router and before either
                    // projection. The down FWHT must not replace the map.
                    let pair = self.p_fwht_pair.as_ref().filter(|_| bs == 2 && count == 1);
                    cp.set_pipeline(pair.unwrap_or(&self.p_fwht));
                    cp.set_bind_group(0, &self.bg_e8_0, &[slot * OPS_STRIDE as u32]);
                    cp.set_bind_group(1, &self.bg_slabs_1, &[]);
                    cp.dispatch_workgroups(count, bs, 1);
                }
                OpCmd::MoeGateUp8 { slot, m, direct } => {
                    self.dispatch_experts(cp, slot, m, bs, direct, false);
                }
                OpCmd::MoeDown8 { slot, m, direct } => {
                    self.dispatch_experts(cp, slot, m, bs, direct, true);
                    cp.set_pipeline(&self.p_moe_reduce);
                    cp.dispatch_workgroups((m + 255) / 256, bs, 1);
                }
                OpCmd::HcNormDiv { slot } => {
                    cp.set_pipeline(&self.p_hc_norm);
                    cp.set_bind_group(0, &self.bg_layers_0, &[slot * OPS_STRIDE as u32]);
                    cp.dispatch_workgroups(4, bs, 1);
                }
                OpCmd::SiluInplace { slot, n } => {
                    cp.set_pipeline(&self.p_silu);
                    cp.set_bind_group(0, &self.bg_layers_0, &[slot * OPS_STRIDE as u32]);
                    cp.dispatch_workgroups((n + 255) / 256, 1, 1);
                }
                OpCmd::HcMix { slot } => {
                    cp.set_pipeline(&self.p_hc_mix);
                    cp.set_bind_group(0, &self.bg_layers_0, &[slot * OPS_STRIDE as u32]);
                    cp.dispatch_workgroups(8, bs, 1);
                }
                OpCmd::HyperAdd { slot } => {
                    cp.set_pipeline(&self.p_hyper_add);
                    cp.set_bind_group(0, &self.bg_layers_0, &[slot * OPS_STRIDE as u32]);
                    cp.dispatch_workgroups(8, 4, 1);
                }
                OpCmd::PleCombine { slot } => {
                    cp.set_pipeline(&self.p_ple);
                    cp.set_bind_group(0, &self.bg_layers_0, &[slot * OPS_STRIDE as u32]);
                    cp.dispatch_workgroups(4, 1, 1);
                }
                OpCmd::DeltanetConv { slot } => {
                    cp.set_pipeline(&self.p_dn_conv);
                    cp.set_bind_group(0, &self.bg_layers_0, &[slot * OPS_STRIDE as u32]);
                    cp.dispatch_workgroups(16, 1, 1);
                }
                OpCmd::DeltanetSsm { slot } => {
                    cp.set_pipeline(&self.p_dn_ssm);
                    cp.set_bind_group(0, &self.bg_layers_0, &[slot * OPS_STRIDE as u32]);
                    cp.dispatch_workgroups(32, 1, 1);
                }
                OpCmd::FullAttnQkRope { slot, kv_only } => {
                    cp.set_pipeline(&self.p_fa_qk);
                    cp.set_bind_group(0, &self.bg_layers_0, &[slot * OPS_STRIDE as u32]);
                    cp.dispatch_workgroups(if kv_only { 2 } else { 18 }, bs, 1);
                }
                OpCmd::FullAttnGqa { slot } => {
                    cp.set_pipeline(&self.p_fa_gqa);
                    cp.set_bind_group(0, &self.bg_layers_0, &[slot * OPS_STRIDE as u32]);
                    cp.dispatch_workgroups(16, bs, 1);
                }
                OpCmd::RouterTopk8 { slot } => {
                    cp.set_pipeline(&self.p_router);
                    cp.set_bind_group(0, &self.bg_layers_0, &[slot * OPS_STRIDE as u32]);
                    cp.dispatch_workgroups(1, bs, 1);
                }
                OpCmd::Swiglu8 { slot } => {
                    cp.set_pipeline(&self.p_swiglu8);
                    cp.set_bind_group(0, &self.bg_layers_0, &[slot * OPS_STRIDE as u32]);
                    cp.dispatch_workgroups(2, 8, bs);
                }
                OpCmd::ShSwiglu { slot } => {
                    cp.set_pipeline(&self.p_sh_swiglu);
                    cp.set_bind_group(0, &self.bg_layers_0, &[slot * OPS_STRIDE as u32]);
                    cp.dispatch_workgroups(2, bs, 1);
                }
                OpCmd::ShScale { slot } => {
                    cp.set_pipeline(&self.p_sh_scale);
                    cp.set_bind_group(0, &self.bg_layers_0, &[slot * OPS_STRIDE as u32]);
                    cp.dispatch_workgroups(8, bs, 1);
                }
                OpCmd::MtpPreFc { slot } => {
                    cp.set_pipeline(&self.p_mtp_pre_fc);
                    cp.set_bind_group(0, &self.bg_layers_0, &[slot * OPS_STRIDE as u32]);
                    cp.dispatch_workgroups(2, bs, 1);
                }
                OpCmd::MtpHidden { slot, m, slab } => {
                    cp.set_pipeline(&self.p_mtp_hidden);
                    cp.set_bind_group(0, &self.bg_q8_0, &[slot * OPS_STRIDE as u32, 0]);
                    cp.set_bind_group(1, &self.bg_q8_slabs[slab as usize], &[]);
                    cp.dispatch_workgroups(m, bs, 1);
                }
            }
        }
    }

    fn write_layer_op(&self, slot: u32, op: &LayerOp) {
        self.queue.write_buffer(&self.ops_buf, u64::from(slot) * OPS_STRIDE, bytemuck::bytes_of(op));
    }

    fn read_argmax(&self, count: usize) -> Vec<usize> {
        let slice = self.readback_buf.slice(..(count * 4) as u64);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        let tokens = {
            let data = slice.get_mapped_range();
            bytemuck::cast_slice::<u8, u32>(&data).iter().map(|&x| x as usize).collect()
        };
        self.readback_buf.unmap();
        tokens
    }

    /// MTP row t uses target hidden[t] and the embedding of token[t+1]. For
    /// cache-only steps the lower scratch lanes are overwritten, but any source
    /// lanes at or above tokens.len() remain available for the next draft.
    fn run_mtp(&mut self, tokens: &[usize], pos: usize, src_lane: usize, pass: MtpPass) {
        let mtp = self.mtp.as_ref().expect("MTP weights are not loaded");
        let bs = tokens.len();
        assert!(bs != 0 && src_lane + bs <= MAX_BATCH && pos + bs <= MAX_SEQ);
        assert_eq!(pos, mtp.next_pos, "MTP KV prefix must be contiguous");
        let draft = pass != MtpPass::Cache;
        assert!(!draft || bs == 1);

        for (b, &token_id) in tokens.iter().enumerate() {
            let emb = self.embed_token(token_id);
            let off = (b * BATCH_STRIDE as usize + OFF_PLE_EMB as usize) as u64 * 4;
            self.queue.write_buffer(&self.state_buf, off, bytemuck::cast_slice(&emb));
        }
        self.queue.write_buffer(&self.state_buf, u64::from(OFF_BATCH_SIZE) * 4, bytemuck::bytes_of(&(bs as f32)));
        let (pre_slot, mut pre_op) = mtp.pre_fc_slot;
        pre_op.p6 = src_lane as u32;
        self.write_layer_op(pre_slot, &pre_op);

        let (qk_slot, mut qk_op) = if draft { mtp.fa_qk_slot } else { mtp.kv_slot };
        qk_op.p6 = pos as u32;
        self.write_layer_op(qk_slot, &qk_op);
        if draft {
            let (slot, mut op) = mtp.fa_gqa_slot;
            op.p3 = (pos + 1) as u32;
            self.write_layer_op(slot, &op);
        }

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            match pass {
                MtpPass::Cache => self.encode_cmds(&mut cp, &mtp.kv_commands, bs as u32),
                MtpPass::Draft => self.encode_cmds(&mut cp, &mtp.commands, 1),
                MtpPass::ShortDraft => {
                    self.encode_cmds(&mut cp, &mtp.commands[..mtp.head_start], 1);
                    self.encode_cmds(&mut cp, &mtp.shortlist_head, 1);
                }
            }
        }
        if draft {
            enc.copy_buffer_to_buffer(&self.argmax_buf, 0, &self.readback_buf, 0, (bs * 4) as u64);
        }
        self.queue.submit(Some(enc.finish()));
        self.mtp.as_mut().unwrap().next_pos = pos + bs;
    }

    /// Populate the MTP attention prefix without computing Q, MoE or logits.
    pub fn mtp_cache_gpu(&mut self, tokens: &[usize], pos: usize, src_lane: usize) {
        if !tokens.is_empty() {
            self.run_mtp(tokens, pos, src_lane, MtpPass::Cache);
        }
    }

    /// The first row uses real target hidden; deeper rows use the draft block's
    /// own pre-mixer hidden in lane 0. Only the first KV row is authoritative.
    pub fn mtp_draft_gpu(&mut self, mut token: usize, pos: usize, src_lane: usize, out: &mut [usize]) -> usize {
        assert!(!out.is_empty());
        let mut count = 0;
        for (i, proposal) in out.iter_mut().enumerate() {
            let (lane, pass) = if i == 0 { (src_lane, MtpPass::Draft) } else { (0, MtpPass::ShortDraft) };
            self.run_mtp(&[token], pos + i, lane, pass);
            let id = self.read_argmax(1)[0];
            token = if i != 0 && id >= MTP_SHORTLIST_ROWS { STOP_TOKENS[id - MTP_SHORTLIST_ROWS] } else { id };
            *proposal = token;
            count += 1;
            if STOP_TOKENS.contains(&token) { break; }
        }
        // Teacher-forced cache writes after verification replace the tentative
        // suffix before it is visible again, even when a draft was accepted.
        self.mtp.as_mut().unwrap().next_pos = pos + 1;
        count
    }

    /// Restore the packed recurrent state and CPU Engram history after the last
    /// accepted lane. Its target hidden and prefix KV already exist in place.
    pub fn restore_linear_snap(&mut self, lane: usize) {
        let mut enc = self.device.create_command_encoder(&Default::default());
        let sz = self.linear_state_buf.size();
        enc.copy_buffer_to_buffer(&self.linear_state_snap_buf, lane as u64 * sz, &self.linear_state_buf, 0, sz);
        self.queue.submit(Some(enc.finish()));
        self.ple_prev_tokens = self.ple_snaps[lane];
    }

    fn forward_batch(&mut self, tokens: &[usize], pos: usize, save_snap: bool, logits: bool, timing: Option<&ForwardTiming>) -> Vec<usize> {
        let bs = tokens.len();
        assert!((1..=MAX_BATCH).contains(&bs) && pos + bs <= MAX_SEQ);
        debug_assert!(logits || timing.is_none());
        let snap_count = if save_snap { bs - 1 } else { 0 };
        let control = [bs as f32, snap_count as f32];
        self.queue.write_buffer(&self.state_buf, u64::from(OFF_BATCH_SIZE) * 4, bytemuck::cast_slice(&control));

        for (b, &token_id) in tokens.iter().enumerate() {
            let b_off = (b as u64) * (BATCH_STRIDE as u64);
            let emb = self.embed_token(token_id);
            let mut hyper = Vec::with_capacity(8192);
            for _ in 0..4 { hyper.extend_from_slice(&emb); }
            self.queue.write_buffer(&self.state_buf, (b_off + OFF_HYPER as u64) * 4, bytemuck::cast_slice(&hyper));

            if self.model.engram_mmap.is_some() {
                let engram = self.lookup_engram_2048(token_id);
                self.queue.write_buffer(&self.state_buf, (b_off + OFF_PLE_EMB as u64) * 4, bytemuck::cast_slice(&engram));
            }
            if b < snap_count {
                self.ple_snaps[b] = self.ple_prev_tokens;
            }
        }

        for &(slot, mut op) in &self.fa_qk_slots {
            op.p6 = pos as u32;
            self.write_layer_op(slot, &op);
        }
        for &(slot, mut op) in &self.fa_gqa_slots {
            op.p3 = (pos + 1) as u32;
            self.write_layer_op(slot, &op);
        }

        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: timing.map(ForwardTiming::pass_writes),
            });
            let cmds = if logits { &self.commands[..] } else { &self.commands[..self.head_start] };
            if let Some(timing) = timing.filter(|t| !t.spans.is_empty()) {
                let mut start = 0;
                for (i, span) in timing.spans.iter().enumerate() {
                    self.encode_cmds(&mut cp, &cmds[start..span.end], bs as u32);
                    start = span.end;
                    if start < cmds.len() {
                        cp.write_timestamp(&timing.queries, i as u32 + 1);
                    }
                }
            } else {
                self.encode_cmds(&mut cp, cmds, bs as u32);
            }
        }
        if logits {
            enc.copy_buffer_to_buffer(&self.argmax_buf, 0, &self.readback_buf, 0, (bs * 4) as u64);
            if let Some(probe) = &self.routing_probe { probe.encode_copy(&mut enc); }
        }
        if let Some(timing) = timing {
            timing.resolve(&mut enc);
        }
        self.queue.submit(Some(enc.finish()));
        if logits { self.read_argmax(bs) } else { Vec::new() }
    }

    /// Process a known prefix; only the last batch needs logits.
    pub fn prefill_batch_gpu(&mut self, tokens: &[usize], pos: usize, logits: bool) -> Vec<usize> {
        self.forward_batch(tokens, pos, false, logits, None)
    }

    /// Verify speculative tokens and keep a checkpoint for each proper prefix.
    pub fn verify_batch_gpu(&mut self, tokens: &[usize], pos: usize) -> Vec<usize> {
        self.forward_batch(tokens, pos, tokens.len() > 1, true, None)
    }

    pub(crate) fn collect_routing(&self, batch: usize, stats: &mut RoutingStats) -> Result<(), String> {
        self.routing_probe.as_ref().ok_or("Oracle router probe is not enabled")?.collect(&self.device, batch, stats)
    }

    /// Run ALL 40 layers + lm_head + argmax in ONE GPU submit!
    pub fn forward_token_gpu(&mut self, token_id: usize, pos: usize) -> usize {
        self.forward_batch(&[token_id], pos, false, true, None)[0]
    }

    fn bench_verifier(&mut self, tokens: &[usize], context: usize, bs: usize, samples: usize, timing: Option<&ForwardTiming>) -> ForwardStats {
        self.reset_state();
        for (i, chunk) in tokens[..context].chunks(MAX_BATCH).enumerate() {
            let pos = i * MAX_BATCH;
            self.prefill_batch_gpu(chunk, pos, pos + chunk.len() == context);
        }
        let mut stats = ForwardStats::default();
        for (i, batch) in tokens[context..context + bs * samples].chunks_exact(bs).enumerate() {
            let t0 = Instant::now();
            self.forward_batch(batch, context + i * bs, bs > 1, true, timing);
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            stats.wall_ms += wall_ms;
            if let Some(timing) = timing { timing.collect(&self.device, &self.queue, wall_ms, &mut stats); }
        }
        stats
    }

    /// Time the real verifier schedule, without removing/reordering any dispatches.
    pub fn bench_breakdown(&mut self) {
        // Known chat prefix and teacher-forced continuation ("Write a short story about GPUs").
        let prompt = [248045usize, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 7734, 264, 2716, 3255, 883, 264, 4778, 21966, 13, 248046, 198, 248045, 74455, 198, 248068];
        let tokens: Vec<_> = prompt.iter().copied().cycle().take(MAX_SEQ).collect();
        let pass = ForwardTiming::new(&self.device, &self.commands, self.head_start, false);
        let detail = ForwardTiming::new(&self.device, &self.commands, self.head_start, true);
        if pass.is_none() {
            println!("[Bench] GPU timestamps unavailable on this device; reporting wall time only");
        } else if detail.is_none() {
            println!("[Bench] Per-stage timestamps unavailable; reporting whole compute passes");
        }
        const SAMPLES: usize = 6;
        let n = SAMPLES as f64;
        for context in [prompt.len(), 416] {
            for bs in 1..=MAX_BATCH {
                if context > prompt.len() && bs != 1 && bs != MAX_BATCH { continue; }
                let stats = self.bench_verifier(&tokens, context, bs, SAMPLES, pass.as_ref());
                let gpu = pass.as_ref().map_or(String::new(), |_| format!(", {}", stats.gpu_summary(SAMPLES)));
                println!("[Verifier ctx={context} B={bs}] {:.2} ms wall{gpu} (mean of {SAMPLES})", stats.wall_ms / n);
                if let Some(detail) = detail.as_ref().filter(|_| bs == 1 || bs == MAX_BATCH) {
                    let stats = self.bench_verifier(&tokens, context, bs, SAMPLES, Some(detail));
                    println!("  Stage markers: {:.2} ms wall, {} (includes synchronization)", stats.wall_ms / n, stats.gpu_summary(SAMPLES));
                    let gpu_samples = stats.gpu_samples as f64;
                    let mut stages: Vec<_> = stats.stages.into_iter().collect();
                    stages.sort_by(|a, b| (b.1).1.total_cmp(&(a.1).1));
                    for (label, (dispatches, ms)) in stages {
                        println!("  {label:26} {dispatches:4} dispatches | {:6.2} ms", ms / gpu_samples);
                    }
                }
            }
        }

        if self.has_mtp() {
            self.reset_state();
            let mut next_tok = 0usize;
            for (pos, &t) in prompt.iter().enumerate() {
                next_tok = self.forward_token_gpu(t, pos);
                if pos + 1 < prompt.len() {
                    self.mtp_cache_gpu(&[prompt[pos + 1]], pos, 0);
                }
            }
            let mut hits = 0usize;
            let mut total_ms = 0.0f64;
            let n_steps = 20usize;
            for step in 0..n_steps {
                let pos = prompt.len() + step;
                let tm = Instant::now();
                let mut draft = [0];
                self.mtp_draft_gpu(next_tok, pos - 1, 0, &mut draft);
                total_ms += tm.elapsed().as_secs_f64() * 1000.0;
                let actual = self.forward_token_gpu(next_tok, pos);
                if draft[0] == actual { hits += 1; }
                next_tok = actual;
            }
            println!(
                "[MTP] Draft latency: {:.2} ms/tok | Match rate: {}/{} ({:.1}%)",
                total_ms / (n_steps as f64),
                hits,
                n_steps,
                (hits as f64) * 100.0 / (n_steps as f64)
            );
        }
    }
}

#[cfg(test)]
fn shader_compiler(source: &str) -> impl Fn(&str, &[(&str, f64)]) {
    use wgpu::naga::back::{pipeline_constants::process_overrides, spv};
    use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

    let module = wgpu::naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    move |entry_point: &str, overrides: &[(&str, f64)]| {
        let constants = overrides.iter().map(|&(k, v)| (k.to_owned(), v)).collect();
        let (module, info) = process_overrides(&module, &info, &constants).unwrap();
        let options = spv::Options { lang_version: (1, 3), ..Default::default() };
        let pipeline = spv::PipelineOptions {
            shader_stage: wgpu::naga::ShaderStage::Compute,
            entry_point: entry_point.to_owned(),
        };
        spv::write_vec(&module, &info, &options, Some(&pipeline)).unwrap();
    }
}

#[cfg(test)]
#[test]
fn e8_pair_shader_specializations_compile_without_a_gpu() {
    let compile = shader_compiler(include_str!("shaders/gpu_e8.wgsl"));
    compile("fwht_batch", &[("E8_PAIR_ROUTES", 1.0)]);
    for quant_mode in [1.0, 2.0] {
        for down in [0.0, 1.0] {
            compile("e8_moe_pair_8", &[
                ("E8_DIRECT_SLAB", 1.0), ("E8_MED_LUT", 1.0),
                ("E8_QUANT_MODE", quant_mode), ("E8_PAIR_DOWN", down),
            ]);
        }
    }
}

#[cfg(test)]
#[test]
fn q8_tile_shader_specializations_compile_without_a_gpu() {
    let compile = shader_compiler(include_str!("shaders/gpu_q8.wgsl"));
    for entry in ["q8_matvec_tiled", "q8_matvec_packed"] {
        for batch in 1..=MAX_BATCH {
            for merged in [0.0, 1.0] {
                compile(entry, &[
                    ("Q8_DIRECT_SLAB", 1.0), ("Q8_BATCH", batch as f64), ("Q8_MERGED", merged),
                ]);
            }
        }
    }
}
