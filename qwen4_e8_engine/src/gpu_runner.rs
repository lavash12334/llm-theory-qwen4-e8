mod csr_index;
mod dn_ssm;
mod e8_med;
mod mtp_probe;
mod paged_kv;
mod qsa;
mod qsa_index;
mod routing;
mod serve_prefix;
mod timing;

pub(crate) use routing::RoutingStats;
pub(crate) use mtp_probe::{MtpAlignedReport, MtpChainReport};
pub(crate) use paged_kv::{PagedKvReport, MAX_DENSE_SEQ};
pub(crate) use qsa::{QsaReport, DEFAULT_QSA_RAM_MB, DEFAULT_QSA_SEQ, EXPERIMENTAL_QSA_SEQ, MAX_QSA_SEQ};
pub(crate) use serve_prefix::PrefixCache;
pub(crate) use timing::decode::DecodeProfile;
use routing::{RoutingProbe, ROUTE_WORDS, TARGET_LAYERS};

use crate::loader::q8_pack::{self, ATTN_INPUTS, DN_INPUTS, SHARED_INPUTS};
use crate::loader::{create_buffer, create_upload_target, initialized_buffer, log_current_vram, ExpertMeta, GpuAllocError,
    LoadedModel, ModelIndex, StartupUpload};
use bytemuck::{Pod, Zeroable};
use half::f16;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::num::NonZeroU64;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use timing::decode::{DecodeTiming, Stage};
use timing::{ForwardMarkers, ForwardStats, ForwardTiming};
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
const OFF_LOGITS: u32 = 512000;
const LOGITS_STRIDE: u32 = 262144;
const ARGMAX_TILE_ROWS: u32 = 4096; // Matches gpu_q8.wgsl.
const OFF_BATCH_SIZE: u32 = BATCH_STRIDE - 2; // Batch and snapshot counts in lane 0's padding.
const STATE_TOTAL_F32: u64 = OFF_LOGITS as u64 + MAX_BATCH as u64 * LOGITS_STRIDE as u64;

const OPS_STRIDE: u64 = 256;
pub const MAX_BATCH: usize = 4; // Logits, verifier, and rollback width.
const QSA_PREFILL_BATCH: usize = 16; // Only used without logits or snapshots.
pub const DEFAULT_MAX_SEQ: usize = 512;
pub const STOP_TOKENS: [usize; 2] = [248044, 248046];
pub(crate) const MTP_SHORTLIST_ROWS: usize = 32768;
const DEFAULT_HEAD_RANGES: [(usize, usize); 1] = [(0, MTP_SHORTLIST_ROWS)];
// First 16k IDs, then the 16 1024-row bands with the most Cyrillic
// tokens in the local tokenizer, coalesced and ordered by token ID.
// bench_decode_tuning.py reproduces these ranges without using frozen outputs.
const CYRILLIC_HEAD_RANGES: [(usize, usize); 5] = [
    (0, 16384), (145 * 1024, 7 * 1024), (154 * 1024, 2 * 1024),
    (166 * 1024, 6 * 1024), (178 * 1024, 1024),
];
const MAX_SLABS: usize = 12;
const KV_LAYER_FLOATS: u32 = 2 * DEFAULT_MAX_SEQ as u32 * 512;
const E8_TILE_ROWS: u32 = 4;

#[derive(Clone, Copy)]
struct MoeDirect {
    slab: usize,
    is_high: bool,
    tile_rows: bool,
}

struct MoePipelines {
    gate_up: wgpu::ComputePipeline,
    gate_up_tiled: Option<wgpu::ComputePipeline>,
    down: wgpu::ComputePipeline,
    down_tiled: Option<wgpu::ComputePipeline>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Q8Layout {
    RowMajor,
    Tiled,
    Packed,
}

#[derive(Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum VerifierKernel {
    Legacy,
    SsmRetain,
}

#[derive(Clone, Copy)]
pub(crate) struct VerifierKernels {
    retain_ssm: bool,
}

impl VerifierKernels {
    const LEGACY: Self = Self { retain_ssm: false };
    pub(crate) const OPT_IN: Self = Self { retain_ssm: true };
}

impl VerifierKernel {
    pub(crate) fn kernels(self) -> VerifierKernels {
        if self == Self::SsmRetain { VerifierKernels::OPT_IN } else { VerifierKernels::LEGACY }
    }
}

#[derive(Clone, Copy)]
enum OpCmd {
    Q8Matvec { slot: u32, m: u32, slab: u32, layout: Q8Layout },
    Q8Multi { slot: u32, total_rows: u32, slab_group: usize, layout: Q8Layout },
    FpMatvec { slot: u32, m: u32 },
    Argmax { slot: u32, m: u32 },
    Fwht { slot: u32, count: u32 },
    SwigluFwhtDown { slot: u32 },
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
    cyrillic_head: Option<Vec<OpCmd>>,
    kv_commands: Vec<OpCmd>,
    pre_fc_slot: (u32, LayerOp),
    fa_qk_slot: (u32, LayerOp),
    kv_slot: (u32, LayerOp),
    fa_gqa_slot: (u32, LayerOp),
    next_pos: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum RecursiveHead {
    #[default]
    Shortlist,
    Full,
    Cyrillic,
}

impl RecursiveHead {
    /// Select the alternate shortlist only when the verified output recently
    /// used IDs in its extra bands; never use tentative drafts as evidence.
    pub(crate) fn for_verified_suffix(self, verified: &[usize]) -> Self {
        if self != Self::Cyrillic { return self; }
        let hits = verified.iter().rev().take(16).filter(|&&id| {
            CYRILLIC_HEAD_RANGES[1..].iter().any(|&(start, len)| (start..start + len).contains(&id))
        }).take(2).count();
        if hits == 2 { Self::Cyrillic } else { Self::Shortlist }
    }

    fn token(self, raw: usize) -> usize {
        if self == Self::Full { return raw; }
        if raw >= MTP_SHORTLIST_ROWS { return STOP_TOKENS[raw - MTP_SHORTLIST_ROWS]; }
        if self == Self::Shortlist { return raw; }
        let mut row = raw;
        for (start, len) in CYRILLIC_HEAD_RANGES {
            if row < len { return start + row; }
            row -= len;
        }
        unreachable!("invalid Cyrillic shortlist row {raw}")
    }
}

impl MtpData {
    fn draft_parts(&self, head: RecursiveHead) -> (&[OpCmd], &[OpCmd]) {
        let (block, full_head) = self.commands.split_at(self.head_start);
        (block, match head {
            RecursiveHead::Shortlist => &self.shortlist_head,
            RecursiveHead::Full => full_head,
            RecursiveHead::Cyrillic => self.cyrillic_head.as_deref().expect("Cyrillic head is diagnostic-only"),
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MtpPass {
    Cache,
    Draft(RecursiveHead),
}

pub struct GpuRunner {
    pub model: Arc<LoadedModel>,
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
    p_argmax_tiled: Option<[wgpu::ComputePipeline; 2]>,
    p_fwht: wgpu::ComputePipeline,
    swiglu_fwht: Option<(wgpu::ComputePipeline, wgpu::BindGroup)>,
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
    p_dn_ssm_retain: Option<wgpu::ComputePipeline>,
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
    max_seq: usize,
    paged_kv: Option<paged_kv::PagedKv>,
    qsa: Option<qsa::Qsa>,
    linear_state_buf: wgpu::Buffer,
    linear_state_snap_buf: wgpu::Buffer,
    pending_linear_snap: Option<usize>,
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
    mtp_vram_fallback: bool,
    decode_timing: Option<DecodeTiming>,
}

enum InitError {
    Allocation(GpuAllocError),
    Other(String),
}

impl From<GpuAllocError> for InitError {
    fn from(error: GpuAllocError) -> Self { Self::Allocation(error) }
}

impl From<String> for InitError {
    fn from(error: String) -> Self { Self::Other(error) }
}

impl From<&str> for InitError {
    fn from(error: &str) -> Self { Self::Other(error.into()) }
}

impl std::fmt::Display for InitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Allocation(error) => std::fmt::Display::fmt(error, f),
            Self::Other(error) => f.write_str(error),
        }
    }
}

impl GpuRunner {
    pub fn new(
        model: LoadedModel,
        device: wgpu::Device,
        queue: wgpu::Queue,
        bin_path: PathBuf,
        upload: StartupUpload,
        enable_mtp: bool,
        trace_routing: bool,
        max_seq: usize,
        kv_host: bool,
        qsa_ram_budget: Option<usize>,
        bench_mtp: bool,
    ) -> Result<Self, String> {
        // A target-only retry reuses the target slabs; the failed attempt has
        // dropped all MTP references before the second allocation pass.
        let model = Arc::new(model);
        let can_retry = qsa_ram_budget.is_some() && enable_mtp
            && bin_path.with_file_name("mtp_e8.index.json").is_file()
            && bin_path.with_file_name("mtp_e8.bin").is_file();
        let attempt = Self::try_new(Arc::clone(&model), device.clone(), queue.clone(), &bin_path, upload,
            enable_mtp, trace_routing, max_seq, kv_host, qsa_ram_budget, bench_mtp);
        if let Err(InitError::Allocation(ref error)) = attempt {
            if can_retry && error.is_oom() {
                eprintln!("[QSA] {error}; retrying the same window without resident MTP (automatic speculation uses n-gram)");
                device.poll(wgpu::Maintain::Wait);
                let upload = StartupUpload::new(&device).map_err(|e| e.to_string())?;
                let mut rt = Self::try_new(model, device, queue, &bin_path, upload, false, trace_routing,
                    max_seq, kv_host, qsa_ram_budget, bench_mtp)
                    .map_err(|e| format!("Target-only retry failed: {e}"))?;
                rt.mtp_vram_fallback = true;
                return Ok(rt);
            }
        }
        attempt.map_err(|e| e.to_string())
    }

    fn try_new(
        model: Arc<LoadedModel>,
        device: wgpu::Device,
        queue: wgpu::Queue,
        bin_path: &std::path::Path,
        mut upload: StartupUpload,
        enable_mtp: bool,
        trace_routing: bool,
        max_seq: usize,
        kv_host: bool,
        qsa_ram_budget: Option<usize>,
        bench_mtp: bool,
    ) -> Result<Self, InitError> {
        if model.slabs.is_empty() || model.slabs.len() > MAX_SLABS {
            return Err(format!("GpuRunner needs 1..={MAX_SLABS} VRAM slabs, got {}", model.slabs.len()).into());
        }
        let bin_file = File::open(bin_path).map_err(|e| e.to_string())?;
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
        let mut mtp_packed_q8 = Default::default();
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
                return Err(format!("MTP weights do not fit in an aligned storage buffer ({size} bytes)").into());
            }
            upload.log_vram(&device, "before MTP weights");
            let slab = create_upload_target(&device, "mtp_weights", size)?;
            mtp_packed_q8 = model.upload_mtp_weights(&mtp_index, &mtp_mmap, &slab, &device, &queue, &mut upload)?;
            device.poll(wgpu::Maintain::Wait);
            upload.log_vram(&device, "after MTP weights");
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
        let fp_weights_buf = create_upload_target(&device, "fp_weights", fp_bytes)?;
        upload.upload(&device, &queue, &fp_weights_buf, 0, bytemuck::cast_slice(&fp_data))?;
        drop(fp_data);
        device.poll(wgpu::Maintain::Wait);

        // 2) Pack expert metadata, Hadamard signs and packed CSR row offsets.
        let mut expert_metas: Vec<ExpertGpuMeta> = Vec::with_capacity(40 * 2 * 256);
        let mut expert_aux: Vec<u32> = Vec::new();
        let e8_fast = std::env::var("QWEN4_E8_FAST").unwrap_or_else(|_| "all".into());
        let e8_direct = matches!(e8_fast.as_str(), "direct" | "all");
        let e8_med_lut = matches!(e8_fast.as_str(), "med" | "all");
        let fast_default = |name| std::env::var(name).map_or(true, |v| v == "1");
        let e8_down_tile = fast_default("QWEN4_E8_DOWN_TILE");
        let e8_gate_up_tile = fast_default("QWEN4_E8_GATE_UP_TILE");
        let fuse_down_fwht = fast_default("QWEN4_E8_FUSE_DOWN_FWHT");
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
                    return Err(format!("Expected 256 experts in {name}").into());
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
                    return Err(format!("Expected 256 experts in {name}").into());
                }
                for exp in &meta.experts {
                    if exp.offset + exp.nbytes > slab.size() {
                        return Err(format!("Expert in {name} is outside MTP weights").into());
                    }
                    let prefix = if exp.csr.packed24 {
                        csr_index::append(&mut expert_aux, mtp_mmap, exp, meta.shape[1])?
                    } else { 0 };
                    expert_metas.push(ExpertGpuMeta::from_index(exp, mtp_slab_idx, exp.offset as u32, prefix));
                }
            }
        }

        let em_bytes = ((expert_metas.len() * std::mem::size_of::<ExpertGpuMeta>()) as u64 + 3) & !3;
        let expert_metas_buf = create_upload_target(&device, "expert_metas", em_bytes)?;
        // Reuse staging rather than asking the driver for a temporary buffer
        // after the resident weights have consumed nearly all the budget.
        upload.upload(&device, &queue, &expert_metas_buf, 0, bytemuck::cast_slice(&expert_metas))
            .map_err(|e| format!("Cannot upload expert metadata: {e}"))?;
        let csr_bytes = (expert_aux.len() * 4) as u64;
        upload.log_vram(&device, &format!("before CSR allocation ({:.1} MiB)", csr_bytes as f64 / 1048576.0));
        let expert_aux_buf = create_upload_target(&device, "expert signs and CSR row index", csr_bytes);
        upload.log_vram(&device, if expert_aux_buf.is_ok() { "after CSR allocation" } else { "CSR allocation failed" });
        let expert_aux_buf = expert_aux_buf?;
        upload.upload(&device, &queue, &expert_aux_buf, 0, bytemuck::cast_slice(&expert_aux))?;
        drop(expert_aux);
        device.poll(wgpu::Maintain::Wait);
        upload.log_vram(&device, "after CSR upload");
        drop(upload);

        // 3) Allocate working state, attention KV and packed DeltaNet state.
        use wgpu::BufferUsages as Usage;
        let rw = Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC;
        let state_lanes = if qsa_ram_budget.is_some() { QSA_PREFILL_BATCH } else { MAX_BATCH };
        // Wide prefill reuses the head's scratch space; only narrow batches run the head.
        let state_words = STATE_TOTAL_F32.max(state_lanes as u64 * u64::from(BATCH_STRIDE));
        let state_buf = create_buffer(&device, "state_buf", state_words * 4, rw)?;
        let paged_layout = (qsa_ram_budget.is_none() && max_seq > DEFAULT_MAX_SEQ)
            .then(|| paged_kv::Layout::new(max_seq, mtp_loaded.is_some()));
        let paged_kv = paged_layout.map(|layout| paged_kv::PagedKv::new(&device, layout)).transpose()?;
        let kv_cache_buf = if qsa_ram_budget.is_some() {
            qsa::Qsa::new_rows(&device)?
        } else if let Some(kv) = &paged_kv {
            kv.gpu.clone()
        } else {
            let kv_layers = if mtp_loaded.is_some() { 11 } else { 10 };
            let mut usage = Usage::STORAGE | Usage::COPY_DST;
            if kv_host {
                // Vulkan prefers a non-device-local heap for a mappable buffer.
                // Never map the legacy KV: the shaders access it in place.
                usage |= Usage::MAP_READ;
                eprintln!("[GPU] Host-visible KV: {} MiB (DeltaNet stays device-local)", kv_layers * 2);
            }
            create_buffer(&device, "kv_cache", kv_layers * u64::from(KV_LAYER_FLOATS) * 4, usage)?
        };
        // linear_state: conv [30*3*8192] + ple_conv [9*8192] + ssm [30*32*128*128]
        let linear_total_f32: u64 = (30 * 3 * 8192) + (9 * 8192) + (30 * 32 * 128 * 128);
        let linear_state_buf = create_buffer(&device, "linear_state", linear_total_f32 * 2, rw)?;
        let linear_state_snap_buf = create_buffer(&device, "linear_state_snap", linear_state_buf.size() * (MAX_BATCH - 1) as u64, rw)?;
        let route_words = if trace_routing { ROUTE_WORDS * TARGET_LAYERS } else { routing::TOP_K * state_lanes };
        let top8_idx_buf = create_buffer(&device, "top8_idx", (route_words * 4) as u64,
            Usage::STORAGE | if trace_routing { Usage::COPY_SRC } else { Usage::empty() })?;
        let argmax_tiled = match std::env::var("QWEN4_ARGMAX_TILED").as_deref() {
            Ok("0") => false,
            Ok("1") => true,
            _ => qsa_ram_budget.is_some(),
        };
        let argmax_words = MAX_BATCH + if argmax_tiled { 2 * MAX_BATCH * (LOGITS_STRIDE / ARGMAX_TILE_ROWS) as usize } else { 0 };
        let argmax_buf = create_buffer(&device, "argmax_out", (argmax_words * 4) as u64, Usage::STORAGE | Usage::COPY_SRC
            | if bench_mtp { Usage::COPY_DST } else { Usage::empty() })?;
        let readback_buf = create_buffer(&device, "readback_u32", 16, Usage::MAP_READ | Usage::COPY_DST)?;

        // 4) Build static command list + ops_data
        let mut ops_data: Vec<u8> = Vec::new();
        let mut commands: Vec<OpCmd> = Vec::new();
        let mut fa_qk_slots = Vec::new();
        let mut fa_gqa_slots = Vec::new();
        let kv_layer_base = |layer| match paged_layout {
            _ if qsa_ram_budget.is_some() => 0,
            Some(_) => paged_kv::Layout::layer_words(layer as usize),
            None => layer * KV_LAYER_FLOATS,
        };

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
            let tile_k = if down { is_high && op.k_cols == 512 } else { op.k_cols == 2048 };
            let direct = (e8_direct && experts.iter().all(|em| em.slab_idx == slab)).then_some(MoeDirect {
                slab: slab as usize,
                is_high,
                tile_rows: tile_k && op.m_rows != 0 && op.m_rows % E8_TILE_ROWS == 0,
            });
            let fused = down && fuse_down_fwht && op.k_cols == 512;
            if fused {
                let args = [OFF_MOE_GU, op.x_off, op.x_rot_off, op.signs_off, op.k_cols];
                let slot = push_op(ops_data, bytemuck::cast_slice(&args));
                commands.push(OpCmd::SwigluFwhtDown { slot });
            } else if down {
                let slot = push_op(ops_data, bytemuck::bytes_of(&LayerOp {
                    p0: OFF_MOE_GU, p1: op.x_off, p2: op.k_cols, p3: 2 * op.k_cols,
                    p4: 0, p5: 0, p6: 0, p7: 0,
                }));
                commands.push(OpCmd::Swiglu8 { slot });
            }
            let slot = push_op(ops_data, bytemuck::bytes_of(&op));
            let m = op.m_rows;
            if !fused {
                commands.push(OpCmd::Fwht { slot, count: if down { 8 } else { 1 } });
            }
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

        let is_packed_q8 = |slab_idx, offset| {
            if slab_idx == mtp_slab_idx { mtp_packed_q8.contains(&offset) }
            else { model.packed_q8.contains(&offset) }
        };
        let aligned_q8 = |offset: u32| offset % q8_pack::TILE_ROWS as u32 == 0;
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
                let tiled = !do_silu && q8_pack::standalone_compatible(meta.shape[0], meta.shape[1]) && aligned_q8(x_off | y_off);
                let layout = if is_packed_q8(slab_idx, meta.offset) {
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
        let mut qsa_norms = Vec::new();
        let mut emit_index = |prefix: &str, ops: &mut Vec<u8>, cmds: &mut Vec<OpCmd>| -> Result<(), String> {
            let proj = format!("{prefix}.indexer.index_qk_proj.weight");
            let (meta, _) = resolve_meta(&proj)?;
            if meta.quant != "Q8_0" || meta.shape != [640, 2048] {
                return Err(format!("Expected Q8_0 [640,2048] at {proj}"));
            }
            emit_matvec(&proj, OFF_MIXED_X, qsa::PROJECTION, ops, cmds)?;
            if let Some(OpCmd::Q8Matvec { layout, .. }) = cmds.last_mut() {
                // The 640-row projection satisfies the tiled layout. No repack
                // of the resident blob; existing flags still control the dispatch.
                *layout = Q8Layout::Tiled;
            }
            let norm = |kind| {
                let name = format!("{prefix}.indexer.{kind}_layernorm.weight");
                let (meta, _) = resolve_meta(&name)?;
                if meta.quant != "FP16" || meta.shape != [128] { return Err(format!("Expected FP16 [128] at {name}")); }
                fp_map.get(&name).copied().ok_or_else(|| format!("Missing FP16 norm {name}"))
            };
            qsa_norms.push([norm("q")?, norm("k")?]);
            Ok(())
        };

        // Single-slab groups always occupy slots 0..MAX_SLABS. A merged
        // projection that crosses slabs gets a group of just its own weights.
        let mut q8_slab_groups: Vec<[u32; 4]> = (0..MAX_SLABS as u32).map(|slab| [slab; 4]).collect();
        let mut emit_multi = |prefix: &str, projs: &[&str], outputs: &[u32], x_off: u32,
            ops_data: &mut Vec<u8>, commands: &mut Vec<OpCmd>| -> Result<(), String> {
            assert_eq!(projs.len(), outputs.len());
            let mut mop = MultiMatvecOp {
                x_off,
                k_cols: 0,
                n_targets: projs.len() as u32,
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
            for (idx, (&proj, &y_off)) in projs.iter().zip(outputs).enumerate() {
                let name = format!("{prefix}.{proj}.weight");
                let (meta, q8_loc) = resolve_meta(&name)?;
                let m = meta.shape[0] as u32;
                let k = meta.shape[1] as u32;
                let (slab_idx, loff) = q8_loc.ok_or_else(|| format!("{name} not in VRAM"))?;
                packed += usize::from(is_packed_q8(slab_idx, meta.offset));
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
            let tiled = slab_group < MAX_SLABS && mop.k_cols == q8_pack::MERGED_COLS
                && aligned_q8(x_off) && mop.m_rows.iter().chain(&mop.y_offs).all(|&x| aligned_q8(x));
            let layout = if packed > 0 {
                if !tiled || packed != projs.len() {
                    return Err(format!("Incompatible packed Q8 projection at {prefix}.{}", projs[0]));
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
                    &p, &DN_INPUTS, &[OFF_QKV_RAW, OFF_Z, OFF_B, OFF_A],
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
                    &p, &ATTN_INPUTS, &[OFF_QKV_ACT, OFF_K_RAW, OFF_V_RAW],
                    OFF_MIXED_X,
                    &mut ops_data,
                    &mut commands,
                )?;
                if qsa_ram_budget.is_some() { emit_index(&p, &mut ops_data, &mut commands)?; }

                let kv_base = kv_layer_base(full_idx);
                let qk_op = LayerOp {
                    p0: OFF_QKV_ACT,
                    p1: OFF_K_RAW,
                    p2: OFF_V_RAW,
                    p3: fp_map[&format!("{p}.q_norm.weight")],
                    p4: fp_map[&format!("{p}.k_norm.weight")],
                    p5: kv_base,
                    p6: 0, // pos (updated per token)
                    p7: OFF_Q_ROT,
                };
                let s_qk = push_op(&mut ops_data, bytemuck::bytes_of(&qk_op));
                fa_qk_slots.push((s_qk, qk_op));
                commands.push(OpCmd::FullAttnQkRope { slot: s_qk, kv_only: false });

                let gqa_op = LayerOp {
                    p0: OFF_Q_ROT,
                    p1: OFF_QKV_ACT,
                    p2: kv_base,
                    p3: 1, // seq_len (updated per token)
                    p4: OFF_ATTN_CORE,
                    p5: 0, p6: 0, p7: 0,
                };
                let s_gqa = push_op(&mut ops_data, bytemuck::bytes_of(&gqa_op));
                if qsa_ram_budget.is_none() { fa_gqa_slots.push((s_gqa, gqa_op)); }
                commands.push(OpCmd::FullAttnGqa { slot: s_gqa });

                emit_matvec(&format!("{p}.o_proj.weight"), OFF_ATTN_CORE, OFF_ATTN_OUT, &mut ops_data, &mut commands)?;
                full_idx += 1;
            }

            // MLP block
            emit_hc(&format!("model.language_model.layers.{l}.mlp_hyper_connection"), true, Some((OFF_ATTN_OUT, OFF_INJ)), &mut ops_data, &mut commands)?;
            let pm = format!("model.language_model.layers.{l}.mlp");
            emit_multi(
                &format!("{pm}.shared_expert"), &SHARED_INPUTS, &[OFF_SH_GATE, OFF_SH_UP],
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
        commands.push(OpCmd::Argmax { slot: s_am, m: lm_m });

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
            if is_packed_q8(slab_idx, fh_meta.offset) {
                return Err("MTP fc_hidden requires row-major Q8".into());
            }
            let s_hidden = push_op(&mut ops_data, bytemuck::bytes_of(&MatvecOp {
                slab_idx, scales_off: fh_off, quants_off: fh_off + fh_meta.scales_nbytes as u32,
                m_rows: 2048, k_cols: 2048, x_off: OFF_HC_NORMED, y_off: OFF_HYPER,
                aux_off: OFF_ATTN_OUT,
            }));
            mtp_cmds.push(OpCmd::MtpHidden { slot: s_hidden, m: 2048, slab: slab_idx });

            emit_hc("mtp.layers.0.attn_hyper_connection", true, None, &mut ops_data, &mut mtp_cmds)?;
            let p = "mtp.layers.0.self_attn";
            if qsa_ram_budget.is_some() { emit_index(p, &mut ops_data, &mut mtp_cmds)?; }
            let mut kv_cmds = mtp_cmds.clone();
            let mtp_kv_base = kv_layer_base(paged_kv::TARGET_LAYERS as u32);
            let mqk_op = LayerOp {
                p0: OFF_QKV_ACT, p1: OFF_K_RAW, p2: OFF_V_RAW,
                p3: fp_map[&format!("{p}.q_norm.weight")],
                p4: fp_map[&format!("{p}.k_norm.weight")],
                p5: mtp_kv_base, p6: 0, p7: OFF_Q_ROT,
            };
            let kv_op = LayerOp { p0: u32::MAX, ..mqk_op };
            let s_kv = push_op(&mut ops_data, bytemuck::bytes_of(&kv_op));
            emit_multi(
                p, &ATTN_INPUTS[1..], &[OFF_K_RAW, OFF_V_RAW],
                OFF_MIXED_X,
                &mut ops_data,
                &mut kv_cmds,
            )?;
            kv_cmds.push(OpCmd::FullAttnQkRope { slot: s_kv, kv_only: true });

            emit_multi(
                p, &ATTN_INPUTS, &[OFF_QKV_ACT, OFF_K_RAW, OFF_V_RAW],
                OFF_MIXED_X,
                &mut ops_data,
                &mut mtp_cmds,
            )?;
            let s_mqk = push_op(&mut ops_data, bytemuck::bytes_of(&mqk_op));
            mtp_cmds.push(OpCmd::FullAttnQkRope { slot: s_mqk, kv_only: false });
            // QSA uses this marker to insert sparse GQA instead of dense attention.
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
                &format!("{pm}.shared_expert"), &SHARED_INPUTS, &[OFF_SH_GATE, OFF_SH_UP],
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
            mtp_cmds.push(OpCmd::Argmax { slot: s_am, m: lm_m });

            // Only recursive draft steps use the small vocabulary. Keep the
            // full head on the first draft and all target verification lanes.
            let (head_meta, head_loc) = resolve_meta("lm_head.weight")?;
            let (slab, head_off) = head_loc.ok_or("MTP shortlist requires Q8_0 lm_head")?;
            if is_packed_q8(slab, head_meta.offset) {
                return Err("MTP shortlist requires row-major Q8 lm_head".into());
            }
            let k = head_meta.shape[1] as u32;
            let mut build_shortlist = |ranges: &[(usize, usize)]| -> Result<Vec<OpCmd>, String> {
                let mut head = Vec::with_capacity(ranges.len() + STOP_TOKENS.len() + 1);
                let mut row = 0u32;
                for (start, rows) in ranges.iter().copied().chain(STOP_TOKENS.map(|id| (id, 1))) {
                    if start + rows > lm_m as usize { return Err("MTP shortlist exceeds vocabulary".into()); }
                    let (start, m) = (start as u32, rows as u32);
                    let slot = push_op(&mut ops_data, bytemuck::bytes_of(&MatvecOp {
                        slab_idx: slab,
                        scales_off: head_off + start * (k / 32) * 2,
                        quants_off: head_off + head_meta.scales_nbytes as u32 + start * k,
                        m_rows: m, k_cols: k, x_off: OFF_MIXED_X, y_off: OFF_LOGITS + row, aux_off: 0,
                    }));
                    let layout = if m % 4 == 0 && row % 4 == 0 && k % 256 == 0 { Q8Layout::Tiled } else { Q8Layout::RowMajor };
                    head.push(OpCmd::Q8Matvec { slot, m, slab, layout });
                    row += m;
                }
                let slot = push_op(&mut ops_data, bytemuck::bytes_of(&MatvecOp {
                    slab_idx: 0, scales_off: 0, quants_off: 0, m_rows: row,
                    k_cols: 0, x_off: OFF_LOGITS, y_off: 0, aux_off: 0,
                }));
                head.push(OpCmd::Argmax { slot, m: row });
                Ok(head)
            };
            let shortlist_head = build_shortlist(&DEFAULT_HEAD_RANGES)?;
            let cyrillic_head = bench_mtp.then(|| build_shortlist(&CYRILLIC_HEAD_RANGES)).transpose()?;
            Some(MtpData {
                commands: mtp_cmds, head_start: mtp_head_start, shortlist_head, cyrillic_head, kv_commands: kv_cmds,
                pre_fc_slot: (s_pre, pre_fc), fa_qk_slot: (s_mqk, mqk_op),
                kv_slot: (s_kv, kv_op), fa_gqa_slot: (s_mgqa, mgqa_op), next_pos: 0,
            })
        } else {
            None
        };

        let ops_buf = initialized_buffer(&device, "ops_buf", &ops_data, Usage::UNIFORM | Usage::COPY_DST)?;
        let qsa = qsa_ram_budget.map(|budget| {
            log_current_vram(&device, "before QSA buffers");
            let result = qsa::Qsa::new(&device, &state_buf, &fp_weights_buf, &ops_buf,
                kv_cache_buf.clone(), max_seq, budget, qsa_norms);
            log_current_vram(&device, if result.is_ok() { "after QSA buffers" } else { "QSA buffers failed" });
            result
        }).transpose()?;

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
        let swiglu_fwht = fuse_down_fwht.then(|| {
            let entry = |binding, ty, dynamic| wgpu::BindGroupLayoutEntry {
                binding, visibility: wgpu::ShaderStages::COMPUTE, count: None,
                ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: dynamic,
                    min_binding_size: if dynamic { NonZeroU64::new(OPS_STRIDE) } else { None } },
            };
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("SwiGLU + down FWHT"),
                entries: &[
                    entry(0, wgpu::BufferBindingType::Storage { read_only: false }, false),
                    entry(1, wgpu::BufferBindingType::Storage { read_only: true }, false),
                    entry(2, wgpu::BufferBindingType::Uniform, true),
                ],
            });
            let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("SwiGLU + down FWHT"), layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: state_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: expert_aux_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &ops_buf, offset: 0, size: NonZeroU64::new(OPS_STRIDE) }) },
                ],
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("SwiGLU + down FWHT"), bind_group_layouts: &[&bgl], push_constant_ranges: &[],
            });
            let module = device.create_shader_module(wgpu::include_wgsl!("shaders/gpu_swiglu_fwht.wgsl"));
            let pipeline = mk(&layout, &module, "swiglu_fwht_down");
            eprintln!("[GpuRunner] Fused SwiGLU + down FWHT enabled");
            (pipeline, bindings)
        });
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
        if e8_gate_up_tile {
            let counts = |cmds: &[OpCmd]| {
                let mut counts = [0; 3]; // tile4 HIGH, tile4 MED, scalar fallback
                for cmd in cmds {
                    if let OpCmd::MoeGateUp8 { direct, .. } = cmd {
                        let idx = match direct {
                            Some(d) if d.tile_rows => usize::from(!d.is_high),
                            _ => 2,
                        };
                        counts[idx] += 1;
                    }
                }
                counts
            };
            let [high, med, fallback] = counts(&commands);
            let mtp_counts = mtp.as_ref().map(|m| counts(&m.commands)).unwrap_or_default();
            eprintln!("[GpuRunner] E8 gate/up tile4 HIGH/MED/fallback: target {high}/{med}/{fallback}, MTP {}/{}/{}",
                mtp_counts[0], mtp_counts[1], mtp_counts[2]);
        }

        let p_q8 = mk_direct("q8_matvec_state");
        let p_q8_1row = mk_direct("q8_matvec_1row");
        let p_q8_multi = mk(&pl_q8, &m_q8, "q8_matvec_multi");
        let p_q8_multi_direct = mk_direct("q8_matvec_multi");
        let q8_tiled = std::env::var("QWEN4_Q8_TILED").unwrap_or_else(|_| "all".into());
        let pack_prefetch = std::env::var("QWEN4_Q8_PACK_PREFETCH").as_deref() == Ok("1");
        let mk_q8_tile = |entry, merged: bool, batch: usize| {
            mk_with(&pl_q8, &m_q8, entry, wgpu::PipelineCompilationOptions {
                constants: &HashMap::from([
                    ("Q8_DIRECT_SLAB".to_owned(), 1.0),
                    ("Q8_BATCH".to_owned(), batch as f64),
                    ("Q8_MERGED".to_owned(), f64::from(u8::from(merged))),
                    ("Q8_PACK_PREFETCH".to_owned(), f64::from(u8::from(entry == "q8_matvec_packed" && pack_prefetch))),
                ]),
                ..Default::default()
            })
        };
        let mk_tiled = |entry, merged| std::array::from_fn(|i| mk_q8_tile(entry, merged, i + 1));
        let p_q8_multi_tiled = matches!(q8_tiled.as_str(), "1" | "all").then(|| mk_tiled("q8_matvec_tiled", true));
        let p_q8_matvec_tiled = (q8_tiled == "all").then(|| mk_tiled("q8_matvec_tiled", false));
        let p_q8_packed = (!model.packed_q8.is_empty() || !mtp_packed_q8.is_empty()).then(|| {
            if pack_prefetch { eprintln!("[GpuRunner] Q8 packed weights: paired-load prefetch enabled"); }
            [mk_tiled("q8_matvec_packed", false), mk_tiled("q8_matvec_packed", true)]
        });
        let p_fp = mk(&pl_q8_aux, &m_q8, "fp_matvec_state");
        let p_argmax = mk(&pl_q8_aux, &m_q8, "argmax_state");
        let p_argmax_tiled = argmax_tiled.then(|| {
            eprintln!("[GpuRunner] Tiled full-vocabulary argmax enabled");
            let partial = mk_with(&pl_q8_aux, &m_q8, "argmax_state", wgpu::PipelineCompilationOptions {
                constants: &HashMap::from([("ARGMAX_TILED".to_owned(), 1.0)]), ..Default::default()
            });
            [partial, mk(&pl_q8_aux, &m_q8, "argmax_finish_tiles")]
        });
        let p_fwht = mk(&pl_e8, &m_e8, "fwht_batch");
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
                gate_up_tiled: (e8_gate_up_tile && direct).then(|| mk_e8("e8_moe_gate_up_tile4")),
                down: mk_e8("e8_moe_down_8"),
                down_tiled: (e8_down_tile && direct && quant_mode == 1).then(|| mk_e8("e8_moe_down_high_tile4")),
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
        let p_dn_ssm_retain = dn_ssm::pipeline_if_enabled(&device, &pl_layers);
        let (p_fa_qk, p_fa_gqa) = if let Some(layout) = paged_layout {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Dense paged Q8 KV"), source: wgpu::ShaderSource::Wgsl(paged_kv::SHADER.into()),
            });
            let constants = HashMap::from([("PAGE_WORDS".to_owned(), f64::from(layout.page_words()))]);
            let make = |entry| mk_with(&pl_layers, &module, entry, wgpu::PipelineCompilationOptions {
                constants: &constants, ..Default::default()
            });
            (make(paged_kv::QK_ENTRY), make(paged_kv::GQA_ENTRY))
        } else {
            (mk(&pl_layers, &m_ly, "full_attn_qk_rope"), mk(&pl_layers, &m_ly, "full_attn_gqa"))
        };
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
            p_argmax_tiled,
            p_fwht,
            swiglu_fwht,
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
            p_dn_ssm_retain,
            p_fa_qk,
            p_fa_gqa,
            p_router,
            p_swiglu8,
            p_sh_swiglu,
            p_sh_scale,
            p_mtp_pre_fc,
            p_mtp_hidden,
            state_buf,
            max_seq,
            paged_kv,
            qsa,
            linear_state_buf,
            linear_state_snap_buf,
            pending_linear_snap: None,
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
            mtp_vram_fallback: false,
            decode_timing: None,
        })
    }

    pub fn reset_state(&mut self) {
        self.decode_timing = None;
        self.pending_linear_snap = None;
        if let Some(kv) = &mut self.paged_kv { kv.reset(); }
        if let Some(qsa) = &mut self.qsa { qsa.reset(); }
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.clear_buffer(&self.linear_state_buf, 0, None);
        self.queue.submit(Some(enc.finish()));
        self.ple_prev_tokens = [248044; 2];
        if let Some(mtp) = self.mtp.as_mut() {
            // KV caches only read the written prefix; stale entries are never visible.
            mtp.next_pos = 0;
        }
    }

    pub(crate) fn max_seq(&self) -> usize { self.max_seq }

    pub(crate) fn admit_qsa(&mut self, end: usize, mtp: bool, allow_no_mtp: bool) -> Result<bool, String> {
        self.qsa.as_mut().map_or(Ok(mtp), |qsa| qsa.admit(end, mtp, allow_no_mtp))
    }

    pub(crate) fn qsa_report(&self) -> Option<QsaReport> { self.qsa.as_ref().map(qsa::Qsa::report) }

    pub(crate) fn release_qsa_files(&mut self) {
        if let Some(qsa) = &mut self.qsa { qsa.release_files(); }
    }

    pub(crate) fn probe_qsa_window(&self) {
        self.qsa.as_ref().expect("requires --qsa").probe_window(self.has_mtp());
    }

    // The caller supplies the *committed* target prefix, not the verified
    // batch length. MTP's next_pos has already discarded speculative d2+.
    pub(crate) fn checkpoint_paged_kv(&mut self, target_end: usize) -> Result<(), String> {
        let mtp_end = self.mtp.as_ref().map_or(0, |mtp| mtp.next_pos);
        if let Some(kv) = &mut self.paged_kv {
            kv.checkpoint(&self.device, &self.queue, target_end, mtp_end)?;
        }
        if let Some(qsa) = &mut self.qsa { qsa.checkpoint(target_end, mtp_end)?; }
        Ok(())
    }

    pub(crate) fn finish_paged_kv(&mut self) -> Result<Option<PagedKvReport>, String> {
        self.paged_kv.as_mut().map(|kv| kv.finish(&self.device)).transpose()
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

    pub(crate) fn mtp_vram_fallback(&self) -> bool { self.mtp_vram_fallback }

    fn dispatch_experts(&self, cp: &mut wgpu::ComputePass, slot: u32, m: u32, bs: u32, direct: Option<MoeDirect>, down: bool) {
        let (pipes, slabs) = match (direct, &self.p_moe_direct) {
            (Some(d), Some(p)) => (&p[usize::from(d.is_high)], &self.bg_e8_direct_slabs[d.slab]),
            _ => (&self.p_moe, &self.bg_slabs_1),
        };
        let (scalar, tiled) = if down { (&pipes.down, &pipes.down_tiled) } else { (&pipes.gate_up, &pipes.gate_up_tiled) };
        let tiled = tiled.as_ref().filter(|_| direct.is_some_and(|d| d.tile_rows));
        let (pipeline, rows_per_group) = tiled.map_or((scalar, 1), |p| (p, E8_TILE_ROWS));
        cp.set_pipeline(pipeline);
        cp.set_bind_group(0, &self.bg_e8_0, &[slot * OPS_STRIDE as u32]);
        cp.set_bind_group(1, slabs, &[]);
        cp.dispatch_workgroups(m / rows_per_group, 8, bs);
    }

    fn tiled_q8(&self, layout: Q8Layout, bs: u32, merged: bool) -> Option<&wgpu::ComputePipeline> {
        let pipelines = match layout {
            Q8Layout::Packed => &self.p_q8_packed.as_ref().unwrap()[usize::from(merged)],
            Q8Layout::Tiled if merged => self.p_q8_multi_tiled.as_ref()?,
            Q8Layout::Tiled => self.p_q8_matvec_tiled.as_ref()?,
            Q8Layout::RowMajor => return None,
        };
        Some(&pipelines[(bs as usize).min(MAX_BATCH) - 1])
    }

    fn encode_cmds(&self, cp: &mut wgpu::ComputePass, cmds: &[OpCmd], bs: u32, dn_ssm: &wgpu::ComputePipeline) {
        // Workgroups reuse their weights across up to four lanes with the same dot/reduction as decode.
        let projection_tiles = bs.div_ceil(MAX_BATCH as u32);
        for &cmd in cmds {
            match cmd {
                OpCmd::Q8Matvec { slot, m, slab, layout } => {
                    cp.set_bind_group(0, &self.bg_q8_0, &[slot * OPS_STRIDE as u32, 0]);
                    cp.set_bind_group(1, &self.bg_q8_slabs[slab as usize], &[]);
                    if let Some(pipeline) = self.tiled_q8(layout, bs, false) {
                        cp.set_pipeline(pipeline);
                        let n_wg = m.div_ceil(8);
                        cp.dispatch_workgroups(n_wg.min(65535), n_wg.div_ceil(65535), projection_tiles);
                    } else if m <= 8192 {
                        cp.set_pipeline(&self.p_q8_1row);
                        cp.dispatch_workgroups(m, 1, projection_tiles);
                    } else {
                        cp.set_pipeline(&self.p_q8);
                        let n_wg = (m + 15) / 16;
                        cp.dispatch_workgroups(n_wg.min(65535), (n_wg + 65534) / 65535, projection_tiles);
                    }
                }
                OpCmd::Q8Multi { slot, total_rows, slab_group, layout } => {
                    let (pipeline, rows_per_group) = match self.tiled_q8(layout, bs, true) {
                        Some(tile) => (tile, 8),
                        _ if slab_group < MAX_SLABS => (&self.p_q8_multi_direct, 16),
                        _ => (&self.p_q8_multi, 16),
                    };
                    cp.set_pipeline(pipeline);
                    cp.set_bind_group(0, &self.bg_q8_0, &[0, slot * OPS_STRIDE as u32]);
                    cp.set_bind_group(1, &self.bg_q8_slabs[slab_group], &[]);
                    let n_wg = total_rows.div_ceil(rows_per_group);
                    let wx = n_wg.min(65535);
                    let wy = (n_wg + 65534) / 65535;
                    cp.dispatch_workgroups(wx, wy, projection_tiles);
                }
                OpCmd::FpMatvec { slot, m } => {
                    cp.set_pipeline(&self.p_fp);
                    cp.set_bind_group(0, &self.bg_q8_0, &[slot * OPS_STRIDE as u32, 0]);
                    cp.dispatch_workgroups(m, 1, projection_tiles);
                }
                OpCmd::Argmax { slot, m } => {
                    cp.set_bind_group(0, &self.bg_q8_0, &[slot * OPS_STRIDE as u32, 0]);
                    if let Some([partial, finish]) = &self.p_argmax_tiled {
                        if (65537..=LOGITS_STRIDE).contains(&m) {
                            cp.set_pipeline(partial);
                            cp.dispatch_workgroups(m.div_ceil(ARGMAX_TILE_ROWS), bs, 1);
                            cp.set_pipeline(finish);
                            cp.dispatch_workgroups(1, bs, 1);
                            continue;
                        }
                    }
                    cp.set_pipeline(&self.p_argmax);
                    cp.dispatch_workgroups(1, bs, 1);
                }
                OpCmd::Fwht { slot, count } => {
                    cp.set_pipeline(&self.p_fwht);
                    cp.set_bind_group(0, &self.bg_e8_0, &[slot * OPS_STRIDE as u32]);
                    cp.set_bind_group(1, &self.bg_slabs_1, &[]);
                    cp.dispatch_workgroups(count, bs, 1);
                }
                OpCmd::SwigluFwhtDown { slot } => {
                    let (pipeline, bindings) = self.swiglu_fwht.as_ref().unwrap();
                    cp.set_pipeline(pipeline);
                    cp.set_bind_group(0, bindings, &[slot * OPS_STRIDE as u32]);
                    cp.dispatch_workgroups(8, bs, 1);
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
                    cp.set_pipeline(dn_ssm);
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

    pub(crate) fn start_decode_profile(&mut self, max_cycles: usize) -> Result<(), String> {
        self.decode_timing = Some(DecodeTiming::new(&self.device, max_cycles)?);
        Ok(())
    }

    pub(crate) fn finish_decode_profile(&mut self, wall_ms: f64) -> Result<Option<DecodeProfile>, String> {
        self.decode_timing.take().map(|t| t.collect(&self.queue, wall_ms)).transpose()
    }

    pub(crate) fn wait_decode_tail(&mut self) {
        // A terminal token can bypass the next target forward. Preserve the
        // committed recurrent state even then, and include its copy in decode.
        if let Some(lane) = self.pending_linear_snap.take() { self.submit_linear_restore(lane); }
        self.device.poll(wgpu::Maintain::Wait);
        if let Some(timing) = &mut self.decode_timing { timing.fence(Instant::now(), None); }
    }

    fn read_argmax(&mut self, count: usize) -> Vec<usize> {
        let slice = self.readback_buf.slice(..(count * 4) as u64);
        let (tx, rx) = std::sync::mpsc::channel();
        let wait_start = self.decode_timing.as_ref().map(|_| Instant::now());
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        if let Some(timing) = &mut self.decode_timing { timing.fence(Instant::now(), wait_start); }
        let tokens = {
            let data = slice.get_mapped_range();
            bytemuck::cast_slice::<u8, u32>(&data).iter().map(|&x| x as usize).collect()
        };
        self.readback_buf.unmap();
        tokens
    }

    fn stage_mtp(&self, tokens: &[usize], pos: usize, src_lane: usize, pass: MtpPass) {
        let mtp = self.mtp.as_ref().expect("MTP weights are not loaded");
        let bs = tokens.len();
        assert!(bs != 0 && src_lane + bs <= self.prefill_batch_limit() && pos + bs <= self.max_seq);
        assert!(bs <= MAX_BATCH || (pass == MtpPass::Cache && bs % MAX_BATCH == 0));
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
        if draft && self.qsa.is_none() {
            let (slot, mut op) = mtp.fa_gqa_slot;
            op.p3 = (pos + 1) as u32;
            self.write_layer_op(slot, &op);
        }
    }

    fn encode_mtp(&self, cp: &mut wgpu::ComputePass, pass: MtpPass, bs: u32) {
        let mtp = self.mtp.as_ref().unwrap();
        let encode = |cp: &mut wgpu::ComputePass, cmds| self.encode_cmds(cp, cmds, bs, &self.p_dn_ssm);
        match pass {
            MtpPass::Cache => encode(cp, &mtp.kv_commands),
            MtpPass::Draft(RecursiveHead::Full) => encode(cp, &mtp.commands),
            MtpPass::Draft(head) => {
                let (block, head) = mtp.draft_parts(head);
                encode(cp, block);
                encode(cp, head);
            }
        }
    }

    /// MTP row t uses target hidden[t] and the embedding of token[t+1]. For
    /// cache-only steps the lower scratch lanes are overwritten, but any source
    /// lanes at or above tokens.len() remain available for the next draft.
    fn run_mtp(&mut self, tokens: &[usize], pos: usize, src_lane: usize, pass: MtpPass) -> Result<Vec<usize>, String> {
        self.stage_mtp(tokens, pos, src_lane, pass);
        let bs = tokens.len();
        if let Some(mut qsa) = self.qsa.take() {
            let result = self.run_qsa_mtp(&mut qsa, bs, pos, pass);
            self.qsa = Some(qsa);
            let ids = result?;
            self.mtp.as_mut().unwrap().next_pos = pos + bs;
            return Ok(ids);
        }
        let draft = pass != MtpPass::Cache;
        let markers = self.decode_timing.as_mut().map(|t| t.mark_pass(if draft { Stage::Draft } else { Stage::Cache }));
        let profile = markers.zip(self.decode_timing.as_ref());
        let mut enc = self.device.create_command_encoder(&Default::default());
        if let Some((p, t)) = profile { p.start_pass(t, &mut enc); }
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            self.encode_mtp(&mut cp, pass, bs as u32);
        }
        if let Some((p, t)) = profile { p.end_pass(t, &mut enc); }
        if draft {
            enc.copy_buffer_to_buffer(&self.argmax_buf, 0, &self.readback_buf, 0, (bs * 4) as u64);
            if let Some((p, t)) = profile { p.end_copy(t, &mut enc); }
        }
        self.queue.submit(Some(enc.finish()));
        self.mtp.as_mut().unwrap().next_pos = pos + bs;
        Ok(if draft { self.read_argmax(bs) } else { Vec::new() })
    }

    /// Populate the MTP attention prefix without computing Q, MoE or logits.
    pub fn mtp_cache_gpu(&mut self, tokens: &[usize], pos: usize, src_lane: usize) -> Result<(), String> {
        if !tokens.is_empty() {
            self.run_mtp(tokens, pos, src_lane, MtpPass::Cache)?;
        }
        Ok(())
    }

    /// The first row uses real target hidden; deeper rows use the draft block's
    /// own pre-mixer hidden in lane 0. Only the first KV row is authoritative.
    pub(crate) fn mtp_draft_gpu(&mut self, mut token: usize, pos: usize, src_lane: usize, out: &mut [usize], recursive_head: RecursiveHead) -> Result<usize, String> {
        assert!(!out.is_empty());
        let mut count = 0;
        for (i, proposal) in out.iter_mut().enumerate() {
            let (lane, head) = if i == 0 { (src_lane, RecursiveHead::Full) } else { (0, recursive_head) };
            let ids = self.run_mtp(&[token], pos + i, lane, MtpPass::Draft(head))?;
            token = head.token(ids[0]);
            *proposal = token;
            count += 1;
            if STOP_TOKENS.contains(&token) { break; }
        }
        // Teacher-forced cache writes after verification replace the tentative
        // suffix before it is visible again, even when a draft was accepted.
        self.mtp.as_mut().unwrap().next_pos = pos + 1;
        Ok(count)
    }

    /// Restore the packed recurrent state and CPU Engram history after the last
    /// accepted lane. Its target hidden and prefix KV already exist in place.
    pub(crate) fn restore_linear_snap(&mut self, lane: usize, defer: bool) {
        self.ple_prev_tokens = self.ple_snaps[lane];
        if defer {
            debug_assert!(self.qsa.is_none() && self.pending_linear_snap.is_none());
            // MTP reads target hidden/KV, not DeltaNet's packed recurrent
            // state. Restore just before the next target pass reads it.
            self.pending_linear_snap = Some(lane);
        } else {
            self.submit_linear_restore(lane);
        }
    }

    fn encode_linear_restore(&self, enc: &mut wgpu::CommandEncoder, lane: usize) {
        let sz = self.linear_state_buf.size();
        enc.copy_buffer_to_buffer(&self.linear_state_snap_buf, lane as u64 * sz, &self.linear_state_buf, 0, sz);
    }

    fn submit_linear_restore(&self, lane: usize) {
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.encode_linear_restore(&mut enc, lane);
        self.queue.submit(Some(enc.finish()));
    }

    fn forward_batch(&mut self, tokens: &[usize], pos: usize, save_snap: bool, logits: bool, timing: Option<&ForwardTiming>, kernels: VerifierKernels) -> Result<Vec<usize>, String> {
        let bs = tokens.len();
        let limit = if save_snap || logits { MAX_BATCH } else { self.prefill_batch_limit() };
        assert!((1..=limit).contains(&bs) && pos + bs <= self.max_seq);
        assert!(bs <= MAX_BATCH || bs % MAX_BATCH == 0);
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

        // Only verifier batches with proper prefixes can use these kernels.
        // Ordinary decode, prefill (even B=4) and MTP keep the legacy pipeline.
        let kernels = if snap_count > 0 { kernels } else { VerifierKernels::LEGACY };
        if let Some(mut qsa) = self.qsa.take() {
            debug_assert!(self.pending_linear_snap.is_none());
            let result = self.forward_qsa(&mut qsa, bs, pos, logits, kernels);
            self.qsa = Some(qsa);
            return result;
        }
        let dn_ssm = if kernels.retain_ssm {
            self.p_dn_ssm_retain.as_ref().unwrap_or(&self.p_dn_ssm)
        } else {
            &self.p_dn_ssm
        };
        let markers = self.decode_timing.as_mut().map(|t| t.mark_pass(Stage::Verify));
        let profile = markers.zip(self.decode_timing.as_ref());
        debug_assert!(profile.is_none() || (timing.is_none() && logits));
        let mut enc = self.device.create_command_encoder(&Default::default());
        if let Some(lane) = self.pending_linear_snap.take() { self.encode_linear_restore(&mut enc, lane); }
        if let Some((p, t)) = profile { p.start_pass(t, &mut enc); }
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: timing.map(ForwardTiming::pass_writes),
            });
            let cmds = if logits { &self.commands[..] } else { &self.commands[..self.head_start] };
            if let Some(timing) = timing.filter(|t| !t.spans.is_empty()) {
                let mut start = 0;
                for (i, span) in timing.spans.iter().enumerate() {
                    self.encode_cmds(&mut cp, &cmds[start..span.end], bs as u32, dn_ssm);
                    start = span.end;
                    if start < cmds.len() {
                        cp.write_timestamp(&timing.queries, i as u32 + 1);
                    }
                }
            } else {
                self.encode_cmds(&mut cp, cmds, bs as u32, dn_ssm);
            }
        }
        if let Some((p, t)) = profile { p.end_pass(t, &mut enc); }
        if logits {
            enc.copy_buffer_to_buffer(&self.argmax_buf, 0, &self.readback_buf, 0, (bs * 4) as u64);
            if let Some((p, t)) = profile { p.end_copy(t, &mut enc); }
            if let Some(probe) = &self.routing_probe { probe.encode_copy(&mut enc); }
        }
        if let Some(timing) = timing {
            timing.resolve(&mut enc);
        }
        self.queue.submit(Some(enc.finish()));
        Ok(if logits { self.read_argmax(bs) } else { Vec::new() })
    }

    /// Process a known prefix; only the last batch needs logits.
    pub(crate) fn prefill_batch_limit(&self) -> usize {
        if self.qsa.is_some() { QSA_PREFILL_BATCH } else { MAX_BATCH }
    }

    pub fn prefill_batch_gpu(&mut self, tokens: &[usize], pos: usize, logits: bool) -> Result<Vec<usize>, String> {
        self.forward_batch(tokens, pos, false, logits, None, VerifierKernels::LEGACY)
    }

    /// Called immediately after the head-bearing target prefill, before MTP
    /// reuses the lane. lm_head and argmax never write to OFF_MIXED_X, so
    /// this is the input to lm_head, not a draft or a post-head activation.
    pub(crate) fn read_prefill_hidden(&self, lane: usize) -> Result<Vec<f32>, String> {
        const BYTES: u64 = 2048 * 4;
        assert!(lane < MAX_BATCH);
        let readback = create_buffer(&self.device, "Last prefill hidden", BYTES,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST).map_err(|e| e.to_string())?;
        self.with_state_readback(lane as u64 * u64::from(BATCH_STRIDE) + u64::from(OFF_MIXED_X), &readback, "prefill hidden", |hidden| {
            if hidden.iter().any(|x| !x.is_finite()) { return Err("Non-finite value in prefill hidden".into()); }
            Ok(hidden.to_vec())
        })
    }

    pub(crate) fn sampling_readback(&self, vocab: usize) -> Result<wgpu::Buffer, String> {
        if !(1..=LOGITS_STRIDE as usize).contains(&vocab) { return Err("Sampling vocabulary exceeds GPU logit layout".into()); }
        create_buffer(&self.device, "Target logits for sampling", vocab as u64 * 4,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST).map_err(|e| e.to_string())
    }

    pub(crate) fn with_logits<T>(&self, lane: usize, readback: &wgpu::Buffer, f: impl FnOnce(&[f32]) -> Result<T, String>) -> Result<T, String> {
        assert!(lane < MAX_BATCH && readback.size() <= u64::from(LOGITS_STRIDE) * 4);
        self.with_state_readback(u64::from(OFF_LOGITS) + lane as u64 * u64::from(LOGITS_STRIDE), readback, "sampling logits", f)
    }

    fn with_state_readback<T>(&self, first: u64, readback: &wgpu::Buffer, label: &str, f: impl FnOnce(&[f32]) -> Result<T, String>) -> Result<T, String> {
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&self.state_buf, first * 4, readback, 0, readback.size());
        self.queue.submit(Some(enc.finish()));
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| format!("Cannot read {label}: {e}"))?;
        let result = f(bytemuck::cast_slice::<u8, f32>(&slice.get_mapped_range()));
        readback.unmap();
        result
    }

    /// Verify speculative tokens and keep a checkpoint for each proper prefix.
    pub fn verify_batch_gpu(&mut self, tokens: &[usize], pos: usize) -> Result<Vec<usize>, String> {
        self.verify_batch_gpu_with_kernels(tokens, pos, VerifierKernels::OPT_IN)
    }

    pub(crate) fn verify_batch_gpu_with_kernels(&mut self, tokens: &[usize], pos: usize, kernels: VerifierKernels) -> Result<Vec<usize>, String> {
        self.forward_batch(tokens, pos, tokens.len() > 1, true, None, kernels)
    }

    pub(crate) fn check_verifier_kernel(&self, kernel: VerifierKernel) -> Result<(), String> {
        match kernel {
            VerifierKernel::SsmRetain if self.p_dn_ssm_retain.is_none() =>
                Err("SSM retain needs QWEN4_DN_SSM_RETAIN=1 and at least 32000 bytes of workgroup storage".into()),
            _ => Ok(()),
        }
    }

    pub(crate) fn collect_routing(&self, batch: usize, stats: &mut RoutingStats) -> Result<(), String> {
        self.routing_probe.as_ref().ok_or("Oracle router probe is not enabled")?.collect(&self.device, batch, stats)
    }

    /// Run ALL 40 layers + lm_head + argmax in ONE GPU submit!
    pub fn forward_token_gpu(&mut self, token_id: usize, pos: usize) -> usize {
        self.forward_batch(&[token_id], pos, false, true, None, VerifierKernels::LEGACY).unwrap()[0]
    }

    fn bench_verifier(&mut self, tokens: &[usize], context: usize, bs: usize, measured: std::ops::Range<usize>, timing: Option<&ForwardTiming>, kernels: VerifierKernels) -> (ForwardStats, Vec<usize>) {
        self.reset_state();
        for (i, chunk) in tokens[..context].chunks(MAX_BATCH).enumerate() {
            let pos = i * MAX_BATCH;
            self.prefill_batch_gpu(chunk, pos, pos + chunk.len() == context).unwrap();
        }
        let mut stats = ForwardStats::default();
        let mut predictions = Vec::with_capacity(bs * measured.end);
        for (i, batch) in tokens[context..context + bs * measured.end].chunks_exact(bs).enumerate() {
            if i < measured.start {
                predictions.extend(self.verify_batch_gpu_with_kernels(batch, context + i * bs, kernels).unwrap());
                continue;
            }
            let t0 = Instant::now();
            let preds = self.forward_batch(batch, context + i * bs, bs > 1, true, timing, kernels).unwrap();
            let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
            stats.wall_ms += wall_ms;
            predictions.extend(preds);
            if let Some(timing) = timing { timing.collect(&self.device, &self.queue, wall_ms, &mut stats); }
        }
        (stats, predictions)
    }

    fn bench_ssm_abba(&mut self, tokens: &[usize], short: usize, pass: Option<&ForwardTiming>, detail: Option<&ForwardTiming>) {
        const WARMUP: usize = 4;
        const SAMPLES: usize = 8;
        println!("[SSM A/B] Same loaded verifier and teacher-forced inputs; {WARMUP} warmup and {SAMPLES} measured batches per arm. Not decode tok/s.");
        for context in [short, 416] {
            for bs in 1..=MAX_BATCH {
                let mut expected = None;
                for (mode, timing) in [("pass", pass), ("marked", detail)] {
                    if mode == "marked" && timing.is_none() { continue; }
                    // Rebuild the same prefix for each arm. This keeps the recurrent
                    // and attention inputs identical without another VRAM checkpoint.
                    for (i, candidate) in [false, true, true, false].into_iter().enumerate() {
                        let kernels = if candidate { VerifierKernels::OPT_IN } else { VerifierKernels::LEGACY };
                        let (stats, preds) = self.bench_verifier(tokens, context, bs, WARMUP..WARMUP + SAMPLES, timing, kernels);
                        if let Some(reference) = &expected {
                            assert_eq!(&preds, reference, "SSM verifier parity ctx={context} B={bs} {mode} arm={}", i + 1);
                        } else {
                            expected = Some(preds);
                        }
                        let path = match (candidate, bs) {
                            (false, _) => "legacy",
                            (true, 1) => "legacy-control",
                            (true, _) => "retained",
                        };
                        let gpu = timing.map_or(String::new(), |_| format!(", {}", stats.gpu_summary(SAMPLES)));
                        let detail = stats.stages.get("DeltaNet SSM")
                            .map_or(String::new(), |&(_, ms)| format!(", SSM interval {:.2} ms", ms / stats.gpu_samples as f64));
                        println!("[SSM A/B ctx={context} B={bs} {mode} arm={}] {path}: {:.2} ms wall{gpu}{detail}",
                            i + 1, stats.wall_ms / SAMPLES as f64);
                    }
                }
                println!("[SSM A/B ctx={context} B={bs}] Teacher-forced argmax parity across arms: OK");
            }
        }
    }

    /// Time the real verifier schedule, without removing/reordering any dispatches.
    pub fn bench_breakdown(&mut self) {
        // Known chat prefix and teacher-forced continuation ("Write a short story about GPUs").
        let prompt = [248045usize, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846, 198, 7734, 264, 2716, 3255, 883, 264, 4778, 21966, 13, 248046, 198, 248045, 74455, 198, 248068];
        let tokens: Vec<_> = prompt.iter().copied().cycle().take(DEFAULT_MAX_SEQ).collect();
        let pass = ForwardTiming::new(&self.device, &self.commands, self.head_start, ForwardMarkers::Pass);
        let detail = ForwardTiming::new(&self.device, &self.commands, self.head_start, ForwardMarkers::All);
        if pass.is_none() {
            println!("[Bench] GPU timestamps unavailable on this device; reporting wall time only");
        } else if detail.is_none() {
            println!("[Bench] Per-stage timestamps unavailable; reporting whole compute passes");
        }
        if self.p_dn_ssm_retain.is_some() {
            self.bench_ssm_abba(&tokens, prompt.len(), pass.as_ref(), detail.as_ref());
            return;
        }
        const SAMPLES: usize = 6;
        let n = SAMPLES as f64;
        for context in [prompt.len(), 416] {
            for bs in 1..=MAX_BATCH {
                if context > prompt.len() && bs != 1 && bs != MAX_BATCH { continue; }
                let (stats, _) = self.bench_verifier(&tokens, context, bs, 0..SAMPLES, pass.as_ref(), VerifierKernels::LEGACY);
                let gpu = pass.as_ref().map_or(String::new(), |_| format!(", {}", stats.gpu_summary(SAMPLES)));
                println!("[Verifier ctx={context} B={bs}] {:.2} ms wall{gpu} (mean of {SAMPLES})", stats.wall_ms / n);
                if let Some(detail) = detail.as_ref().filter(|_| bs == 1 || bs == MAX_BATCH) {
                    let (stats, _) = self.bench_verifier(&tokens, context, bs, 0..SAMPLES, Some(detail), VerifierKernels::LEGACY);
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
                    self.mtp_cache_gpu(&[prompt[pos + 1]], pos, 0).unwrap();
                }
            }
            let mut hits = 0usize;
            let mut total_ms = 0.0f64;
            let n_steps = 20usize;
            for step in 0..n_steps {
                let pos = prompt.len() + step;
                let tm = Instant::now();
                let mut draft = [0];
                self.mtp_draft_gpu(next_tok, pos - 1, 0, &mut draft, RecursiveHead::Shortlist).unwrap();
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
fn e8_gate_up_tile_shader_specializations_compile_without_a_gpu() {
    let compile = shader_compiler(include_str!("shaders/gpu_e8.wgsl"));
    for quant_mode in [1.0, 2.0] {
        for lut in [0.0, 1.0] {
            compile("e8_moe_gate_up_tile4", &[
                ("E8_DIRECT_SLAB", 1.0), ("E8_MED_LUT", lut), ("E8_QUANT_MODE", quant_mode),
            ]);
        }
    }
    compile("e8_moe_down_high_tile4", &[("E8_DIRECT_SLAB", 1.0), ("E8_QUANT_MODE", 1.0)]);
}

#[cfg(test)]
#[test]
fn q8_tile_shader_specializations_compile_without_a_gpu() {
    let compile = shader_compiler(include_str!("shaders/gpu_q8.wgsl"));
    for entry in ["q8_matvec_tiled", "q8_matvec_packed"] {
        for batch in 1..=MAX_BATCH {
            for merged in [0.0, 1.0] {
                for prefetch in [0.0, 1.0] {
                    compile(entry, &[
                        ("Q8_DIRECT_SLAB", 1.0), ("Q8_BATCH", batch as f64), ("Q8_MERGED", merged), ("Q8_PACK_PREFETCH", prefetch),
                    ]);
                }
            }
        }
    }
    compile("argmax_state", &[]);
    compile("argmax_state", &[("ARGMAX_TILED", 1.0)]);
    compile("argmax_finish_tiles", &[]);
}

#[cfg(test)]
mod q8_tests;
#[cfg(test)]
mod swiglu_fwht_tests;
