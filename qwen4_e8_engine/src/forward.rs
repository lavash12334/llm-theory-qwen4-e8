use crate::loader::LoadedModel;
use bytemuck::{Pod, Zeroable};
use half::f16;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct FwhtParams {
    pub k: u32,
    pub inv_sqrt_k: f32,
    pub x_off: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct E8Params {
    pub m_rows: u32,
    pub k_cols: u32,
    pub e8_off: u32,
    pub ms_off: u32,
    pub rs_off: u32,
    pub csr_rc_off: u32,
    pub csr_ent_off: u32,
    pub col_bits: u32,
    pub sub_gain_low: f32,
    pub packed24: u32,
    pub csr_vals_off: u32,
    pub y_off: u32,
    pub x_off: u32,
    pub _pad3: u32,
    pub _pad4: u32,
    pub _pad5: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Q8Params {
    pub m_rows: u32,
    pub k_cols: u32,
    pub scales_off: u32,
    pub quants_off: u32,
    pub y_off: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

#[derive(Default)]
pub struct AwqCalibCollector {
    pub sum_sq: HashMap<String, Vec<f64>>,
    pub counts: HashMap<String, u64>,
}

#[derive(Serialize, Deserialize)]
pub struct AwqCalibDump {
    pub tensors: HashMap<String, Vec<f32>>,
}

impl AwqCalibCollector {
    pub fn record(&mut self, tensor_name: &str, x: &[f32]) {
        let entry = self
            .sum_sq
            .entry(tensor_name.to_string())
            .or_insert_with(|| vec![0.0f64; x.len()]);
        for (dst, &v) in entry.iter_mut().zip(x.iter()) {
            *dst += (v as f64) * (v as f64);
        }
        *self.counts.entry(tensor_name.to_string()).or_insert(0) += 1;
    }

    pub fn save_json(&self, path: &Path) -> Result<(), String> {
        let mut out = HashMap::new();
        for (name, sq) in &self.sum_sq {
            let cnt = (*self.counts.get(name).unwrap_or(&1)).max(1) as f64;
            let rms: Vec<f32> = sq.iter().map(|&s| (s / cnt).sqrt() as f32).collect();
            out.insert(name.clone(), rms);
        }
        let dump = AwqCalibDump { tensors: out };
        let f = File::create(path).map_err(|e| format!("Failed to create {}: {e}", path.display()))?;
        serde_json::to_writer(f, &dump).map_err(|e| format!("Failed to serialize calib: {e}"))?;
        Ok(())
    }
}

pub struct GpuPipelines {
    pub fwht: wgpu::ComputePipeline,
    pub e8_high: wgpu::ComputePipeline,
    pub e8_med: wgpu::ComputePipeline,
    pub q8_0: wgpu::ComputePipeline,
}

impl GpuPipelines {
    pub fn new(device: &wgpu::Device) -> Self {
        let fwht_s = device.create_shader_module(wgpu::include_wgsl!("shaders/fwht.wgsl"));
        let e8h_s = device.create_shader_module(wgpu::include_wgsl!("shaders/e8_high_matvec.wgsl"));
        let e8m_s = device.create_shader_module(wgpu::include_wgsl!("shaders/e8_med_matvec.wgsl"));
        let q8_s = device.create_shader_module(wgpu::include_wgsl!("shaders/q8_0_matvec.wgsl"));

        let mk = |label, module, entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        Self {
            fwht: mk("fwht", &fwht_s, "main"),
            e8_high: mk("e8_high", &e8h_s, "main"),
            e8_med: mk("e8_med", &e8m_s, "main"),
            q8_0: mk("q8_0", &q8_s, "main"),
        }
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

/// Qwen4ExpTextRMSNorm: output = norm(x) * (1.0 + weight)
fn rmsnorm_1p(x: &[f32], w: &[f32], group_size: Option<usize>, eps: f32) -> Vec<f32> {
    let n = x.len();
    let gs = group_size.unwrap_or(n);
    let mut out = vec![0.0f32; n];
    for g in 0..(n / gs) {
        let off = g * gs;
        let mut ss = 0.0f64;
        for i in 0..gs {
            let v = x[off + i] as f64;
            ss += v * v;
        }
        let inv = 1.0 / ((ss / (gs as f64)) + (eps as f64)).sqrt();
        for i in 0..gs {
            out[off + i] = ((x[off + i] as f64) * inv) as f32 * (1.0 + w[off + i]);
        }
    }
    out
}

/// Qwen4ExpTextRMSNormGated: sigmoid(gate) * weight * rmsnorm(x) (output_gate_type = "sigmoid" in config.json)
fn rmsnorm_gated(x: &[f32], gate: &[f32], w: &[f32], head_dim: usize, eps: f32) -> Vec<f32> {
    let n = x.len();
    let mut out = vec![0.0f32; n];
    for h in 0..(n / head_dim) {
        let off = h * head_dim;
        let mut ss = 0.0f64;
        for i in 0..head_dim {
            let v = x[off + i] as f64;
            ss += v * v;
        }
        let inv = (1.0 / ((ss / (head_dim as f64)) + (eps as f64)).sqrt()) as f32;
        for i in 0..head_dim {
            out[off + i] = (x[off + i] * inv * w[i]) * sigmoid(gate[off + i]);
        }
    }
    out
}

fn l2norm_inplace(x: &mut [f32], eps: f32) {
    let mut ss = 0.0f64;
    for &v in x.iter() {
        ss += (v as f64) * (v as f64);
    }
    let inv = (1.0 / (ss + (eps as f64)).sqrt()) as f32;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

pub struct Qwen4Runtime {
    pub model: LoadedModel,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub pipes: GpuPipelines,
    pub bin_mmap: Mmap,
    pub signs_bufs: HashMap<String, wgpu::Buffer>,
    // Cached small FP16/FP32/Q8_0 tensors (norms, routers, A_log, dt_bias, conv1d) in RAM
    pub f32_cache: HashMap<String, Vec<f32>>,
    pub i64_cache: HashMap<String, Vec<i64>>,

    // Layer states across tokens
    // 10 full_attention layers: kv_k[attn_idx][pos * (2*256) + ...]
    pub kv_k: Vec<Vec<f32>>,
    pub kv_v: Vec<Vec<f32>>,
    // 30 linear_attention layers: conv_state [conv_dim * (kernel-1)], ssm_state [32 * 128 * 128]
    pub linear_conv_state: Vec<Vec<f32>>,
    pub linear_ssm_state: Vec<Vec<f32>>,
    // Persistent GPU scratch buffers (avoid per-MatVec allocations)
    pub scratch_x: wgpu::Buffer,
    pub scratch_x_rot: wgpu::Buffer,
    pub scratch_y: wgpu::Buffer,
    pub scratch_readback: wgpu::Buffer,
    pub overflow_buf: wgpu::Buffer,
    // PLE layer 1 states: prev_tokens (context_len=2, init eos=248044) & dilated conv state (9 * 8192)
    pub ple_prev_tokens: Vec<i64>,
    pub ple_conv_state: Vec<f32>,
}

impl Qwen4Runtime {
    pub fn new(
        model: LoadedModel,
        device: wgpu::Device,
        queue: wgpu::Queue,
        bin_path: std::path::PathBuf,
    ) -> Self {
        let pipes = GpuPipelines::new(&device);
        let mut signs_bufs = HashMap::new();
        for (name, meta) in &model.index.tensors {
            if !meta.hadamard_signs.is_empty() {
                let signs_f32: Vec<f32> = meta.hadamard_signs.iter().map(|&s| s as f32).collect();
                let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(name),
                    contents: bytemuck::cast_slice(&signs_f32),
                    usage: wgpu::BufferUsages::STORAGE,
                });
                signs_bufs.insert(name.clone(), buf);
            }
        }

        let bin_file = File::open(&bin_path).expect("Failed to open qwen4_e8.bin");
        let bin_mmap = unsafe { Mmap::map(&bin_file) }.expect("Failed to mmap qwen4_e8.bin");

        // Allocate reusable GPU scratch buffers sized for largest hidden/vocab dims
        // Max x_in = 8192 floats (32 KB), max y_out = vocab_size (248320 floats ~ 1 MB)
        let max_x_bytes = 8192u64 * 4;
        let max_y_bytes = 262144u64 * 4;
        let scratch_x = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scratch_x"),
            size: max_x_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scratch_x_rot = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scratch_x_rot"),
            size: max_x_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let scratch_y = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scratch_y"),
            size: max_y_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let scratch_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scratch_readback"),
            size: max_y_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let overflow_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("overflow_buf"),
            size: 64 * 1024 * 1024,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut rt = Self {
            model,
            device,
            queue,
            pipes,
            bin_mmap,
            signs_bufs,
            f32_cache: HashMap::new(),
            i64_cache: HashMap::new(),
            kv_k: vec![Vec::new(); 40],
            kv_v: vec![Vec::new(); 40],
            linear_conv_state: vec![Vec::new(); 40],
            linear_ssm_state: vec![Vec::new(); 40],
            scratch_x,
            scratch_x_rot,
            scratch_y,
            scratch_readback,
            overflow_buf,
            ple_prev_tokens: vec![248044, 248044],
            ple_conv_state: vec![0.0f32; 9 * 8192],
        };
        rt.reset_state();
        rt
    }

    pub fn reset_state(&mut self) {
        for v in &mut self.kv_k { v.clear(); }
        for v in &mut self.kv_v { v.clear(); }
        for v in &mut self.linear_conv_state { v.clear(); }
        for v in &mut self.linear_ssm_state { v.clear(); }
        self.ple_prev_tokens = vec![248044, 248044];
        self.ple_conv_state.fill(0.0);
    }

    fn read_tensor_f32(&mut self, name: &str) -> Result<Vec<f32>, String> {
        if let Some(cached) = self.f32_cache.get(name) {
            return Ok(cached.clone());
        }
        let meta = self
            .model
            .index
            .tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor {name}"))?;
        let off = meta.offset as usize;
        let len = meta.nbytes as usize;
        let slice = &self.bin_mmap[off..off + len];
        let vec = match meta.quant.as_str() {
            "FP32" => bytemuck::cast_slice::<u8, f32>(slice).to_vec(),
            "FP16" => slice
                .chunks_exact(2)
                .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect(),
            "Q8_0" => {
                let s_bytes = meta.scales_nbytes as usize;
                let s_slice = &slice[..s_bytes];
                let q_slice = &slice[s_bytes..];
                let n_blocks = s_bytes / 2;
                let mut out = vec![0.0f32; n_blocks * 32];
                for b in 0..n_blocks {
                    let sc = f16::from_bits(u16::from_le_bytes([s_slice[b * 2], s_slice[b * 2 + 1]])).to_f32();
                    for j in 0..32 {
                        out[b * 32 + j] = (q_slice[b * 32 + j] as i8 as f32) * sc;
                    }
                }
                out
            }
            other => return Err(format!("Expected FP16/FP32/Q8_0 for {name}, got {other}")),
        };
        // Cache small tensors (< 4M elements) to avoid re-decoding every token
        if vec.len() <= 4_194_304 {
            self.f32_cache.insert(name.to_string(), vec.clone());
        }
        Ok(vec)
    }

    fn read_tensor_i64(&mut self, name: &str) -> Result<Vec<i64>, String> {
        if let Some(cached) = self.i64_cache.get(name) {
            return Ok(cached.clone());
        }
        let meta = self
            .model
            .index
            .tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor {name}"))?;
        let off = meta.offset as usize;
        let len = meta.nbytes as usize;
        let slice = &self.bin_mmap[off..off + len];
        let vec = if meta.quant == "INT64" {
            bytemuck::cast_slice::<u8, i64>(slice).to_vec()
        } else {
            self.read_tensor_f32(name)?.into_iter().map(|v| v as i64).collect()
        };
        self.i64_cache.insert(name.to_string(), vec.clone());
        Ok(vec)
    }

    /// Unified linear projection: dispatches Q8_0 on GPU or FP16/FP32 on CPU
    fn linear(&mut self, name: &str, x: &[f32]) -> Result<Vec<f32>, String> {
        let meta = self
            .model
            .index
            .tensors
            .get(name)
            .ok_or_else(|| format!("Missing tensor {name}"))?;
        if meta.quant == "Q8_0" {
            return self.gpu_q8_matvec(name, x);
        }
        let m_rows = meta.shape[0];
        let k_cols = meta.shape[1];
        let w = self.read_tensor_f32(name)?;
        let mut out = vec![0.0f32; m_rows];
        for r in 0..m_rows {
            let row = &w[r * k_cols..(r + 1) * k_cols];
            let mut acc = 0.0f32;
            for c in 0..k_cols {
                acc += row[c] * x[c];
            }
            out[r] = acc;
        }
        Ok(out)
    }

    /// Dequantize 1 row of Q8_0 embed_tokens.weight from mmap
    pub fn embed_token(&self, token_id: usize) -> Result<Vec<f32>, String> {
        let meta = self
            .model
            .index
            .tensors
            .get("model.language_model.embed_tokens.weight")
            .ok_or("Missing model.language_model.embed_tokens.weight")?;
        let hidden = meta.shape[1];
        let blocks_per_row = hidden / 32;
        let scales_off = meta.offset as usize + token_id * blocks_per_row * 2;
        let quants_off = meta.offset as usize + meta.scales_nbytes as usize + token_id * hidden;

        let s_buf = &self.bin_mmap[scales_off..scales_off + blocks_per_row * 2];
        let q_buf = &self.bin_mmap[quants_off..quants_off + hidden];

        let mut out = vec![0.0f32; hidden];
        for b in 0..blocks_per_row {
            let sc_bits = u16::from_le_bytes([s_buf[b * 2], s_buf[b * 2 + 1]]);
            let sc = f16::from_bits(sc_bits).to_f32();
            for j in 0..32 {
                let q = q_buf[b * 32 + j] as i8;
                out[b * 32 + j] = (q as f32) * sc;
            }
        }
        Ok(out)
    }

    /// Lookup n-gram embedding row from mmap'd engram_table.bin (layers.1 PLE)
    pub fn lookup_engram_row_flat(&self, global_row: usize) -> Result<Vec<f32>, String> {
        let mmap = self.model.engram_mmap.as_ref().ok_or("engram_table.bin not mapped")?;
        let shard_dim = self.model.index.engram_table.shard_shape[1];
        let byte_off = global_row * shard_dim * 2;
        if byte_off + shard_dim * 2 > mmap.len() {
            return Err(format!("Engram row {global_row} out of bounds"));
        }
        let slice = &mmap[byte_off..byte_off + shard_dim * 2];
        let is_bf16 = self.model.index.engram_table.dtype == "bfloat16";
        let mut out = Vec::with_capacity(shard_dim);
        for chunk in slice.chunks_exact(2) {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            let val = if is_bf16 {
                f32::from_bits((bits as u32) << 16)
            } else {
                f16::from_bits(bits).to_f32()
            };
            out.push(val);
        }
        Ok(out)
    }

    pub fn gpu_q8_matvec(&self, tensor_name: &str, x: &[f32]) -> Result<Vec<f32>, String> {
        let meta = self
            .model
            .index
            .tensors
            .get(tensor_name)
            .ok_or_else(|| format!("Missing tensor {tensor_name}"))?;
        let m_rows = meta.shape[0] as u32;
        let k_cols = meta.shape[1] as u32;
        let (weight_buf, local_off) = if let Some((slab_idx, loff)) = self.model.resolve_range(meta.offset, meta.nbytes) {
            (&self.model.slabs[slab_idx].buffer, loff)
        } else {
            let off = meta.offset as usize;
            let len = meta.nbytes as usize;
            if len > 64 * 1024 * 1024 {
                // Large overflow tensor (e.g. lm_head): compute on CPU from mmap
                let blocks_per_row = (k_cols as usize) / 32;
                let s_base = off;
                let q_base = off + meta.scales_nbytes as usize;
                let mut out = vec![0.0f32; m_rows as usize];
                for r in 0..(m_rows as usize) {
                    let mut acc = 0.0f32;
                    for b in 0..blocks_per_row {
                        let sb = s_base + (r * blocks_per_row + b) * 2;
                        let sc = f16::from_bits(u16::from_le_bytes([self.bin_mmap[sb], self.bin_mmap[sb + 1]])).to_f32();
                        let qb = q_base + r * (k_cols as usize) + b * 32;
                        let mut bdot = 0.0f32;
                        for j in 0..32 {
                            bdot += (self.bin_mmap[qb + j] as i8 as f32) * x[b * 32 + j];
                        }
                        acc += bdot * sc;
                    }
                    out[r] = acc;
                }
                return Ok(out);
            }
            let padded_len = (len + 3) & !3;
            let mut tmp = vec![0u8; padded_len];
            tmp[..len].copy_from_slice(&self.bin_mmap[off..off + len]);
            self.queue.write_buffer(&self.overflow_buf, 0, &tmp);
            (&self.overflow_buf, 0u32)
        };

        let params = Q8Params {
            m_rows,
            k_cols,
            scales_off: local_off,
            quants_off: local_off + meta.scales_nbytes as u32,
            y_off: 0,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        let ubuf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        self.queue.write_buffer(&self.scratch_x, 0, bytemuck::cast_slice(x));

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipes.q8_0.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: weight_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.scratch_x.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.scratch_y.as_entire_binding() },
            ],
        });

        let y_bytes = (m_rows as u64) * 4;
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&self.pipes.q8_0);
            cp.set_bind_group(0, &bg, &[]);
            cp.dispatch_workgroups(m_rows, 1, 1);
        }
        enc.copy_buffer_to_buffer(&self.scratch_y, 0, &self.scratch_readback, 0, y_bytes);
        self.queue.submit(Some(enc.finish()));
        self.device.poll(wgpu::Maintain::Wait);

        let slice = self.scratch_readback.slice(..y_bytes);
        pollster::block_on(async {
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
            self.device.poll(wgpu::Maintain::Wait);
            rx.recv().unwrap().unwrap();
        });
        let out = {
            let data = slice.get_mapped_range();
            bytemuck::cast_slice::<u8, f32>(&data).to_vec()
        };
        self.scratch_readback.unmap();
        Ok(out)
    }

    /// Batched Q8_0 MatVec: all projections share input `x` and execute in 1 GPU submit.
    pub fn gpu_q8_matvec_batch(&mut self, x: &[f32], names: &[&str]) -> Result<Vec<Vec<f32>>, String> {
        // Ensure all weights are in VRAM (or fall back if any is overflow/non-Q8)
        for &n in names {
            let meta = self.model.index.tensors.get(n).ok_or_else(|| format!("Missing {n}"))?;
            if meta.quant != "Q8_0" || self.model.resolve_range(meta.offset, meta.nbytes).is_none() {
                let mut res = Vec::with_capacity(names.len());
                for &nm in names { res.push(self.linear(nm, x)?); }
                return Ok(res);
            }
        }

        self.queue.write_buffer(&self.scratch_x, 0, bytemuck::cast_slice(x));
        let mut y_off = 0u32;
        let mut ranges = Vec::with_capacity(names.len());
        let mut ubufs = Vec::with_capacity(names.len());
        let mut bgs = Vec::with_capacity(names.len());
        let mut m_list = Vec::with_capacity(names.len());

        for &n in names {
            let meta = &self.model.index.tensors[n];
            let m_rows = meta.shape[0] as u32;
            let k_cols = meta.shape[1] as u32;
            let (slab_idx, loff) = self.model.resolve_range(meta.offset, meta.nbytes).unwrap();
            let params = Q8Params {
                m_rows,
                k_cols,
                scales_off: loff,
                quants_off: loff + meta.scales_nbytes as u32,
                y_off,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            let ubuf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.pipes.q8_0.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.model.slabs[slab_idx].buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.scratch_x.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.scratch_y.as_entire_binding() },
                ],
            });
            ubufs.push(ubuf);
            bgs.push(bg);
            m_list.push(m_rows);
            ranges.push((y_off as usize, m_rows as usize));
            y_off += m_rows;
        }

        let total_y_bytes = (y_off as u64) * 4;
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&self.pipes.q8_0);
            for i in 0..names.len() {
                cp.set_bind_group(0, &bgs[i], &[]);
                cp.dispatch_workgroups(m_list[i], 1, 1);
            }
        }
        enc.copy_buffer_to_buffer(&self.scratch_y, 0, &self.scratch_readback, 0, total_y_bytes);
        self.queue.submit(Some(enc.finish()));
        self.device.poll(wgpu::Maintain::Wait);

        let slice = self.scratch_readback.slice(..total_y_bytes);
        pollster::block_on(async {
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
            self.device.poll(wgpu::Maintain::Wait);
            rx.recv().unwrap().unwrap();
        });
        let flat = {
            let data = slice.get_mapped_range();
            bytemuck::cast_slice::<u8, f32>(&data).to_vec()
        };
        self.scratch_readback.unmap();
        Ok(ranges.into_iter().map(|(off, len)| flat[off..off + len].to_vec()).collect())
    }

    /// Batched E8 experts: runs FWHT + all 8 experts in 1 single GPU submit.
    pub fn gpu_e8_experts_batch(
        &self,
        tensor_name: &str,
        expert_indices: &[usize],
        inputs: &[&[f32]],
        shared_input: bool,
        sub_gain_low: f32,
    ) -> Result<Vec<Vec<f32>>, String> {
        let meta = self
            .model
            .index
            .tensors
            .get(tensor_name)
            .ok_or_else(|| format!("Missing tensor {tensor_name}"))?;
        let m_rows = meta.shape[1] as u32;
        let k_cols = meta.shape[2] as u32;
        let signs_buf = self
            .signs_bufs
            .get(tensor_name)
            .ok_or_else(|| format!("Missing hadamard_signs for {tensor_name}"))?;

        // Check all experts are in VRAM; otherwise fall back
        for &eidx in expert_indices {
            let exp = &meta.experts[eidx];
            if self.model.resolve_range(exp.offset, exp.nbytes).is_none() {
                let mut res = Vec::with_capacity(expert_indices.len());
                for (i, &ei) in expert_indices.iter().enumerate() {
                    let x = if shared_input { inputs[0] } else { inputs[i] };
                    res.push(self.gpu_e8_expert_matvec(tensor_name, ei, x, sub_gain_low)?);
                }
                return Ok(res);
            }
        }

        if shared_input {
            self.queue.write_buffer(&self.scratch_x, 0, bytemuck::cast_slice(inputs[0]));
        } else {
            let mut packed_x = Vec::with_capacity(inputs.len() * (k_cols as usize));
            for x in inputs {
                packed_x.extend_from_slice(x);
            }
            self.queue.write_buffer(&self.scratch_x, 0, bytemuck::cast_slice(&packed_x));
        }

        let n_fwht = if shared_input { 1 } else { expert_indices.len() };
        let mut fwht_ubufs = Vec::with_capacity(n_fwht);
        let mut fwht_bgs = Vec::with_capacity(n_fwht);
        for i in 0..n_fwht {
            let fu = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::bytes_of(&FwhtParams {
                    k: k_cols,
                    inv_sqrt_k: 1.0 / (k_cols as f32).sqrt(),
                    x_off: (i as u32) * k_cols,
                    _pad1: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let fbg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.pipes.fwht.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: fu.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.scratch_x.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: signs_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.scratch_x_rot.as_entire_binding() },
                ],
            });
            fwht_ubufs.push(fu);
            fwht_bgs.push(fbg);
        }

        let pipe = if meta.quant == "E8_HIGH" { &self.pipes.e8_high } else { &self.pipes.e8_med };
        let mut e8_ubufs = Vec::with_capacity(expert_indices.len());
        let mut e8_bgs = Vec::with_capacity(expert_indices.len());
        for (i, &eidx) in expert_indices.iter().enumerate() {
            let exp = &meta.experts[eidx];
            let (slab_idx, loff) = self.model.resolve_range(exp.offset, exp.nbytes).unwrap();
            let e8_off = loff;
            let ms_off = e8_off + exp.e8_bytes as u32;
            let rs_off = ms_off + exp.micro_scales_bytes as u32;
            let csr_rc_off = rs_off + exp.row_scale_bytes as u32;
            let (csr_ent_off, csr_vals_off, packed24_u) = if exp.csr.packed24 {
                (csr_rc_off + exp.csr.row_counts_bytes as u32, 0u32, 1u32)
            } else {
                let ent = csr_rc_off + exp.csr.row_ptr_bytes as u32;
                let vals = ent + exp.csr.col_idx_bytes as u32;
                (ent, vals, 0u32)
            };
            let eu = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::bytes_of(&E8Params {
                    m_rows,
                    k_cols,
                    e8_off,
                    ms_off,
                    rs_off,
                    csr_rc_off,
                    csr_ent_off,
                    col_bits: exp.csr.col_bits,
                    sub_gain_low,
                    packed24: packed24_u,
                    csr_vals_off,
                    y_off: (i as u32) * m_rows,
                    x_off: if shared_input { 0 } else { (i as u32) * k_cols },
                    _pad3: 0,
                    _pad4: 0,
                    _pad5: 0,
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let ebg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: eu.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.model.slabs[slab_idx].buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.scratch_x_rot.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.scratch_x.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.scratch_y.as_entire_binding() },
                ],
            });
            e8_ubufs.push(eu);
            e8_bgs.push(ebg);
        }

        let total_y_bytes = (expert_indices.len() as u64) * (m_rows as u64) * 4;
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&self.pipes.fwht);
            for fbg in &fwht_bgs {
                cp.set_bind_group(0, fbg, &[]);
                cp.dispatch_workgroups(1, 1, 1);
            }
            cp.set_pipeline(pipe);
            for ebg in &e8_bgs {
                cp.set_bind_group(0, ebg, &[]);
                cp.dispatch_workgroups(m_rows, 1, 1);
            }
        }
        enc.copy_buffer_to_buffer(&self.scratch_y, 0, &self.scratch_readback, 0, total_y_bytes);
        self.queue.submit(Some(enc.finish()));
        self.device.poll(wgpu::Maintain::Wait);

        let slice = self.scratch_readback.slice(..total_y_bytes);
        pollster::block_on(async {
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
            self.device.poll(wgpu::Maintain::Wait);
            rx.recv().unwrap().unwrap();
        });
        let flat = {
            let data = slice.get_mapped_range();
            bytemuck::cast_slice::<u8, f32>(&data).to_vec()
        };
        self.scratch_readback.unmap();
        let m_usize = m_rows as usize;
        Ok((0..expert_indices.len())
            .map(|i| flat[i * m_usize..(i + 1) * m_usize].to_vec())
            .collect())
    }

    pub fn gpu_e8_expert_matvec(
        &self,
        tensor_name: &str,
        expert_idx: usize,
        x_in: &[f32],
        sub_gain_low: f32,
    ) -> Result<Vec<f32>, String> {
        let meta = self
            .model
            .index
            .tensors
            .get(tensor_name)
            .ok_or_else(|| format!("Missing tensor {tensor_name}"))?;
        let m_rows = meta.shape[1] as u32;
        let k_cols = meta.shape[2] as u32;
        let exp = meta
            .experts
            .get(expert_idx)
            .ok_or_else(|| format!("Expert {expert_idx} out of range"))?;
        let (weight_buf, local_off) = if let Some((slab_idx, loff)) = self.model.resolve_range(exp.offset, exp.nbytes) {
            (&self.model.slabs[slab_idx].buffer, loff)
        } else {
            let off = exp.offset as usize;
            let len = exp.nbytes as usize;
            let padded_len = (len + 3) & !3;
            let mut tmp = vec![0u8; padded_len];
            tmp[..len].copy_from_slice(&self.bin_mmap[off..off + len]);
            self.queue.write_buffer(&self.overflow_buf, 0, &tmp);
            (&self.overflow_buf, 0u32)
        };
        let signs_buf = self
            .signs_bufs
            .get(tensor_name)
            .ok_or_else(|| format!("Missing hadamard_signs for {tensor_name}"))?;

        self.queue.write_buffer(&self.scratch_x, 0, bytemuck::cast_slice(x_in));

        let fwht_u = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&FwhtParams {
                k: k_cols,
                inv_sqrt_k: 1.0 / (k_cols as f32).sqrt(),
                x_off: 0,
                _pad1: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let e8_off = local_off;
        let ms_off = e8_off + exp.e8_bytes as u32;
        let rs_off = ms_off + exp.micro_scales_bytes as u32;
        let csr_rc_off = rs_off + exp.row_scale_bytes as u32;
        let (csr_ent_off, csr_vals_off, packed24_u) = if exp.csr.packed24 {
            (csr_rc_off + exp.csr.row_counts_bytes as u32, 0u32, 1u32)
        } else {
            let ent = csr_rc_off + exp.csr.row_ptr_bytes as u32;
            let vals = ent + exp.csr.col_idx_bytes as u32;
            (ent, vals, 0u32)
        };

        let e8_u = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&E8Params {
                m_rows,
                k_cols,
                e8_off,
                ms_off,
                rs_off,
                csr_rc_off,
                csr_ent_off,
                col_bits: exp.csr.col_bits,
                sub_gain_low,
                packed24: packed24_u,
                csr_vals_off,
                y_off: 0,
                x_off: 0,
                _pad3: 0,
                _pad4: 0,
                _pad5: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let fwht_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipes.fwht.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: fwht_u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.scratch_x.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: signs_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.scratch_x_rot.as_entire_binding() },
            ],
        });

        let pipe = if meta.quant == "E8_HIGH" {
            &self.pipes.e8_high
        } else {
            &self.pipes.e8_med
        };
        let e8_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: e8_u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: weight_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.scratch_x_rot.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.scratch_x.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.scratch_y.as_entire_binding() },
            ],
        });

        let y_bytes = (m_rows as u64) * 4;
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&self.pipes.fwht);
            cp.set_bind_group(0, &fwht_bg, &[]);
            cp.dispatch_workgroups(1, 1, 1);

            cp.set_pipeline(pipe);
            cp.set_bind_group(0, &e8_bg, &[]);
            cp.dispatch_workgroups(m_rows, 1, 1);
        }
        enc.copy_buffer_to_buffer(&self.scratch_y, 0, &self.scratch_readback, 0, y_bytes);
        self.queue.submit(Some(enc.finish()));
        self.device.poll(wgpu::Maintain::Wait);

        let slice = self.scratch_readback.slice(..y_bytes);
        pollster::block_on(async {
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
            self.device.poll(wgpu::Maintain::Wait);
            rx.recv().unwrap().unwrap();
        });
        let out = {
            let data = slice.get_mapped_range();
            bytemuck::cast_slice::<u8, f32>(&data).to_vec()
        };
        self.scratch_readback.unmap();
        Ok(out)
    }

    /// Qwen4ExpTextGatedResidual: returns (mixed_input [2048], optional injection_weights [4])
    fn gated_residual(&mut self, prefix: &str, hyper_input: &[f32], use_combine: bool) -> Result<(Vec<f32>, Option<Vec<f32>>), String> {
        let hc_count = 4usize;
        let hidden = 2048usize;
        let norm_w = self.read_tensor_f32(&format!("{prefix}.hc_norm.weight"))?;
        let normed = rmsnorm_1p(hyper_input, &norm_w, Some(hidden), 1e-6);

        let mut normed_div = normed.clone();
        for v in &mut normed_div { *v /= hc_count as f32; }
        let mut down = self.linear(&format!("{prefix}.input_mix_weight_down.weight"), &normed_div)?;
        for v in &mut down { *v = silu(*v); }
        let mut up = self.linear(&format!("{prefix}.input_mix_weight_up.weight"), &down)?;
        for v in &mut up { *v = sigmoid(*v); }

        let mut mixed = vec![0.0f32; hidden];
        for c in 0..hc_count {
            for i in 0..hidden {
                mixed[i] += up[c * hidden + i] * normed[c * hidden + i];
            }
        }
        for v in &mut mixed { *v /= hc_count as f32; }

        if !use_combine {
            return Ok((mixed, None));
        }
        let mut inj = self.linear(&format!("{prefix}.block_inject_weight.weight"), &normed)?;
        for v in &mut inj {
            *v = 2.0 * sigmoid(*v / (hc_count as f32));
        }
        Ok((mixed, Some(inj)))
    }

    /// Qwen4ExpTextPLELayer on layer 1 (8 heads per ngram * 2 ngrams = 16 heads, dilated conv1d)
    fn ple_layer_1(&mut self, hyper_states: &[f32], token_id: usize) -> Result<Vec<f32>, String> {
        let p = "model.language_model.layers.1.ple";
        let hc_count = 4usize;
        let hidden = 2048usize;
        let hc_hidden = hc_count * hidden; // 8192

        // 1) NGramEmbedding lookup
        let mults = self.read_tensor_i64(&format!("{p}.ple_embedding.layer_multipliers"))?;
        let vocab_sizes = self.read_tensor_i64(&format!("{p}.ple_embedding.ngram_heads_vocab_sizes"))?;
        let offsets = self.read_tensor_i64(&format!("{p}.ple_embedding.ngram_heads_offsets"))?;
        let eos: i64 = 248044;

        let t0 = token_id as i64;
        let t1 = if t0 == eos { eos } else { self.ple_prev_tokens[1] };
        let t2 = if t0 == eos || t1 == eos { eos } else { self.ple_prev_tokens[0] };
        self.ple_prev_tokens = vec![self.ple_prev_tokens[1], t0];

        let mut embeddings = Vec::with_capacity(2048);
        for ngram in 2..=3usize {
            let start_h = (ngram - 2) * 8;
            let mut mixed_id = t0.wrapping_mul(mults[0]);
            if ngram >= 2 {
                mixed_id ^= t1.wrapping_mul(mults[1]);
            }
            if ngram >= 3 {
                mixed_id ^= t2.wrapping_mul(mults[2]);
            }
            for h in 0..8usize {
                let idx = start_h + h;
                let vs = vocab_sizes[idx];
                let rem = mixed_id.rem_euclid(vs);
                let global_row = (offsets[idx] + rem) as usize;
                let row = self.lookup_engram_row_flat(global_row)?;
                embeddings.extend_from_slice(&row);
            }
        }

        // 2) Key/Value/Query gating
        let k_raw = self.linear(&format!("{p}.key_proj.weight"), &embeddings)?;
        let nk_w = self.read_tensor_f32(&format!("{p}.norm_key.weight"))?;
        let key_normed = rmsnorm_1p(&k_raw, &nk_w, Some(hidden), 1e-6);

        let value = self.linear(&format!("{p}.value_proj.weight"), &embeddings)?;
        let nq_w = self.read_tensor_f32(&format!("{p}.norm_query.weight"))?;
        let query_normed = rmsnorm_1p(hyper_states, &nq_w, Some(hidden), 1e-6);

        let inv_sqrt_d = 1.0 / (hidden as f32).sqrt();
        let mut gated_value = vec![0.0f32; hc_hidden];
        for c in 0..hc_count {
            let mut dot = 0.0f32;
            for i in 0..hidden {
                dot += key_normed[c * hidden + i] * query_normed[c * hidden + i];
            }
            let g0 = dot * inv_sqrt_d;
            let g1 = g0.abs().max(1e-6).sqrt() * g0.signum();
            let sg = sigmoid(g1);
            for i in 0..hidden {
                gated_value[c * hidden + i] = sg * value[i];
            }
        }

        let nc_w = self.read_tensor_f32(&format!("{p}.norm_conv.weight"))?;
        let gated_normed = rmsnorm_1p(&gated_value, &nc_w, Some(hidden), 1e-6);

        // 3) Dilated depthwise conv1d (kernel=4, dilation=3 -> state_len=9)
        let conv_w = self.read_tensor_f32(&format!("{p}.conv1d.weight"))?; // [8192, 1, 4]
        let mut conv_out = vec![0.0f32; hc_hidden];
        for ch in 0..hc_hidden {
            let s0 = self.ple_conv_state[0 * hc_hidden + ch]; // t-9
            let s1 = self.ple_conv_state[3 * hc_hidden + ch]; // t-6
            let s2 = self.ple_conv_state[6 * hc_hidden + ch]; // t-3
            let s3 = gated_normed[ch];                        // t
            let acc = s0 * conv_w[ch * 4 + 0]
                    + s1 * conv_w[ch * 4 + 1]
                    + s2 * conv_w[ch * 4 + 2]
                    + s3 * conv_w[ch * 4 + 3];
            conv_out[ch] = gated_value[ch] + silu(acc);
        }
        // Shift ple_conv_state left by 1 step
        self.ple_conv_state.copy_within(hc_hidden..9 * hc_hidden, 0);
        self.ple_conv_state[8 * hc_hidden..9 * hc_hidden].copy_from_slice(&gated_normed);

        Ok(conv_out)
    }

    /// Qwen4ExpTextGatedDeltaNet (30 linear_attention layers)
    fn linear_attn_step(&mut self, layer_idx: usize, x: &[f32]) -> Result<Vec<f32>, String> {
        let p = format!("model.language_model.layers.{layer_idx}.linear_attn");
        let num_k_heads = 16usize;
        let num_v_heads = 32usize;
        let head_k_dim = 128usize;
        let head_v_dim = 128usize;
        let key_dim = num_k_heads * head_k_dim;   // 2048
        let value_dim = num_v_heads * head_v_dim; // 4096
        let conv_dim = key_dim * 2 + value_dim;   // 8192
        let kernel = 4usize;

        if self.linear_conv_state[layer_idx].is_empty() {
            self.linear_conv_state[layer_idx] = vec![0.0f32; (kernel - 1) * conv_dim];
            self.linear_ssm_state[layer_idx] = vec![0.0f32; num_v_heads * head_k_dim * head_v_dim];
        }

        let mut projs = self.gpu_q8_matvec_batch(
            x,
            &[
                &format!("{p}.in_proj_qkv.weight"),
                &format!("{p}.in_proj_z.weight"),
                &format!("{p}.in_proj_b.weight"),
                &format!("{p}.in_proj_a.weight"),
            ],
        )?;
        let a = projs.pop().unwrap();
        let b = projs.pop().unwrap();
        let z = projs.pop().unwrap();
        let qkv_raw = projs.pop().unwrap();

        // Causal depthwise conv1d + silu
        let conv_w = self.read_tensor_f32(&format!("{p}.conv1d.weight"))?;
        let mut qkv = vec![0.0f32; conv_dim];
        {
            let cs = &mut self.linear_conv_state[layer_idx];
            for ch in 0..conv_dim {
                let s0 = cs[0 * conv_dim + ch];
                let s1 = cs[1 * conv_dim + ch];
                let s2 = cs[2 * conv_dim + ch];
                let s3 = qkv_raw[ch];
                let acc = s0 * conv_w[ch * 4 + 0]
                        + s1 * conv_w[ch * 4 + 1]
                        + s2 * conv_w[ch * 4 + 2]
                        + s3 * conv_w[ch * 4 + 3];
                qkv[ch] = silu(acc);
            }
            cs.copy_within(conv_dim..3 * conv_dim, 0);
            cs[2 * conv_dim..3 * conv_dim].copy_from_slice(&qkv_raw);
        }

        let a_log = self.read_tensor_f32(&format!("{p}.A_log"))?;
        let dt_bias = self.read_tensor_f32(&format!("{p}.dt_bias"))?;

        let mut core_out = vec![0.0f32; value_dim];
        let inv_sqrt_k = 1.0 / (head_k_dim as f32).sqrt();
        let ssm = &mut self.linear_ssm_state[layer_idx];

        for vh in 0..num_v_heads {
            let kh = vh / 2; // repeat_interleave(2)
            let mut q_h = qkv[kh * head_k_dim..(kh + 1) * head_k_dim].to_vec();
            let mut k_h = qkv[key_dim + kh * head_k_dim..key_dim + (kh + 1) * head_k_dim].to_vec();
            let v_h = &qkv[2 * key_dim + vh * head_v_dim..2 * key_dim + (vh + 1) * head_v_dim];

            l2norm_inplace(&mut q_h, 1e-6);
            l2norm_inplace(&mut k_h, 1e-6);
            for v in &mut q_h { *v *= inv_sqrt_k; }

            let beta_t = sigmoid(b[vh]);
            let g_t = -a_log[vh].exp() * softplus(a[vh] + dt_bias[vh]);
            let decay_t = g_t.exp();

            let state_off = vh * head_k_dim * head_v_dim;
            let state = &mut ssm[state_off..state_off + head_k_dim * head_v_dim];

            // 1) Decay + kv_mem = sum_k(state[k, v] * k_h[k])
            let mut kv_mem = vec![0.0f32; head_v_dim];
            for k in 0..head_k_dim {
                let kk = k_h[k];
                let row = &mut state[k * head_v_dim..(k + 1) * head_v_dim];
                for v in 0..head_v_dim {
                    row[v] *= decay_t;
                    kv_mem[v] += row[v] * kk;
                }
            }
            // 2) Update state + compute core_out
            let out_h = &mut core_out[vh * head_v_dim..(vh + 1) * head_v_dim];
            for k in 0..head_k_dim {
                let kk = k_h[k];
                let qk = q_h[k];
                let row = &mut state[k * head_v_dim..(k + 1) * head_v_dim];
                for v in 0..head_v_dim {
                    let delta = (v_h[v] - kv_mem[v]) * beta_t;
                    row[v] += kk * delta;
                    out_h[v] += row[v] * qk;
                }
            }
        }

        let norm_w = self.read_tensor_f32(&format!("{p}.norm.weight"))?;
        let normed = rmsnorm_gated(&core_out, &z, &norm_w, head_v_dim, 1e-6);
        self.linear(&format!("{p}.out_proj.weight"), &normed)
    }

    /// Qwen4ExpTextAttention (10 full_attention layers: GQA 16Q/2KV, head_dim=256, partial RoPE=0.25)
    fn full_attn_step(&mut self, layer_idx: usize, pos: usize, x: &[f32]) -> Result<Vec<f32>, String> {
        let p = format!("model.language_model.layers.{layer_idx}.self_attn");
        let n_q_heads = 16usize;
        let n_kv_heads = 2usize;
        let head_dim = 256usize;
        let rotary_dim = 64usize; // 256 * 0.25
        let rope_theta = 10_000_000.0f64;

        let mut qkv_projs = self.gpu_q8_matvec_batch(
            x,
            &[
                &format!("{p}.q_proj.weight"),
                &format!("{p}.k_proj.weight"),
                &format!("{p}.v_proj.weight"),
            ],
        )?;
        let v_raw = qkv_projs.pop().unwrap();
        let k_raw = qkv_projs.pop().unwrap();
        let q_gate = qkv_projs.pop().unwrap();

        let q_norm_w = self.read_tensor_f32(&format!("{p}.q_norm.weight"))?;
        let k_norm_w = self.read_tensor_f32(&format!("{p}.k_norm.weight"))?;

        // q_proj outputs [n_q_heads, head_dim * 2] -> chunk(2) per head
        let mut q = vec![0.0f32; n_q_heads * head_dim];
        let mut gate = vec![0.0f32; n_q_heads * head_dim];
        for h in 0..n_q_heads {
            let src = &q_gate[h * head_dim * 2..(h + 1) * head_dim * 2];
            let q_h = rmsnorm_1p(&src[..head_dim], &q_norm_w, None, 1e-6);
            q[h * head_dim..(h + 1) * head_dim].copy_from_slice(&q_h);
            gate[h * head_dim..(h + 1) * head_dim].copy_from_slice(&src[head_dim..]);
        }

        let mut k = vec![0.0f32; n_kv_heads * head_dim];
        for h in 0..n_kv_heads {
            let k_h = rmsnorm_1p(&k_raw[h * head_dim..(h + 1) * head_dim], &k_norm_w, None, 1e-6);
            k[h * head_dim..(h + 1) * head_dim].copy_from_slice(&k_h);
        }

        // Partial RoPE (rotary_dim = 64, half = 32)
        let half_r = rotary_dim / 2;
        for i in 0..half_r {
            let inv_freq = 1.0 / rope_theta.powf((2 * i) as f64 / (rotary_dim as f64));
            let angle = (pos as f64) * inv_freq;
            let cos_a = angle.cos() as f32;
            let sin_a = angle.sin() as f32;
            for h in 0..n_q_heads {
                let off = h * head_dim;
                let x0 = q[off + i];
                let x1 = q[off + i + half_r];
                q[off + i] = x0 * cos_a - x1 * sin_a;
                q[off + i + half_r] = x1 * cos_a + x0 * sin_a;
            }
            for h in 0..n_kv_heads {
                let off = h * head_dim;
                let x0 = k[off + i];
                let x1 = k[off + i + half_r];
                k[off + i] = x0 * cos_a - x1 * sin_a;
                k[off + i + half_r] = x1 * cos_a + x0 * sin_a;
            }
        }

        // Append to KV cache
        self.kv_k[layer_idx].extend_from_slice(&k);
        self.kv_v[layer_idx].extend_from_slice(&v_raw);
        let seq_len = self.kv_k[layer_idx].len() / (n_kv_heads * head_dim);

        let scaling = 1.0 / (head_dim as f32).sqrt();
        let kv_groups = n_q_heads / n_kv_heads; // 8
        let mut attn_out = vec![0.0f32; n_q_heads * head_dim];

        for qh in 0..n_q_heads {
            let kvh = qh / kv_groups;
            let q_vec = &q[qh * head_dim..(qh + 1) * head_dim];
            let mut scores = vec![0.0f32; seq_len];
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..seq_len {
                let k_off = (t * n_kv_heads + kvh) * head_dim;
                let k_vec = &self.kv_k[layer_idx][k_off..k_off + head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim { dot += q_vec[d] * k_vec[d]; }
                let s = dot * scaling;
                scores[t] = s;
                if s > max_s { max_s = s; }
            }
            let mut sum_exp = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum_exp += *s;
            }
            let inv_sum = 1.0 / sum_exp.max(1e-12);
            let out_h = &mut attn_out[qh * head_dim..(qh + 1) * head_dim];
            for t in 0..seq_len {
                let w = scores[t] * inv_sum;
                let v_off = (t * n_kv_heads + kvh) * head_dim;
                let v_vec = &self.kv_v[layer_idx][v_off..v_off + head_dim];
                for d in 0..head_dim {
                    out_h[d] += w * v_vec[d];
                }
            }
        }

        for i in 0..attn_out.len() {
            attn_out[i] *= sigmoid(gate[i]);
        }
        self.linear(&format!("{p}.o_proj.weight"), &attn_out)
    }

    /// Qwen4ExpTextSparseMoeBlock: Top-8 routing + batched E8 experts + shared_expert * sigmoid(shared_expert_gate)
    fn moe_step(
        &mut self,
        layer_idx: usize,
        x: &[f32],
        calib: &mut Option<&mut AwqCalibCollector>,
    ) -> Result<Vec<f32>, String> {
        let p = format!("model.language_model.layers.{layer_idx}.mlp");
        let hidden = x.len();

        // 1) Shared expert (gate_proj + up_proj batched in 1 GPU submit)
        let mut sh_projs = self.gpu_q8_matvec_batch(
            x,
            &[
                &format!("{p}.shared_expert.gate_proj.weight"),
                &format!("{p}.shared_expert.up_proj.weight"),
            ],
        )?;
        let sh_up = sh_projs.pop().unwrap();
        let sh_gate = sh_projs.pop().unwrap();
        let mut sh_act = vec![0.0f32; sh_gate.len()];
        for i in 0..sh_act.len() {
            sh_act[i] = silu(sh_gate[i]) * sh_up[i];
        }
        let mut sh_out = self.linear(&format!("{p}.shared_expert.down_proj.weight"), &sh_act)?;
        let sh_g_logit = self.linear(&format!("{p}.shared_expert_gate.weight"), x)?;
        let sh_g = sigmoid(sh_g_logit[0]);
        for v in &mut sh_out { *v *= sh_g; }

        // 2) Top-8 Router
        let router_logits = self.linear(&format!("{p}.gate.weight"), x)?;
        let max_l = router_logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<(usize, f32)> = router_logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (i, (l - max_l).exp()))
            .collect();
        let sum_p: f32 = probs.iter().map(|(_, p)| *p).sum();
        for (_, pr) in &mut probs { *pr /= sum_p.max(1e-12); }
        probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        probs.truncate(8);
        let top_sum: f32 = probs.iter().map(|(_, p)| *p).sum::<f32>().max(1e-12);
        for (_, pr) in &mut probs { *pr /= top_sum; }

        let gate_up_name = format!("{p}.experts.gate_up_proj");
        let down_name = format!("{p}.experts.down_proj");

        if let Some(c) = calib.as_deref_mut() {
            c.record(&gate_up_name, x);
        }

        let exp_indices: Vec<usize> = probs.iter().map(|&(idx, _)| idx).collect();
        let gu_list = self.gpu_e8_experts_batch(&gate_up_name, &exp_indices, &[x], true, 0.60)?;

        let mut acts = Vec::with_capacity(8);
        for gu in &gu_list {
            let half_n = gu.len() / 2;
            let mut act = vec![0.0f32; half_n];
            for i in 0..half_n {
                act[i] = silu(gu[i]) * gu[i + half_n];
            }
            if let Some(c) = calib.as_deref_mut() {
                c.record(&down_name, &act);
            }
            acts.push(act);
        }
        let act_refs: Vec<&[f32]> = acts.iter().map(|v| v.as_slice()).collect();
        let down_list = self.gpu_e8_experts_batch(&down_name, &exp_indices, &act_refs, false, 0.60)?;

        let mut moe_out = sh_out;
        for (k, &(_, weight)) in probs.iter().enumerate() {
            for i in 0..hidden {
                moe_out[i] += weight * down_list[k][i];
            }
        }
        Ok(moe_out)
    }

    /// Optional Multi-Token Prediction (MTP) speculative draft head (active when --include-mtp weights are present).
    pub fn has_mtp(&self) -> bool {
        self.model.index.tensors.contains_key("mtp.fc_hidden.weight")
    }

    pub fn mtp_draft_token(&mut self, token_id: usize, last_hidden: &[f32], pos: usize) -> Result<Option<usize>, String> {
        if !self.has_mtp() {
            return Ok(None);
        }
        let emb = self.embed_token(token_id)?;
        let ne_w = self.read_tensor_f32("mtp.pre_fc_norm_embedding.weight")?;
        let nh_w = self.read_tensor_f32("mtp.pre_fc_norm_hidden.weight")?;
        let ne = rmsnorm_1p(&emb, &ne_w, None, 1e-6);
        let nh = rmsnorm_1p(last_hidden, &nh_w, None, 1e-6);
        let mut h_mtp = self.linear("mtp.fc_embedding.weight", &ne)?;
        let h_hid = self.linear("mtp.fc_hidden.weight", &nh)?;
        for (a, b) in h_mtp.iter_mut().zip(h_hid.iter()) { *a += *b; }

        let hc_count = 4usize;
        let hidden = 2048usize;
        let mut hyper_states = Vec::with_capacity(hc_count * hidden);
        for _ in 0..hc_count { hyper_states.extend_from_slice(&h_mtp); }

        let (attn_in, inj_opt) = self.gated_residual("mtp.layers.0.attn_hyper_connection", &hyper_states, true)?;
        let inj = inj_opt.unwrap();
        let attn_out = self.full_attn_step(39, pos, &attn_in)?;
        for c in 0..hc_count {
            for i in 0..hidden { hyper_states[c * hidden + i] += attn_out[i] * inj[c]; }
        }
        let (final_h, _) = self.gated_residual("mtp.hyper_connection_mixer", &hyper_states, false)?;
        let logits = self.gpu_q8_matvec("lm_head.weight", &final_h)?;
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v { best_v = v; best_i = i; }
        }
        Ok(Some(best_i))
    }

    /// Full 40-layer Qwen4-35B-A3B forward pass for 1 token, with optional AWQ calibration collection.
    pub fn forward_token(
        &mut self,
        token_id: usize,
        pos: usize,
        mut calib: Option<&mut AwqCalibCollector>,
    ) -> Result<Vec<f32>, String> {
        let emb = self.embed_token(token_id)?;
        let hc_count = 4usize;
        let hidden = 2048usize;
        // hidden_states = inputs_embeds.repeat(1, 1, hc_count)
        let mut hyper_states = Vec::with_capacity(hc_count * hidden);
        for _ in 0..hc_count {
            hyper_states.extend_from_slice(&emb);
        }

        for l in 0..40usize {
            // PLE on layer 1 (ple_layer_ids = [2] -> layer_idx + 1 == 2)
            if l == 1 && self.model.engram_mmap.is_some() {
                let ple_out = self.ple_layer_1(&hyper_states, token_id)?;
                for (h, p) in hyper_states.iter_mut().zip(ple_out.iter()) {
                    *h += *p;
                }
            }

            // 1) Attention block with hyper-connection
            let (attn_in, inj_opt) = self.gated_residual(
                &format!("model.language_model.layers.{l}.attn_hyper_connection"),
                &hyper_states,
                true,
            )?;
            if l == 0 && attn_in.iter().any(|v| !v.is_finite()) {
                return Err(format!("NaN/Inf in layer 0 attn_in: {:?}", &attn_in[..4]));
            }
            let inj = inj_opt.unwrap();
            let is_linear = (l % 4) != 3; // full_attention_interval = 4 -> layers 3, 7, ..., 39 are full_attn
            let attn_out = if is_linear {
                self.linear_attn_step(l, &attn_in)?
            } else {
                self.full_attn_step(l, pos, &attn_in)?
            };
            if l == 0 && attn_out.iter().any(|v| !v.is_finite()) {
                return Err(format!("NaN/Inf in layer 0 attn_out: {:?}", &attn_out[..4]));
            }
            for c in 0..hc_count {
                let w = inj[c];
                for i in 0..hidden {
                    hyper_states[c * hidden + i] += attn_out[i] * w;
                }
            }

            // 2) MoE block with hyper-connection
            let (mlp_in, inj_opt2) = self.gated_residual(
                &format!("model.language_model.layers.{l}.mlp_hyper_connection"),
                &hyper_states,
                true,
            )?;
            let inj2 = inj_opt2.unwrap();
            let mlp_out = self.moe_step(l, &mlp_in, &mut calib)?;
            for c in 0..hc_count {
                let w = inj2[c];
                for i in 0..hidden {
                    hyper_states[c * hidden + i] += mlp_out[i] * w;
                }
            }
        }

        // Final hyper_connection_mixer (use_combine = false) -> [2048]
        let (final_hidden, _) = self.gated_residual(
            "model.language_model.hyper_connection_mixer",
            &hyper_states,
            false,
        )?;
        self.gpu_q8_matvec("lm_head.weight", &final_hidden)
    }
}
