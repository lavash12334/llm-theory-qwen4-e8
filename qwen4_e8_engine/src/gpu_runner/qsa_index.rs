//! Compact text QSA index; main KV payload is not used by these kernels.

pub(super) mod hot;
pub(super) mod resident;
#[cfg(test)]
mod tests;

#[cfg(test)]
use super::MAX_BATCH;
use super::{OPS_STRIDE, QSA_PREFILL_BATCH};
use crate::loader::{create_buffer, GpuAllocError};
use bytemuck::{bytes_of, Pod, Zeroable};
use std::mem::size_of;
use std::num::NonZeroU64;
use wgpu::BufferUsages as Usage;

const SHADER: &str = include_str!("../shaders/gpu_qsa_index.wgsl");
const ENTRIES: [&str; 5] = ["qsa_stage_raw", "qsa_prepare", "qsa_score", "qsa_sort_tiles", "qsa_merge_top"];
const DIM: usize = 128;
const HEADS: usize = 4;
pub(super) const GROUP: usize = 4;
const RING: usize = GROUP - 1 + QSA_PREFILL_BATCH;
const KEY_WORDS: usize = DIM / 4 + DIM / 64;
const SCORE_TILE: usize = 8;
const SORT_TILE: usize = 1024;
pub(super) const TOP: usize = 512;
const INVALID: u32 = u32::MAX;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct IndexOp {
    pos: u32,
    projection: u32,
    q_norm: u32,
    k_norm: u32,
    ring_base: u32,
    key_base: u32,
    score_stride: u32,
    list_stride: u32,
    lists: u32,
    src: u32,
    dst: u32,
    pad: u32,
}

pub(super) struct Index {
    max_seq: usize,
    layers: usize,
    groups: usize,
    half_words: usize,
    #[cfg(test)]
    keys: wgpu::Buffer,
    pub(super) key_bytes: usize,
    pub(super) allocated_bytes: usize,
    candidates: wgpu::Buffer,
    ops: wgpu::Buffer,
    ops_layer_stride: u32,
    bindings: wgpu::BindGroup,
    pipelines: [wgpu::ComputePipeline; ENTRIES.len()],
}

pub(super) struct Staged {
    batch: u32,
    groups: usize,
    tiles: usize,
    list_stride: usize,
    selection_base: usize,
    op_offset: u32,
}

impl Staged {
    pub(super) fn selection_layout(&self) -> (u32, u32) { (self.selection_base as u32, self.list_stride as u32) }
}

impl Index {
    pub(super) fn new(device: &wgpu::Device, state: &wgpu::Buffer, norms: &wgpu::Buffer, max_seq: usize, layers: usize) -> Result<Self, GpuAllocError> {
        assert!(max_seq >= GROUP && layers > 0);
        let groups = max_seq / GROUP;
        let tiles = groups.div_ceil(SORT_TILE);
        let half_words = QSA_PREFILL_BATCH * tiles * TOP;
        let buffer = |label, words, usage| create_buffer(device, label, (words * 4usize) as u64, usage);
        let ring = buffer("QSA raw ring", layers * RING * DIM, Usage::STORAGE)?;
        let key_words = layers * groups * KEY_WORDS;
        let keys = buffer("QSA keys", key_words, Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST)?;
        let scores = buffer("QSA scores", QSA_PREFILL_BATCH * groups, Usage::STORAGE)?;
        let candidates = buffer("QSA candidates ping-pong", 2 * half_words, Usage::STORAGE | Usage::COPY_SRC)?;
        // Several prefix layers can share a submission without overwriting
        // each other's dynamic uniforms before it reaches the queue.
        let ops_layer_stride = (1 + tiles.next_power_of_two().ilog2()) * OPS_STRIDE as u32;
        let ops = buffer("QSA ops", layers * ops_layer_stride as usize / 4, Usage::UNIFORM | Usage::COPY_DST)?;
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("QSA index"), entries: &std::array::from_fn::<_, 7, _>(|i| wgpu::BindGroupLayoutEntry {
                binding: i as u32, visibility: wgpu::ShaderStages::COMPUTE, count: None,
                ty: wgpu::BindingType::Buffer {
                    ty: if i == 6 { wgpu::BufferBindingType::Uniform } else { wgpu::BufferBindingType::Storage { read_only: i == 1 } },
                    has_dynamic_offset: i == 6,
                    min_binding_size: if i == 6 { NonZeroU64::new(OPS_STRIDE) } else { None },
                },
            }),
        });
        let buffers = [state, norms, &ring, &keys, &scores, &candidates, &ops];
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("QSA index"), layout: &bgl,
            entries: &std::array::from_fn::<_, 7, _>(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: if i == 6 {
                    wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &ops, offset: 0, size: NonZeroU64::new(OPS_STRIDE) })
                } else { buffers[i].as_entire_binding() },
            }),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("QSA index"), bind_group_layouts: &[&bgl], push_constant_ranges: &[],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("QSA index"), source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipelines = ENTRIES.map(|entry| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry), layout: Some(&layout), module: &module, entry_point: Some(entry),
            compilation_options: Default::default(), cache: None,
        }));
        let allocated_bytes = [&ring, &keys, &scores, &candidates, &ops].iter().map(|buf| buf.size() as usize).sum();
        Ok(Self { max_seq, layers, groups, half_words, #[cfg(test)] keys, key_bytes: key_words * 4, allocated_bytes,
            candidates, ops, ops_layer_stride, bindings, pipelines })
    }

    pub(super) fn stage(&self, queue: &wgpu::Queue, layer: usize, pos: usize, batch: usize,
             projection: u32, norms: [u32; 2]) -> Staged {
        assert!(layer < self.layers && (1..=QSA_PREFILL_BATCH).contains(&batch) && pos + batch <= self.max_seq);
        let groups = (pos + batch) / GROUP;
        let tiles = groups.div_ceil(SORT_TILE).max(1);
        let list_stride = tiles * TOP;
        let mut op = IndexOp {
            pos: pos as u32, projection, q_norm: norms[0], k_norm: norms[1],
            ring_base: (layer * RING * DIM) as u32, key_base: (layer * self.groups * KEY_WORDS) as u32,
            score_stride: self.groups as u32, list_stride: list_stride as u32,
            lists: tiles as u32, src: 0, dst: 0, pad: 0,
        };
        let op_offset = layer as u32 * self.ops_layer_stride;
        if tiles == 1 {
            queue.write_buffer(&self.ops, u64::from(op_offset), bytes_of(&op));
        } else {
            let mut data = vec![0u8; (1 + tiles.next_power_of_two().ilog2() as usize) * OPS_STRIDE as usize];
            data[..size_of::<IndexOp>()].copy_from_slice(bytes_of(&op));
            for slot in data.chunks_exact_mut(OPS_STRIDE as usize).skip(1) {
                op.src = op.dst;
                op.dst ^= self.half_words as u32;
                slot[..size_of::<IndexOp>()].copy_from_slice(bytes_of(&op));
                op.lists = op.lists.div_ceil(2);
            }
            queue.write_buffer(&self.ops, u64::from(op_offset), &data);
        }
        let selection_base = op.dst as usize;
        Staged { batch: batch as u32, groups, tiles, list_stride, selection_base, op_offset }
    }

    pub(super) fn prepare(&self, pass: &mut wgpu::ComputePass, staged: &Staged) {
        pass.set_pipeline(&self.pipelines[0]);
        pass.set_bind_group(0, &self.bindings, &[staged.op_offset]);
        pass.dispatch_workgroups(1, staged.batch, 1);
        pass.set_pipeline(&self.pipelines[1]);
        pass.dispatch_workgroups((HEADS + 1) as u32, staged.batch, 1);
    }

    pub(super) fn score(&self, pass: &mut wgpu::ComputePass, staged: &Staged) {
        if staged.groups == 0 { return; }
        pass.set_pipeline(&self.pipelines[2]);
        pass.set_bind_group(0, &self.bindings, &[staged.op_offset]);
        pass.dispatch_workgroups(staged.groups.div_ceil(SCORE_TILE) as u32, staged.batch, 1);
    }

    pub(super) fn select(&self, pass: &mut wgpu::ComputePass, staged: &Staged) {
        pass.set_pipeline(&self.pipelines[3]);
        pass.set_bind_group(0, &self.bindings, &[staged.op_offset]);
        pass.dispatch_workgroups(staged.tiles as u32, staged.batch, 1);
        if staged.tiles <= 1 { return; }
        pass.set_pipeline(&self.pipelines[4]);
        let mut tiles = staged.tiles;
        let mut slot = 1;
        while tiles > 1 {
            pass.set_bind_group(0, &self.bindings, &[staged.op_offset + slot * OPS_STRIDE as u32]);
            tiles = tiles.div_ceil(2);
            pass.dispatch_workgroups(tiles as u32, staged.batch, 1);
            slot += 1;
        }
    }

    pub(super) fn candidates(&self) -> &wgpu::Buffer { &self.candidates }

    pub(super) fn copy_selected(&self, enc: &mut wgpu::CommandEncoder, staged: &Staged, dst: &wgpu::Buffer) {
        if staged.tiles == 1 {
            enc.copy_buffer_to_buffer(&self.candidates, 0, dst, 0, (staged.batch as usize * TOP * 4) as u64);
            return;
        }
        for b in 0..staged.batch as usize {
            enc.copy_buffer_to_buffer(&self.candidates, ((staged.selection_base + b * staged.list_stride) * 4) as u64,
                dst, (b * TOP * 4) as u64, (TOP * 4) as u64);
        }
    }
}

/// The selection buffer is score-ranked. Logical row order is stable for
/// attention accumulation, and the incomplete causal tail bypasses ranking.
pub(super) fn selected_rows(picks: &[u32], visible: usize) -> Result<Vec<usize>, &'static str> {
    let groups = visible / GROUP;
    let count = groups.min(TOP);
    if picks.len() != TOP || picks[count..].iter().any(|&g| g != INVALID) {
        return Err("Invalid QSA selection padding");
    }
    let mut picks: Vec<_> = picks[..count].iter().map(|&g| g as usize).collect();
    picks.sort_unstable();
    if picks.iter().any(|&g| g >= groups) || picks.windows(2).any(|v| v[0] == v[1]) {
        return Err("Noncausal or duplicate QSA selection");
    }
    Ok(picks.into_iter().flat_map(|g| g * GROUP..(g + 1) * GROUP).chain(groups * GROUP..visible).collect())
} 
