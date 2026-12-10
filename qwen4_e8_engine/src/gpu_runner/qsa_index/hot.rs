#[cfg(test)]
use super::super::paged_kv::PAGE_TOKENS;
use super::super::paged_kv::ROW_BYTES;
use crate::loader::{create_buffer, GpuAllocError};
use super::{GROUP, QSA_PREFILL_BATCH, TOP};
#[cfg(test)]
use super::{INVALID, MAX_BATCH};
use std::collections::HashMap;
use wgpu::BufferUsages as Usage;

pub(super) const SHADER: &str = include_str!("../../shaders/gpu_qsa_gather.wgsl");
pub(super) const ENTRY: &str = "qsa_scatter_misses";
pub(super) const ROW_WORDS: usize = ROW_BYTES / 4;
pub(in crate::gpu_runner) const LANE_ROWS: usize = GROUP * TOP + GROUP - 1;
pub(in crate::gpu_runner) const MAP_WORDS: usize = 1 + LANE_ROWS;
pub(in crate::gpu_runner) const RECORD_BYTES: usize = 4 + ROW_BYTES;
#[cfg(test)]
pub(super) const RECENT_ROWS: usize = PAGE_TOKENS - 1 + MAX_BATCH;

pub(in crate::gpu_runner) struct SlotTable {
    rows: Vec<Option<usize>>,
    by_row: HashMap<usize, u32>,
    cursor: usize,
}

impl SlotTable {
    pub(in crate::gpu_runner) fn new(capacity: usize) -> Self {
        assert!(capacity > 0);
        Self { rows: vec![None; capacity], by_row: HashMap::with_capacity(capacity), cursor: 0 }
    }

    pub(in crate::gpu_runner) fn invalidate(&mut self, row: usize) {
        if let Some(slot) = self.by_row.remove(&row) { self.rows[slot as usize] = None; }
    }

    pub(in crate::gpu_runner) fn clear(&mut self) {
        self.rows.fill(None);
        self.by_row.clear();
        self.cursor = 0;
    }

    pub(in crate::gpu_runner) fn retain_rows(&mut self, mut keep: impl FnMut(usize) -> bool) {
        let rows = &mut self.rows;
        self.by_row.retain(|&key, slot| {
            if keep(key) { return true; }
            rows[*slot as usize] = None;
            false
        });
    }

    pub(in crate::gpu_runner) fn seed_prefix(&mut self, base: usize, len: usize) {
        assert!(self.by_row.is_empty() && len <= self.rows.len());
        for (slot, dst) in self.rows[..len].iter_mut().enumerate() {
            *dst = Some(base + slot);
            self.by_row.insert(base + slot, slot as u32);
        }
        self.cursor = len % self.rows.len();
    }

    pub(in crate::gpu_runner) fn slot(&self, row: usize) -> u32 { self.by_row[&row] }

    pub(in crate::gpu_runner) fn resident_rows(&self) -> impl Iterator<Item = usize> + '_ {
        self.rows.iter().copied().flatten()
    }

    // All selected rows are pinned until attention completes. Using sorted,
    // unique keys makes the victim check independent of the size of cold RAM.
    pub(in crate::gpu_runner) fn pin(&mut self, rows: &[usize]) -> (Vec<(usize, u32)>, usize) {
        assert!(rows.len() <= self.rows.len() && rows.windows(2).all(|w| w[0] < w[1]));
        let mut misses = Vec::new();
        let mut evicted = 0;
        for &row in rows {
            if self.by_row.contains_key(&row) { continue; }
            while self.rows[self.cursor].is_some_and(|r| rows.binary_search(&r).is_ok()) {
                self.cursor = (self.cursor + 1) % self.rows.len();
            }
            let slot = self.cursor;
            self.cursor = (slot + 1) % self.rows.len();
            if let Some(old) = self.rows[slot].replace(row) {
                assert_eq!(self.by_row.remove(&old), Some(slot as u32));
                evicted += 1;
            }
            self.by_row.insert(row, slot as u32);
            misses.push((row, slot as u32));
        }
        (misses, evicted)
    }
}

#[cfg(test)]
pub(super) struct Slots {
    table: SlotTable,
    sealed_end: usize,
}

#[cfg(test)]
pub(super) struct Plan {
    pub(super) misses: Vec<(usize, u32)>, // (logical row, physical slot), one record per unique miss
    pub(super) lane_map: Vec<u32>, // Fixed pitch: [count, sorted logical rows' physical slots, padding]
    pub(super) unique_cold: usize,
    pub(super) cold_references: usize,
    pub(super) evicted: usize,
}

#[cfg(test)]
impl Slots {
    pub(super) fn new(capacity: usize) -> Self {
        Self { table: SlotTable::new(capacity), sealed_end: 0 }
    }

    // The caller owns a separate, contiguous region for the open page and
    // tentative rows, starting at `capacity`. Only sealed rows can be cached
    // here: they cannot be rolled back or changed until request reset.
    pub(super) fn plan(&mut self, lanes: &[Vec<usize>], pos: usize, sealed_end: usize) -> Result<Plan, &'static str> {
        if lanes.is_empty() || lanes.len() > MAX_BATCH || sealed_end < self.sealed_end
            || sealed_end > pos || sealed_end % PAGE_TOKENS != 0 || pos + lanes.len() - sealed_end > RECENT_ROWS {
            return Err("Invalid sealed/open KV span");
        }
        let mut cold = Vec::new();
        for (b, rows) in lanes.iter().enumerate() {
            if rows.is_empty() || rows.len() > LANE_ROWS || rows[rows.len() - 1] > pos + b
                || rows.windows(2).any(|w| w[0] >= w[1]) {
                return Err("Noncausal or duplicate selected row");
            }
            cold.extend_from_slice(&rows[..rows.partition_point(|&row| row < sealed_end)]);
        }
        let cold_references = cold.len();
        cold.sort_unstable();
        cold.dedup();
        let recent_base = self.table.rows.len();
        if cold.len() > recent_base { return Err("Selected cold union exceeds hot-slot capacity"); }

        self.sealed_end = sealed_end;
        let (misses, evicted) = self.table.pin(&cold);
        let mut lane_map = vec![INVALID; lanes.len() * MAP_WORDS];
        for (b, rows) in lanes.iter().enumerate() {
            let map = &mut lane_map[b * MAP_WORDS..];
            map[0] = rows.len() as u32;
            for (slot, &row) in map[1..].iter_mut().zip(rows) {
                *slot = if row < sealed_end { self.table.slot(row) } else { (recent_base + row - sealed_end) as u32 };
            }
        }
        Ok(Plan { misses, lane_map, unique_cold: cold.len(), cold_references, evicted })
    }
}

pub(in crate::gpu_runner) struct GpuSlots {
    pub(in crate::gpu_runner) rows: wgpu::Buffer,
    pub(in crate::gpu_runner) lane_map: wgpu::Buffer,
    pub(in crate::gpu_runner) upload: wgpu::Buffer,
    pipeline: wgpu::ComputePipeline,
    bindings: wgpu::BindGroup,
    #[cfg(test)]
    staging: Vec<u32>,
}

impl GpuSlots {
    #[cfg(test)]
    pub(super) fn new(device: &wgpu::Device, capacity: usize) -> Self {
        Self::allocate(device, capacity, RECENT_ROWS).unwrap()
    }

    pub(in crate::gpu_runner) fn allocate(device: &wgpu::Device, capacity: usize, extra_rows: usize) -> Result<Self, GpuAllocError> {
        let buffer = |label, words, usage| create_buffer(device, label, (words * 4usize) as u64, usage);
        let rows = buffer("QSA active KV pool", (capacity + extra_rows) * ROW_WORDS,
            Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST)?;
        let lane_map = buffer("QSA selected slot list", QSA_PREFILL_BATCH * MAP_WORDS, Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST)?;
        // Cold fallback dispatches still pin at most one LANE_ROWS-sized
        // union, regardless of the size of a dedicated resident pool.
        let upload_words = capacity.min(LANE_ROWS) * (1 + ROW_WORDS);
        let upload = buffer("QSA miss upload", upload_words, Usage::STORAGE | Usage::COPY_DST)?;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("QSA scatter"), source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(ENTRY), layout: None, module: &module, entry_point: Some(ENTRY), cache: None,
            compilation_options: Default::default(),
        });
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("QSA scatter"), layout: &pipeline.get_bind_group_layout(0), entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: upload.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: rows.as_entire_binding() },
            ],
        });
        Ok(Self { rows, lane_map, upload, pipeline, bindings, #[cfg(test)] staging: Vec::with_capacity(upload_words) })
    }

    #[cfg(test)]
    pub(super) fn pack(&mut self, cold: &[u32], plan: &Plan) -> usize {
        self.staging.clear();
        for &(row, slot) in &plan.misses {
            self.staging.push(slot);
            self.staging.extend_from_slice(&cold[row * ROW_WORDS..][..ROW_WORDS]);
        }
        self.staging.len() * 4
    }

    #[cfg(test)]
    pub(super) fn stage(&self, queue: &wgpu::Queue, plan: &Plan) {
        assert_eq!(plan.misses.len() * (ROW_WORDS + 1), self.staging.len());
        if !self.staging.is_empty() { queue.write_buffer(&self.upload, 0, bytemuck::cast_slice(&self.staging)); }
        queue.write_buffer(&self.lane_map, 0, bytemuck::cast_slice(&plan.lane_map));
    }

    #[cfg(test)]
    pub(super) fn scatter(&self, pass: &mut wgpu::ComputePass, plan: &Plan) {
        self.dispatch(pass, plan.misses.len());
    }

    pub(in crate::gpu_runner) fn dispatch(&self, pass: &mut wgpu::ComputePass, misses: usize) {
        if misses == 0 { return; }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);
        pass.dispatch_workgroups(misses as u32, 1, 1);
    }
}

#[test]
fn rewinding_shared_slots_keeps_only_authoritative_layer_rows() {
    let mut table = SlotTable::new(8);
    table.pin(&[1, 4, 50, 54, 100]);
    let kept = [table.slot(1), table.slot(50)];
    table.retain_rows(|key| key / 50 < 2 && key % 50 < 4);
    assert_eq!(table.resident_rows().collect::<Vec<_>>(), [1, 50]);
    assert_eq!([table.slot(1), table.slot(50)], kept);
    let (misses, _) = table.pin(&[1, 4, 50, 54]);
    assert_eq!(misses.into_iter().map(|(key, _)| key).collect::<Vec<_>>(), [4, 54]);
}

#[test]
fn pinned_union_keeps_hits_and_never_fetches_recent_or_tentative_rows() {
    let mut slots = Slots::new(4);
    let plan = slots.plan(&[vec![3, 4, 64, 65], vec![3, 62, 64, 66]], 65, 64).unwrap();
    assert_eq!(plan.misses, [(3, 0), (4, 1), (62, 2)]);
    assert_eq!((plan.unique_cold, plan.cold_references, plan.evicted), (3, 4, 0));
    assert_eq!(plan.lane_map[..5], [4, 0, 1, 4, 5]);
    assert_eq!(plan.lane_map[MAP_WORDS..][..5], [4, 0, 2, 4, 6]);
    // Roll back lane 1. Protect the hit in slot 0 while replacing slot 1.
    let replay = slots.plan(&[vec![3, 10, 64, 65], vec![3, 11, 65]], 65, 64).unwrap();
    assert_eq!(replay.misses, [(10, 3), (11, 1)]);
    assert_eq!(replay.evicted, 1);
    assert!(slots.plan(&[vec![66]], 65, 64).is_err());
    assert!(slots.plan(&[vec![0, 1, 2, 3, 4]], 65, 64).is_err());
    assert!(slots.plan(&[vec![3, 10, 11, 62, 65]], 65, 64).unwrap().misses.is_empty());
}

#[test]
fn dense_prefix_seeds_exact_physical_slots_and_excludes_tentative_rows() {
    let mut slots = SlotTable::new(4);
    slots.seed_prefix(100, 3);
    assert_eq!(slots.slot(102), 2);
    assert_eq!(slots.pin(&[100, 102, 103]), (vec![(103, 3)], 0));
    assert_eq!(slots.pin(&[101, 104]), (vec![(104, 0)], 1));
    slots.clear();
    assert_eq!(slots.pin(&[103]), (vec![(103, 0)], 0));
}
