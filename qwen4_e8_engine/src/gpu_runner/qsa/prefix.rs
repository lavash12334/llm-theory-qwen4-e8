use super::*;

#[derive(Clone, Copy)]
pub(super) struct PrefixBatch {
    first_layer: usize,
    pos: usize,
    batch: usize,
}

impl PrefixBatch {
    pub(super) fn kv_bytes(&self, layer_end: usize) -> usize { (layer_end - self.first_layer) * self.batch * ROW_BYTES }
}

impl Qsa {
    pub(super) fn prefix_batch(&self, first_layer: usize, pos: usize, batch: usize) -> Option<PrefixBatch> {
        (self.prefix_gqa.is_some() && !self.prefix_mapped[first_layer] && pos + batch <= self.hot_capacity)
            .then_some(PrefixBatch { first_layer, pos, batch })
    }

    // Keep rows in logical order so attention is either contiguous or can
    // build the selected slot list entirely on the GPU. Capture every layer's
    // new KV, including KV-only MTP updates, for one graph-end readback.
    pub(super) fn encode_prefix_layer(&mut self, queue: &wgpu::Queue, enc: &mut wgpu::CommandEncoder,
        prefix: PrefixBatch, layer: usize, qk_slot: u32, kv_only: bool)
    {
        debug_assert!(!self.prefix_mapped[layer]);
        let PrefixBatch { first_layer, pos, batch } = prefix;
        let index = self.index.stage(queue, layer, pos, batch, PROJECTION, self.layer_norms[layer]);
        let rows = (batch * ROW_BYTES) as u64;
        let slot_base = layer * self.hot_capacity;
        let select = !kv_only && (pos + batch) / GROUP > TOP;
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(self.qk_pipeline());
            pass.set_bind_group(0, &self.write_group, &[qk_slot * OPS_STRIDE as u32]);
            pass.dispatch_workgroups(if kv_only { 2 } else { 18 }, batch as u32, 1);
            self.index.prepare(&mut pass, &index);
            if select {
                self.index.score(&mut pass, &index);
                self.index.select(&mut pass, &index);
            }
        }
        enc.copy_buffer_to_buffer(&self.new_rows, 0, &self.hot.rows, ((slot_base + pos) * ROW_BYTES) as u64, rows);
        enc.copy_buffer_to_buffer(&self.new_rows, 0, &self.readback, (layer - first_layer) as u64 * rows, rows);
        if !kv_only {
            let (base, stride) = index.selection_layout();
            let op = LayerOp { p0: OFF_Q_ROT, p1: OFF_QKV_ACT, p2: slot_base as u32, p3: pos as u32,
                p4: OFF_ATTN_CORE, p5: base, p6: stride, p7: 0 };
            let offset = (layer as u64 + 1) * OPS_STRIDE;
            queue.write_buffer(&self.gqa_op, offset, bytemuck::bytes_of(&op));
            let pipeline = if select {
                self.resident_map.as_ref().unwrap().dispatch(&mut enc.begin_compute_pass(&Default::default()), offset as u32, batch as u32);
                self.traffic.scored_batches += 1;
                self.traffic.resident_scored_batches += 1;
                &self.gqa
            } else {
                self.traffic.selected_rows += pos + batch;
                self.traffic.hit_rows += pos;
                self.prefix_gqa.as_ref().unwrap()
            };
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.gqa_group, &[offset as u32]);
            pass.dispatch_workgroups(16, batch as u32, 1);
        }
        self.traffic.gpu_local_rows += batch;
    }

    pub(super) fn read_prefix(&mut self, device: &wgpu::Device, prefix: PrefixBatch, layer_end: usize, outputs: usize) -> Result<Vec<usize>, String> {
        let PrefixBatch { first_layer, pos, batch } = prefix;
        let row_bytes = batch * ROW_BYTES;
        let kv_bytes = prefix.kv_bytes(layer_end);
        let size = kv_bytes + outputs * 4;
        mapped(device, &self.readback, size, wgpu::MapMode::Read)?;
        let result = {
            let view = self.readback.slice(..size as u64).get_mapped_range();
            let (kv, ids) = view.split_at(kv_bytes);
            self.pages[first_layer..layer_end].iter_mut().zip(kv.chunks_exact(row_bytes))
                .try_for_each(|(pages, rows)| pages.stage(pos, rows)).map(|()| {
                    bytemuck::cast_slice::<u8, u32>(ids).iter().map(|&id| id as usize).collect()
                })
        };
        self.readback.unmap();
        self.traffic.readback_kv_bytes += kv_bytes;
        self.traffic.prefix_readbacks += 1;
        result
    }

    pub(super) fn enter_mapped_pool(&mut self, layer: usize, pos: usize) {
        if self.prefix_gqa.is_some() && !std::mem::replace(&mut self.prefix_mapped[layer], true) {
            // The old prefix is already resident. Rows at and after pos may be
            // tentative; do not register those. Once sparse, don't switch
            // back to logical addressing on a speculative rollback.
            self.slots[layer].seed_prefix(layer * self.max_seq, pos);
        }
    }
}
