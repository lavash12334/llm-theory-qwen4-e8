use super::*;

// Host-visible staging, not a larger active KV pool. If disjoint selections
// do not fit, drain a bounded chunk and reuse the same staging buffer.
pub(super) const STAGING_BYTES: usize = 4 * MIB;
const _: () = assert!(LANE_ROWS * RECORD_BYTES + QSA_PREFILL_BATCH * MAP_WORDS * 4 + OPS_STRIDE as usize <= STAGING_BYTES);

struct Dispatch {
    local: Vec<(usize, u32)>,
    cold: Vec<(usize, u32)>,
    map: Vec<u32>,
}

impl Dispatch {
    fn payload(&self) -> usize { self.cold.len() * RECORD_BYTES }
    fn bytes(&self) -> usize { self.payload() + self.map.len() * 4 }
}

impl Qsa {
    pub(super) fn attend(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, layer: usize,
        new: Range<usize>, lanes: &[Vec<usize>], scored: bool) -> Result<wgpu::CommandEncoder, String>
    {
        if lanes.is_empty() { return Ok(device.create_command_encoder(&Default::default())); }
        let base = layer * self.max_seq;
        let pool = self.pool(layer);
        let slot_base = (pool * self.hot_capacity) as u32;
        let mut order: Vec<_> = (0..lanes.len()).collect();
        if scored && lanes.len() > MAX_BATCH {
            let resident = self.slots[pool].resident_rows().filter_map(|key| key.checked_sub(base)).filter(|&row| row < new.start);
            if let Some(better) = reuse_order(lanes, resident, new.start, self.hot_capacity) {
                order = better;
                self.traffic.reordered_batches += 1;
            }
        }
        let groups = split_lanes(lanes, &order);
        self.traffic.split_batches += usize::from(groups.len() > 1);
        let dispatches: Vec<_> = groups.into_iter().map(|(range, union)| {
            let keys: Vec<_> = union.into_iter().map(|row| base + row).collect();
            let (misses, evicted) = self.slots[pool].pin(&keys);
            self.traffic.selected_rows += keys.len();
            self.traffic.hit_rows += keys.len() - misses.len();
            self.traffic.evicted_rows += evicted;
            let (local, cold): (Vec<_>, Vec<_>) = misses.into_iter().map(|(key, slot)| (key - base, slot_base + slot))
                .partition(|&(row, _)| new.contains(&row));
            let mut map = vec![0u32; range.len() * MAP_WORDS];
            for (&lane, words) in order[range].iter().zip(map.chunks_exact_mut(MAP_WORDS)) {
                let rows = &lanes[lane];
                words[0] = (lane as u32) << 16 | rows.len() as u32;
                for (&row, slot) in rows.iter().zip(&mut words[1..]) { *slot = slot_base + self.slots[pool].slot(base + row); }
            }
            Dispatch { local, cold, map }
        }).collect();

        let op = LayerOp { p0: OFF_Q_ROT, p1: OFF_QKV_ACT, p2: 0, p3: 0, p4: OFF_ATTN_CORE,
            p5: 0, p6: 0, p7: 0 };
        let op = bytemuck::bytes_of(&op);
        let mut start = 0;
        loop {
            let mut bytes = op.len();
            let end = start + dispatches[start..].iter().take_while(|part| {
                let next = bytes + part.bytes();
                if next > STAGING_BYTES { return false; }
                bytes = next;
                true
            }).count();
            assert!(end > start);
            let chunk = &dispatches[start..end];
            mapped(device, &self.staging, bytes, wgpu::MapMode::Write)?;
            let filled = (|| -> Result<(), String> {
                let mut view = self.staging.slice(..bytes as u64).get_mapped_range_mut();
                view[..op.len()].copy_from_slice(op);
                let mut rest = &mut view[op.len()..];
                for part in chunk {
                    let (payload, tail) = rest.split_at_mut(part.payload());
                    for (&(row, slot), dst) in part.cold.iter().zip(payload.chunks_exact_mut(RECORD_BYTES)) {
                        dst[..4].copy_from_slice(&slot.to_le_bytes());
                        self.pages[layer].copy_row(row, &mut dst[4..])?;
                    }
                    let (map, tail) = tail.split_at_mut(part.map.len() * 4);
                    map.copy_from_slice(bytemuck::cast_slice(&part.map));
                    rest = tail;
                }
                Ok(())
            })();
            self.staging.unmap();
            filled?;
            let mut enc = device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&self.staging, 0, &self.gqa_op, 0, op.len() as u64);
            let mut offset = op.len() as u64;
            for part in chunk {
                for &(row, slot) in &part.local {
                    enc.copy_buffer_to_buffer(&self.new_rows, ((row - new.start) * ROW_BYTES) as u64,
                        &self.hot.rows, u64::from(slot) * ROW_BYTES as u64, ROW_BYTES as u64);
                }
                let payload = part.payload() as u64;
                if payload != 0 { enc.copy_buffer_to_buffer(&self.staging, offset, &self.hot.upload, 0, payload); }
                enc.copy_buffer_to_buffer(&self.staging, offset + payload, &self.hot.lane_map, 0, (part.map.len() * 4) as u64);
                offset += part.bytes() as u64;

                // The next part can overwrite slots only after this GQA has
                // consumed them. Both copies and passes are in queue order.
                let mut pass = enc.begin_compute_pass(&Default::default());
                self.hot.dispatch(&mut pass, part.cold.len());
                pass.set_pipeline(&self.gqa);
                pass.set_bind_group(0, &self.gqa_group, &[0]);
                pass.dispatch_workgroups(16, (part.map.len() / MAP_WORDS) as u32, 1);
                self.traffic.gpu_local_rows += part.local.len();
                self.traffic.upload_rows += part.cold.len();
                self.traffic.upload_kv_bytes += part.cold.len() * ROW_BYTES;
            }
            self.traffic.upload_total_bytes += bytes;
            self.traffic.sparse_staging_batches += 1;
            if end == dispatches.len() { return Ok(enc); }
            queue.submit(Some(enc.finish()));
            start = end;
        }
    }
}

fn merge_with_cap(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let (mut i, mut j) = (0, 0);
    let mut union = Vec::with_capacity(LANE_ROWS.min(a.len() + b.len()));
    while i < a.len() && j < b.len() && union.len() < LANE_ROWS {
        let (left, right) = (a[i], b[j]);
        union.push(left.min(right));
        i += usize::from(left <= right);
        j += usize::from(right <= left);
    }
    if union.len() + a.len() - i + b.len() - j > LANE_ROWS { return None; }
    union.extend_from_slice(&a[i..]);
    union.extend_from_slice(&b[j..]);
    Some(union)
}

fn split_lanes(lanes: &[Vec<usize>], order: &[usize]) -> Vec<(Range<usize>, Vec<usize>)> {
    let mut groups = Vec::new();
    let mut union = Vec::new();
    let mut start = 0;
    for (i, &lane) in order.iter().enumerate() {
        let rows = &lanes[lane];
        assert!(rows.len() <= LANE_ROWS);
        if let Some(merged) = merge_with_cap(&union, rows) { union = merged; }
        else {
            groups.push((start..i, union));
            start = i;
            union = rows.clone();
        }
    }
    if !union.is_empty() { groups.push((start..order.len(), union)); }
    groups
}

// Sparse logical row bitsets make overlap checks proportional to the
// selected span, not a scan of the cold KV or the configured context window.
fn mask(rows: &[usize]) -> Vec<(usize, u64)> {
    let mut words = Vec::<(usize, u64)>::new();
    for &row in rows {
        let (i, bit) = (row / 64, 1u64 << (row % 64));
        if let Some((_, word)) = words.last_mut().filter(|(j, _)| *j == i) { *word |= bit; }
        else { words.push((i, bit)); }
    }
    words
}

fn overlap(a: &[(usize, u64)], b: &[(usize, u64)]) -> usize {
    let (mut i, mut j, mut n) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        let ((li, l), (ri, r)) = (a[i], b[j]);
        if li == ri { n += (l & r).count_ones() as usize; }
        i += usize::from(li <= ri);
        j += usize::from(ri <= li);
    }
    n
}

fn reuse_order(lanes: &[Vec<usize>], resident: impl Iterator<Item = usize>, pos: usize, capacity: usize) -> Option<Vec<usize>> {
    let n = lanes.len();
    let cold: Vec<_> = lanes.iter().map(|rows| &rows[..rows.partition_point(|&r| r < pos)]).collect();
    let masks: Vec<_> = cold.iter().map(|rows| mask(rows)).collect();
    let mut hot = vec![0u64; pos.div_ceil(64)];
    for row in resident { hot[row / 64] |= 1 << (row % 64); }
    let first: Vec<_> = masks.iter().zip(&cold).map(|(m, rows)| {
        let hits: usize = m.iter().map(|&(i, bits)| (bits & hot[i]).count_ones() as usize).sum();
        rows.len() - hits
    }).collect();
    let mut costs = [[0; QSA_PREFILL_BATCH]; QSA_PREFILL_BATCH];
    for i in 0..n {
        for j in i + 1..n {
            let common = overlap(&masks[i], &masks[j]);
            costs[i][j] = cold[j].len() - common;
            costs[j][i] = cold[i].len() - common;
        }
    }
    let mut order = Vec::with_capacity(n);
    let mut seen = [false; QSA_PREFILL_BATCH];
    let mut misses = 0;
    for _ in 0..n {
        let cost = order.last().map_or(first.as_slice(), |&prev: &usize| &costs[prev][..n]);
        let next = (0..n).filter(|&lane| !seen[lane]).min_by_key(|&lane| (cost[lane], lane)).unwrap();
        seen[next] = true;
        order.push(next);
        misses += cost[next];
    }
    // Use a conservative bound: chronological order could also inherit rows
    // from the slots not occupied by the preceding lane. Reorder only when
    // the gain already beats that best case. Lane-local row order never changes.
    let chronological = first[0] + (1..n).map(|lane| costs[lane - 1][lane]
        .saturating_sub(capacity - lanes[lane - 1].len())).sum::<usize>();
    (misses < chronological).then_some(order)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlapping_lanes_share_slots_and_overflow_splits_in_dispatch_order() {
        let a: Vec<_> = (0..2050).collect();
        let b: Vec<_> = (0..2051).collect();
        let c: Vec<_> = (1..2052).collect();
        let lanes = [a, b.clone(), c.clone(), b.clone()];
        assert_eq!(split_lanes(&lanes, &[3, 0, 1, 2]), vec![(0..3, b), (3..4, c)]);
        assert!(split_lanes(&[], &[]).is_empty());
    }

    #[test]
    fn reuse_orders_prefill_lanes_without_changing_their_causal_rows() {
        let lanes = [vec![0, 1, 2, 8], vec![4, 5, 6, 9], vec![0, 1, 2, 10], vec![4, 5, 6, 11]];
        let order = reuse_order(&lanes, [0, 1, 2].into_iter(), 8, 4).unwrap();
        assert_eq!(order, [0, 2, 1, 3]);
        for lane in order { assert_eq!(lanes[lane].last(), Some(&(8 + lane))); }
        assert!(reuse_order(&lanes, [0, 1, 2].into_iter(), 8, 8).is_none());
    }
}
