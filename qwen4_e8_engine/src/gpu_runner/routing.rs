use super::MAX_BATCH;
use crate::loader::ModelIndex;
use serde::Serialize;

pub(super) const TARGET_LAYERS: usize = 40;
const EXPERTS: usize = 256;
pub(super) const TOP_K: usize = 8;
pub(super) const ROUTE_WORDS: usize = TOP_K * MAX_BATCH;
const TARGET_WORDS: usize = ROUTE_WORDS * TARGET_LAYERS;
type Payload = [u64; EXPERTS];

#[derive(Default, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct RoutingStats {
    selections: u64,
    distinct: u64,
    selected_bytes: u64,
    distinct_bytes: u64,
}

impl RoutingStats {
    fn record_layer(&mut self, route_ids: &[u32], payload: &Payload) -> Result<(), String> {
        let mut seen = [false; EXPERTS];
        for lane in route_ids.chunks_exact(TOP_K) {
            let mut lane_seen = [false; EXPERTS];
            for &id in lane {
                let i = id as usize;
                if i >= EXPERTS || std::mem::replace(&mut lane_seen[i], true) {
                    return Err(format!("Invalid router expert ID {id} within one top-{TOP_K} selection"));
                }
                self.selections += 1;
                self.selected_bytes += payload[i];
                if !std::mem::replace(&mut seen[i], true) {
                    self.distinct += 1;
                    self.distinct_bytes += payload[i];
                }
            }
        }
        Ok(())
    }
}

pub(super) struct RoutingProbe {
    source: wgpu::Buffer,
    readback: wgpu::Buffer,
    payloads: Vec<Payload>,
}

impl RoutingProbe {
    pub(super) fn new(device: &wgpu::Device, index: &ModelIndex, source: wgpu::Buffer) -> Result<Self, String> {
        let mut payloads = Vec::with_capacity(TARGET_LAYERS);
        for l in 0..TARGET_LAYERS {
            let p = format!("model.language_model.layers.{l}.mlp.experts");
            let mut layer = [0; EXPERTS];
            for suffix in ["gate_up_proj", "down_proj"] {
                let name = format!("{p}.{suffix}");
                let experts = &index.tensors.get(&name).ok_or_else(|| format!("Missing {name}"))?.experts;
                if experts.len() != EXPERTS {
                    return Err(format!("{name}: expected {EXPERTS} experts"));
                }
                for (total, e) in layer.iter_mut().zip(experts) {
                    *total += e.nbytes;
                }
            }
            payloads.push(layer);
        }
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("oracle router readback"),
            size: (TARGET_WORDS * 4) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Ok(Self { source, readback, payloads })
    }

    pub(super) fn encode_copy(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.copy_buffer_to_buffer(&self.source, 0, &self.readback, 0, self.readback.size());
    }

    pub(super) fn collect(&self, device: &wgpu::Device, batch: usize, stats: &mut RoutingStats) -> Result<(), String> {
        let slice = self.readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
        let result = {
            let data = slice.get_mapped_range();
            let ids = bytemuck::cast_slice::<u8, u32>(&data);
            ids.chunks_exact(ROUTE_WORDS).zip(&self.payloads).try_for_each(|(layer, payload)| {
                // Unused lanes contain stale IDs from the previous pass.
                stats.record_layer(&layer[..batch * TOP_K], payload)
            })
        };
        self.readback.unmap();
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_shared_experts_across_slots_with_actual_payload_sizes() {
        let mut payload = [100; EXPERTS];
        payload[3] = 350;
        let all = [0, 1, 2, 3, 4, 5, 6, 7, 8, 3, 9, 7, 10, 11, 12, 13];
        let mut stats = RoutingStats::default();
        stats.record_layer(&all, &payload).unwrap();
        assert_eq!(stats, RoutingStats { selections: 16, distinct: 14, selected_bytes: 2100, distinct_bytes: 1650 });
        // The same ID in another layer is a different expert, not reusable.
        stats.record_layer(&all[..TOP_K], &payload).unwrap();
        assert_eq!((stats.selections, stats.distinct), (24, 22));
        assert!(stats.record_layer(&[0; TOP_K], &payload).is_err());
    }
}
