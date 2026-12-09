use super::OpCmd;
use std::collections::BTreeMap;

pub(super) mod decode;

#[derive(Clone, Copy)]
pub(super) enum ForwardMarkers { Pass, All }

pub(super) struct TimingSpan {
    pub end: usize,
    label: &'static str,
    dispatches: u32,
}

pub(super) struct ForwardTiming {
    pub queries: wgpu::QuerySet,
    pub spans: Vec<TimingSpan>,
    resolved: wgpu::Buffer,
    readback: wgpu::Buffer,
    count: u32,
}

#[derive(Default)]
pub(super) struct ForwardStats {
    pub wall_ms: f64,
    gpu_ms: f64,
    pub gpu_samples: usize,
    pub stages: BTreeMap<&'static str, (u32, f64)>,
    rejected: BTreeMap<TimestampError, usize>,
}

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
enum TimestampError {
    Nonmonotonic,
    InvalidDuration,
    ExceedsWall,
}

impl TimestampError {
    fn label(&self) -> &'static str {
        match self {
            Self::Nonmonotonic => "nonmonotonic",
            Self::InvalidDuration => "invalid duration",
            Self::ExceedsWall => "longer than wall time",
        }
    }
}

fn gpu_duration(ticks: &[u64], ms_per_tick: f64, wall_ms: f64) -> Result<f64, TimestampError> {
    if ticks.windows(2).any(|pair| pair[1] < pair[0]) {
        return Err(TimestampError::Nonmonotonic);
    }
    let ms = (ticks[ticks.len() - 1] - ticks[0]) as f64 * ms_per_tick;
    if !ms.is_finite() || ms <= 0.0 {
        return Err(TimestampError::InvalidDuration);
    }
    // The wall interval surrounds the GPU pass, including its completed readback.
    if ms > wall_ms {
        return Err(TimestampError::ExceedsWall);
    }
    Ok(ms)
}

impl ForwardStats {
    pub fn mean_gpu_ms(&self) -> Option<f64> {
        (self.gpu_samples != 0).then(|| self.gpu_ms / self.gpu_samples as f64)
    }

    pub fn gpu_summary(&self, samples: usize) -> String {
        let valid = self.gpu_samples;
        let duration = if valid == 0 {
            "GPU time unavailable".to_owned()
        } else {
            format!("{:.2} ms GPU", self.gpu_ms / valid as f64)
        };
        let mut summary = format!("{duration} [{valid}/{samples} valid timestamps");
        for (reason, count) in &self.rejected {
            summary.push_str(&format!("; {count} rejected: {}", reason.label()));
        }
        summary.push(']');
        summary
    }
}

impl ForwardTiming {
    pub fn new(device: &wgpu::Device, cmds: &[OpCmd], head_start: usize, markers: ForwardMarkers) -> Option<Self> {
        let detail = !matches!(markers, ForwardMarkers::Pass);
        let mut needed = wgpu::Features::TIMESTAMP_QUERY;
        if detail { needed |= wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES; }
        if !device.features().contains(needed) { return None; }

        let mut spans: Vec<TimingSpan> = Vec::new();
        if detail {
            for (i, cmd) in cmds.iter().enumerate() {
                use OpCmd::*;
                let label = match cmd {
                    Q8Matvec { .. } if i == head_start => "Q8 lm_head",
                    Q8Matvec { m, .. } if *m <= 16 => "Q8 tiny matvec",
                    Q8Matvec { .. } => "Q8 layer matvec",
                    Q8Multi { .. } => "Q8 multi-projection",
                    FpMatvec { .. } => "FP16 matvec",
                    DeltanetConv { .. } => "DeltaNet convolution",
                    DeltanetSsm { .. } => "DeltaNet SSM",
                    FullAttnQkRope { .. } => "Attention Q/K norm + RoPE",
                    FullAttnGqa { .. } => "Attention GQA scan",
                    HcNormDiv { .. } | HcMix { .. } | HyperAdd { .. } => "Hyperconnection ops",
                    RouterTopk8 { .. } => "MoE router top-8",
                    Fwht { .. } => "MoE FWHT",
                    SwigluFwhtDown { .. } => "MoE SwiGLU + down FWHT",
                    MoeGateUp8 { .. } => "E8 gate/up",
                    MoeDown8 { .. } => "E8 down + reduce",
                    Argmax { .. } => "Argmax",
                    _ => "Other layer ops",
                };
                let dispatches = if matches!(cmd, MoeDown8 { .. }) { 2 } else { 1 };
                if let Some(span) = spans.last_mut().filter(|span| span.label == label) {
                    span.end = i + 1;
                    span.dispatches += dispatches;
                } else {
                    spans.push(TimingSpan { end: i + 1, label, dispatches });
                }
            }
        }
        Self::with_spans(device, spans)
    }

    pub(super) fn mtp_step(device: &wgpu::Device, block_end: usize, head_len: usize) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES) {
            return None;
        }
        Self::with_spans(device, vec![
            TimingSpan { end: block_end, label: "MTP block", dispatches: block_end as u32 + 1 }, // down + reduce
            TimingSpan { end: block_end + head_len - 1, label: "lm_head", dispatches: head_len as u32 - 1 },
            TimingSpan { end: block_end + head_len, label: "Argmax", dispatches: 1 },
        ])
    }

    fn with_spans(device: &wgpu::Device, spans: Vec<TimingSpan>) -> Option<Self> {
        let count = (spans.len() as u32 + 1).max(2);
        if count > wgpu::QUERY_SET_MAX_QUERIES { return None; }
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("forward timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count,
        });
        let buffer = |label, usage| device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: u64::from(count) * 8,
            usage,
            mapped_at_creation: false,
        });
        let resolved = buffer("forward timestamps resolve", wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
        let readback = buffer("forward timestamps readback", wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        Some(Self { queries, spans, resolved, readback, count })
    }

    pub fn pass_writes(&self) -> wgpu::ComputePassTimestampWrites<'_> {
        wgpu::ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(self.count - 1),
        }
    }

    pub fn resolve(&self, enc: &mut wgpu::CommandEncoder) {
        enc.resolve_query_set(&self.queries, 0..self.count, &self.resolved, 0);
        enc.copy_buffer_to_buffer(&self.resolved, 0, &self.readback, 0, self.readback.size());
    }

    pub fn collect(&self, device: &wgpu::Device, queue: &wgpu::Queue, wall_ms: f64, stats: &mut ForwardStats) {
        let slice = self.readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        device.poll(wgpu::Maintain::Wait);
        rx.recv().unwrap().unwrap();
        {
            let data = slice.get_mapped_range();
            let ticks: &[u64] = bytemuck::cast_slice(&data);
            let ms_per_tick = f64::from(queue.get_timestamp_period()) * 1e-6;
            match gpu_duration(ticks, ms_per_tick, wall_ms) {
                Ok(ms) => {
                    stats.gpu_ms += ms;
                    // Intervals include synchronization; these aren't isolated kernel times.
                    for (span, pair) in self.spans.iter().zip(ticks.windows(2)) {
                        let entry = stats.stages.entry(span.label).or_insert((0, 0.0));
                        if stats.gpu_samples == 0 { entry.0 += span.dispatches; }
                        entry.1 += (pair[1] - pair[0]) as f64 * ms_per_tick;
                    }
                    stats.gpu_samples += 1;
                }
                Err(reason) => *stats.rejected.entry(reason).or_default() += 1,
            }
        }
        self.readback.unmap();
    }
}

#[cfg(test)]
mod tests {
    use super::{gpu_duration, TimestampError};

    #[test]
    fn accepts_equal_adjacent_ticks_and_uses_tick_deltas() {
        let t = u64::MAX - 10;
        assert_eq!(gpu_duration(&[t, t + 5, t + 5, t + 10], 0.5, 6.0), Ok(5.0));
    }

    #[test]
    fn rejects_nonmonotonic_markers_even_if_the_total_is_valid() {
        assert_eq!(gpu_duration(&[100, 105, 103, 110], 0.5, 6.0), Err(TimestampError::Nonmonotonic));
    }

    #[test]
    fn rejects_gpu_time_beyond_wall_and_missing_timestamps() {
        assert_eq!(gpu_duration(&[100, 110], 0.5, 4.0), Err(TimestampError::ExceedsWall));
        assert_eq!(gpu_duration(&[0, 0], 0.5, 4.0), Err(TimestampError::InvalidDuration));
    }
}
