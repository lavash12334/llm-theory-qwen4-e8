use super::gpu_duration;
use ash::vk;
use serde::Serialize;
use std::collections::BTreeMap;
use std::time::Instant;

// d1 executes at most three passes per cycle. Either verify and draft take
// three timestamps each and cache takes two, or verify takes three and two
// cache passes take two each. The entire request fits in one query set.
const QUERIES_PER_CYCLE: u32 = 8;

#[derive(Clone, Copy)]
pub(in crate::gpu_runner) enum Stage { Verify, Draft, Cache }

#[derive(Clone, Copy)]
pub(in crate::gpu_runner) struct PassMarkers {
    stage: Stage,
    begin: u32,
    copy_end: Option<u32>,
}

impl PassMarkers {
    pub(in crate::gpu_runner) fn start_pass(self, timing: &DecodeTiming, enc: &mut wgpu::CommandEncoder) {
        timing.timestamp(enc, self.begin, Some(self.end() + 1 - self.begin));
    }

    pub(in crate::gpu_runner) fn end_pass(self, timing: &DecodeTiming, enc: &mut wgpu::CommandEncoder) {
        timing.timestamp(enc, self.begin + 1, None);
    }

    pub(in crate::gpu_runner) fn end_copy(self, timing: &DecodeTiming, enc: &mut wgpu::CommandEncoder) {
        if let Some(end) = self.copy_end { timing.timestamp(enc, end, None); }
    }

    fn end(self) -> u32 { self.copy_end.unwrap_or(self.begin + 1) }
}

struct FenceSample {
    end_pass: usize,
    wall_ms: f64,
}

pub(in crate::gpu_runner) struct DecodeTiming {
    device: wgpu::Device,
    raw: ash::Device,
    queries: vk::QueryPool,
    copy_timestamps: bool,
    capacity: u32,
    next_tick: u32,
    passes: Vec<PassMarkers>,
    samples: Vec<FenceSample>,
    last_fence: Instant,
    wait_ms: f64,
}

#[derive(Default, Serialize)]
pub(crate) struct DecodeProfile {
    verify_ms: f64,
    mtp_draft_ms: f64,
    mtp_cache_ms: f64,
    gpu_readback_ms: Option<f64>,
    cpu_map_wait_ms: f64,
    remainder_ms: f64,
    valid_samples: usize,
    samples: usize,
    rejected: BTreeMap<&'static str, usize>,
}

impl DecodeTiming {
    pub(in crate::gpu_runner) fn new(device: &wgpu::Device, max_cycles: usize) -> Result<Self, String> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return Err("GPU timestamps not enabled for decode profiling".into());
        }
        let count = (max_cycles as u32) * QUERIES_PER_CYCLE;
        if count == 0 || count > wgpu::QUERY_SET_MAX_QUERIES { return Err("Invalid decode profile size".into()); }
        // Use a private pool and read it directly after the final fence. GPU
        // resolves on this AMD Vulkan driver returned stale/zero interleaved
        // results, and a deferred resolve across submissions crashed.
        // SAFETY: self keeps the owning wgpu device alive and only destroys its own pool.
        let raw = unsafe {
            device.as_hal::<wgpu::hal::api::Vulkan, _, _>(|hal| hal.map(|hal| hal.raw_device().clone()))
        }.ok_or("Decode timestamps require Vulkan")?;
        let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(count);
        let queries = unsafe { raw.create_query_pool(&info, None) }
            .map_err(|e| format!("Cannot create decode timestamp pool: {e}"))?;
        Ok(Self {
            device: device.clone(), raw, queries,
            copy_timestamps: device.features().contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS),
            capacity: count,
            next_tick: 0, passes: Vec::with_capacity(3 * max_cycles), samples: Vec::with_capacity(2 * max_cycles),
            last_fence: Instant::now(), wait_ms: 0.0,
        })
    }

    pub(in crate::gpu_runner) fn mark_pass(&mut self, stage: Stage) -> PassMarkers {
        let begin = self.next_tick;
        let copy_end = (self.copy_timestamps && !matches!(stage, Stage::Cache)).then_some(begin + 2);
        let markers = PassMarkers { stage, begin, copy_end };
        self.next_tick = markers.end() + 1;
        assert!(self.next_tick <= self.capacity);
        self.passes.push(markers);
        markers
    }

    fn timestamp(&self, enc: &mut wgpu::CommandEncoder, index: u32, reset_count: Option<u32>) {
        // SAFETY: called outside a pass on an encoder from this Vulkan device.
        // The commands only touch our pool, each index is reset before its one
        // write, and Drop waits for the submitted commands before destroying it.
        unsafe {
            enc.as_hal_mut::<wgpu::hal::api::Vulkan, _, _>(|hal| {
                let cmd = hal.expect("Vulkan decode encoder").raw_handle();
                if let Some(count) = reset_count { self.raw.cmd_reset_query_pool(cmd, self.queries, index, count); }
                self.raw.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.queries, index);
            });
        }
    }

    pub(in crate::gpu_runner) fn fence(&mut self, now: Instant, wait_start: Option<Instant>) {
        if let Some(start) = wait_start { self.wait_ms += now.duration_since(start).as_secs_f64() * 1000.0; }
        self.samples.push(FenceSample {
            end_pass: self.passes.len(), wall_ms: now.duration_since(self.last_fence).as_secs_f64() * 1000.0,
        });
        self.last_fence = now;
    }

    pub(in crate::gpu_runner) fn collect(self, queue: &wgpu::Queue, wall_ms: f64) -> Result<DecodeProfile, String> {
        if self.next_tick == 0 { return Ok(DecodeProfile { remainder_ms: wall_ms, ..DecodeProfile::default() }); }
        assert_eq!(self.samples.last().unwrap().end_pass, self.passes.len());
        let mut ticks = vec![[0u64; 2]; self.next_tick as usize];
        // SAFETY: all submissions touching the pool have been fenced. Each
        // result is a 64-bit timestamp and a 64-bit availability flag.
        let result = unsafe {
            self.raw.get_query_pool_results(self.queries, 0, &mut ticks,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY)
        };
        if let Err(e) = result {
            if e != vk::Result::NOT_READY { return Err(format!("Cannot read decode timestamps: {e}")); }
        }
        Ok(summarize(&ticks, &self.passes, &self.samples, f64::from(queue.get_timestamp_period()) * 1e-6, wall_ms, self.wait_ms))
    }
}

impl Drop for DecodeTiming {
    fn drop(&mut self) {
        // Also covers an interrupted streaming request that didn't collect.
        self.device.poll(wgpu::Maintain::Wait);
        unsafe { self.raw.destroy_query_pool(self.queries, None); }
    }
}

fn summarize(ticks: &[[u64; 2]], passes: &[PassMarkers], fences: &[FenceSample], ms_per_tick: f64,
    wall_ms: f64, cpu_map_wait_ms: f64) -> DecodeProfile
{
    let mut profile = DecodeProfile { cpu_map_wait_ms, ..DecodeProfile::default() };
    let mut start = 0;
    let mut previous_end = 0;
    for fence in fences {
        let sample = &passes[start..fence.end_pass];
        start = fence.end_pass;
        let (Some(first), Some(last)) = (sample.first(), sample.last()) else { continue; };
        profile.samples += 1;
        // A readback fences all previous GPU work, including asynchronous
        // cache passes from this or the preceding decode cycle. Validate the
        // markers against disjoint wall intervals between completed fences.
        let tick = |index: u32| ticks[index as usize][0];
        let points = &ticks[first.begin as usize..=last.end() as usize];
        let error = if points.iter().any(|[_, available]| *available == 0) {
            Some("timestamp not available")
        } else {
            // There are at most seven markers between fences (two cache passes and verify).
            let mut values = [0; 7];
            for (dst, &[value, _]) in values.iter_mut().zip(points) { *dst = value; }
            gpu_duration(&values[..points.len()], ms_per_tick, fence.wall_ms).err().map(|e| e.label())
                .or_else(|| (tick(first.begin) < previous_end).then_some("overlap with previous fence"))
                .or_else(|| sample.iter().any(|p| tick(p.begin) == tick(p.begin + 1)).then_some("zero-duration pass"))
        };
        if let Some(error) = error {
            *profile.rejected.entry(error).or_default() += 1;
            continue;
        }
        profile.valid_samples += 1;
        previous_end = tick(last.end());
        for p in sample {
            let ms = (tick(p.begin + 1) - tick(p.begin)) as f64 * ms_per_tick;
            match p.stage {
                Stage::Verify => profile.verify_ms += ms,
                Stage::Draft => profile.mtp_draft_ms += ms,
                Stage::Cache => profile.mtp_cache_ms += ms,
            }
            if let Some(copy_end) = p.copy_end {
                *profile.gpu_readback_ms.get_or_insert(0.0) += (tick(copy_end) - tick(p.begin + 1)) as f64 * ms_per_tick;
            }
        }
    }
    let known = profile.verify_ms + profile.mtp_draft_ms + profile.mtp_cache_ms + profile.gpu_readback_ms.unwrap_or(0.0);
    profile.remainder_ms = (wall_ms - known).max(0.0);
    profile
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiles_cache_before_readback_without_adding_overlapping_cpu_wait() {
        let passes = [
            PassMarkers { stage: Stage::Cache, begin: 0, copy_end: None },
            PassMarkers { stage: Stage::Draft, begin: 2, copy_end: Some(4) },
            PassMarkers { stage: Stage::Verify, begin: 5, copy_end: Some(7) },
        ];
        let fences = [FenceSample { end_pass: 2, wall_ms: 10.0 }, FenceSample { end_pass: 3, wall_ms: 14.0 }];
        let mut ticks = [10, 12, 13, 16, 17, 22, 32, 32].map(|tick| [tick, 1]);
        let profile = summarize(&ticks, &passes, &fences, 1.0, 24.0, 20.0);
        assert_eq!(profile.valid_samples, 2);
        assert_eq!(profile.verify_ms, 10.0);
        assert_eq!(profile.mtp_draft_ms, 3.0);
        assert_eq!(profile.mtp_cache_ms, 2.0);
        assert_eq!(profile.gpu_readback_ms, Some(1.0));
        assert_eq!(profile.cpu_map_wait_ms, 20.0);
        assert_eq!(profile.remainder_ms, 8.0);

        ticks[0][0] = 0;
        let rejected = summarize(&ticks, &passes, &fences, 1.0, 24.0, 20.0);
        assert_eq!(rejected.valid_samples, 1);
        assert_eq!(rejected.samples, 2);
        assert_eq!(rejected.rejected["longer than wall time"], 1);
        assert_eq!(rejected.remainder_ms, 14.0);
    }

    #[test]
    fn timestamp_copy_is_optional() {
        let pass = PassMarkers { stage: Stage::Verify, begin: 0, copy_end: None };
        let profile = summarize(&[[1, 1], [3, 1]], &[pass], &[FenceSample { end_pass: 1, wall_ms: 3.0 }], 1.0, 3.0, 3.0);
        assert_eq!(profile.verify_ms, 2.0);
        assert_eq!(profile.gpu_readback_ms, None);
        assert_eq!(profile.remainder_ms, 1.0);
    }

    #[test]
    fn rejects_unavailable_and_stale_results_even_if_durations_fit() {
        let passes = [0, 2, 4].map(|begin| PassMarkers { stage: Stage::Verify, begin, copy_end: None });
        let fences = [1, 2, 3].map(|end_pass| FenceSample { end_pass, wall_ms: 4.0 });
        let profile = summarize(&[[5, 1], [8, 1], [6, 1], [7, 1], [10, 1], [11, 0]],
            &passes, &fences, 1.0, 12.0, 0.0);
        assert_eq!(profile.valid_samples, 1);
        assert_eq!(profile.rejected["overlap with previous fence"], 1);
        assert_eq!(profile.rejected["timestamp not available"], 1);
        assert_eq!(profile.remainder_ms, 9.0);
    }
}
