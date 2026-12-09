//! Standalone probes; no extra buffers or pipelines are used by normal decode.
use super::*;
use wgpu::BufferUsages as Usage;

const CHAIN_WGSL: &str = include_str!("../shaders/gpu_mtp_chain_probe.wgsl");
const EMBED_WORDS: usize = 2048;
const HYPER_BYTES: u64 = 4 * EMBED_WORDS as u64 * 4;
const CACHE_ROWS: usize = 16;
const CACHE_BYTES: u64 = (CACHE_ROWS * (1 + EMBED_WORDS) * 4) as u64;
const HIT: usize = 0;
const MISS: usize = 1;
const STOP: usize = 2;

#[derive(Serialize)]
struct HeadPair {
    shortlist: usize,
    full: usize,
}

#[derive(Serialize)]
struct AlignedRow {
    output_offset: usize,
    labels: [usize; 3],
    d1: usize,
    recursive: [HeadPair; 2],
    target: [HeadPair; 2],
}

#[derive(Serialize)]
pub(crate) struct MtpAlignedReport {
    target_tokens_checked: usize,
    shortlist_rows: usize,
    stop_tokens: [usize; 2],
    rows: Vec<AlignedRow>,
}

#[derive(Serialize)]
struct StageReport {
    wall_ms: f64,
    gpu_ms: Option<f64>,
    block_ms: Option<f64>,
    lm_head_ms: Option<f64>,
    argmax_ms: Option<f64>,
    valid_timestamps: usize,
    samples: usize,
    timestamps: String,
}

impl StageReport {
    fn new(stats: ForwardStats, samples: usize) -> Self {
        let valid = stats.gpu_samples;
        let stage = |label| stats.stages.get(label).map(|(_, ms)| ms / valid as f64);
        Self {
            wall_ms: stats.wall_ms / samples as f64,
            gpu_ms: stats.mean_gpu_ms(),
            block_ms: stage("MTP block"), lm_head_ms: stage("lm_head"), argmax_ms: stage("Argmax"),
            valid_timestamps: valid, samples, timestamps: stats.gpu_summary(samples),
        }
    }
}

#[derive(Serialize)]
struct ChainArm {
    head: RecursiveHead,
    proposals: [usize; 2],
    serial_ms: Vec<[f64; 2]>,
    chain_ms: Vec<f64>,
    stages: [StageReport; 2],
    miss_checked: bool,
    stop_ids_checked: [usize; 2],
}

#[derive(Serialize)]
pub(crate) struct MtpChainReport {
    output_offset: usize,
    d2_position: usize,
    d1: usize,
    cache_ids: Vec<usize>,
    cache_fill_ms: f64,
    cache_bytes: u64,
    arms: [ChainArm; 2],
}

struct ChainGather {
    cache: wgpu::Buffer,
    result: wgpu::Buffer,
    bindings: wgpu::BindGroup,
    pipelines: [wgpu::ComputePipeline; 2],
}

impl ChainGather {
    fn new(rt: &GpuRunner) -> Self {
        let buffer = |label, size, usage| rt.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
        let cache = buffer("MTP probe exact embeddings", CACHE_BYTES, Usage::STORAGE | Usage::COPY_DST);
        let result = buffer("MTP probe d2 and status", 8, Usage::STORAGE | Usage::COPY_SRC);
        let bgl = rt.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("MTP probe gather"),
            entries: &[false, true, true, false].into_iter().enumerate().map(|(i, read_only)| wgpu::BindGroupLayoutEntry {
                binding: i as u32, visibility: wgpu::ShaderStages::COMPUTE, count: None,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
            }).collect::<Vec<_>>(),
        });
        let bindings = rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("MTP probe gather"), layout: &bgl,
            entries: &[&rt.state_buf, &rt.argmax_buf, &cache, &result].into_iter().enumerate().map(|(i, buf)| wgpu::BindGroupEntry {
                binding: i as u32, resource: buf.as_entire_binding(),
            }).collect::<Vec<_>>(),
        });
        let module = rt.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("MTP probe gather"), source: wgpu::ShaderSource::Wgsl(CHAIN_WGSL.into()) });
        let layout = rt.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("MTP probe gather"), bind_group_layouts: &[&bgl], push_constant_ranges: &[],
        });
        let pipelines = [MTP_SHORTLIST_ROWS, 0].map(|n| rt.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("MTP probe gather"), layout: Some(&layout), module: &module, entry_point: Some("mtp_chain_gather"), cache: None,
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &HashMap::from([
                    ("SHORTLIST_ROWS".to_owned(), n as f64), ("STOP_A".to_owned(), STOP_TOKENS[0] as f64),
                    ("STOP_B".to_owned(), STOP_TOKENS[1] as f64), ("EMBED_OFF".to_owned(), f64::from(OFF_PLE_EMB)),
                ]), ..Default::default()
            },
        }));
        Self { cache, result, bindings, pipelines }
    }

    fn fill(&self, rt: &GpuRunner, ids: &[usize]) -> f64 {
        assert!(ids.len() <= CACHE_ROWS);
        let start = Instant::now();
        let mut data = vec![0u32; CACHE_ROWS * (1 + EMBED_WORDS)];
        data[..CACHE_ROWS].fill(u32::MAX);
        for (i, &id) in ids.iter().enumerate() {
            data[i] = id as u32;
            let emb = rt.embed_token(id);
            let offset = CACHE_ROWS + i * EMBED_WORDS;
            data[offset..offset + EMBED_WORDS].copy_from_slice(bytemuck::cast_slice(&emb));
        }
        rt.queue.write_buffer(&self.cache, 0, bytemuck::cast_slice(&data));
        rt.queue.submit([]);
        rt.device.poll(wgpu::Maintain::Wait);
        ms_since(start)
    }
}

struct ChainReplay {
    token: usize,
    pos: usize,
    hidden: wgpu::Buffer,
    d3_ops: wgpu::Buffer,
    gather: ChainGather,
}

fn ms_since(start: Instant) -> f64 { start.elapsed().as_secs_f64() * 1000.0 }

fn check_target(output: &[usize], index: usize, actual: usize) -> Result<(), String> {
    let expected = output[index];
    if actual == expected { return Ok(()); }
    Err(format!("MTP probe target mismatch at output {index}: expected {expected}, got {actual}"))
}

impl GpuRunner {
    fn probe_prefill(&mut self, tokens: &[usize], output: &[usize]) -> Result<usize, String> {
        if !self.has_mtp() { return Err("MTP weights are not loaded".into()); }
        if tokens.is_empty() || output.len() < 4 || tokens.len().saturating_add(output.len()) > DEFAULT_MAX_SEQ {
            return Err(format!("MTP probe needs a nonempty prompt, at least 4 known outputs and at most {DEFAULT_MAX_SEQ} total IDs"));
        }
        let vocab = self.model.index.tensors["model.language_model.embed_tokens.weight"].shape[0];
        if tokens.iter().chain(output).any(|&id| id >= vocab) || output[..output.len() - 1].iter().any(|id| STOP_TOKENS.contains(id)) {
            return Err("MTP probe reference contains an invalid ID or a nonfinal stop".into());
        }
        self.reset_state();
        for (i, chunk) in tokens.chunks(MAX_BATCH).enumerate() {
            let pos = i * MAX_BATCH;
            let end = pos + chunk.len();
            let preds = self.prefill_batch_gpu(chunk, pos, end == tokens.len())?;
            if end == tokens.len() { check_target(output, 0, preds[chunk.len() - 1])?; }
            self.mtp_cache_gpu(&tokens[pos + 1..(end + 1).min(tokens.len())], pos, 0)?;
        }
        Ok((tokens.len() - 1) % MAX_BATCH)
    }

    fn probe_hidden(&self, rows: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("MTP probe saved hidden"), size: rows * HYPER_BYTES,
            usage: Usage::COPY_SRC | Usage::COPY_DST, mapped_at_creation: false,
        })
    }

    fn copy_probe_hidden(&self, saved: &wgpu::Buffer, row: usize, lane: usize, save: bool) {
        let state_off = (lane as u64 * u64::from(BATCH_STRIDE) + u64::from(OFF_HYPER)) * 4;
        let saved_off = row as u64 * HYPER_BYTES;
        let ((src, x), (dst, y)) = if save { ((&self.state_buf, state_off), (saved, saved_off)) } else { ((saved, saved_off), (&self.state_buf, state_off)) };
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(src, x, dst, y, HYPER_BYTES);
        self.queue.submit(Some(enc.finish()));
    }

    fn probe_mtp_step(&mut self, token: usize, pos: usize, lane: usize, head: RecursiveHead) -> usize {
        self.run_mtp(&[token], pos, lane, MtpPass::Draft(head)).unwrap();
        head.token(self.read_argmax(1)[0])
    }

    fn probe_head_pair(&mut self, token: usize, pos: usize) -> HeadPair {
        let short = RecursiveHead::Shortlist;
        self.stage_mtp(&[token], pos, 0, MtpPass::Draft(short));
        let mtp = self.mtp.as_ref().unwrap();
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.encode_mtp(&mut enc.begin_compute_pass(&Default::default()), MtpPass::Draft(short), 1);
        enc.copy_buffer_to_buffer(&self.argmax_buf, 0, &self.readback_buf, 0, 4);
        // Neither head writes OFF_MIXED_X, so the full head reads the exact
        // same activation. The enclosing block (and KV write) runs only once.
        self.encode_cmds(&mut enc.begin_compute_pass(&Default::default()), &mtp.commands[mtp.head_start..], 1, &self.p_dn_ssm);
        enc.copy_buffer_to_buffer(&self.argmax_buf, 0, &self.readback_buf, 4, 4);
        self.queue.submit(Some(enc.finish()));
        self.mtp.as_mut().unwrap().next_pos = pos + 1;
        let ids = self.read_argmax(2);
        HeadPair { shortlist: short.token(ids[0]), full: ids[1] }
    }

    pub(crate) fn probe_mtp_aligned(&mut self, tokens: &[usize], output: &[usize]) -> Result<MtpAlignedReport, String> {
        let lane = self.probe_prefill(tokens, output)?;
        let saved = self.probe_hidden(4);
        self.copy_probe_hidden(&saved, 0, lane, true);
        let mut rows = Vec::with_capacity(output.len() - 3);
        for (i, &token) in output[..output.len() - 1].iter().enumerate() {
            check_target(output, i + 1, self.forward_token_gpu(token, tokens.len() + i))?;
            if i + 2 >= output.len() { break; }
            self.copy_probe_hidden(&saved, (i + 1) % 3, 0, true);
            if i == 0 { continue; }
            let j = i - 1;
            let pos = tokens.len() - 1 + j;
            let labels = [output[j + 1], output[j + 2], output[j + 3]];
            self.copy_probe_hidden(&saved, j % 3, 0, false);
            let d1 = self.probe_mtp_step(output[j], pos, 0, RecursiveHead::Full);
            self.copy_probe_hidden(&saved, 3, 0, true);

            // At d2 both alternatives read the same KV up to and including d1.
            // Write the recursive row last, so both d3 alternatives see it.
            self.copy_probe_hidden(&saved, (j + 1) % 3, 0, false);
            let target_d2 = self.probe_head_pair(labels[0], pos + 1);
            self.mtp.as_mut().unwrap().next_pos = pos + 1;
            self.copy_probe_hidden(&saved, 3, 0, false);
            let recursive_d2 = self.probe_head_pair(labels[0], pos + 1);
            let recursive_d3 = self.probe_head_pair(labels[1], pos + 2);
            self.mtp.as_mut().unwrap().next_pos = pos + 2;
            self.copy_probe_hidden(&saved, (j + 2) % 3, 0, false);
            let target_d3 = self.probe_head_pair(labels[1], pos + 2);

            // The two speculative rows were never authoritative. Leave only
            // d1 (target hidden + known token) before advancing the anchor.
            self.mtp.as_mut().unwrap().next_pos = pos + 1;
            rows.push(AlignedRow { output_offset: j, labels, d1, recursive: [recursive_d2, recursive_d3], target: [target_d2, target_d3] });
        }
        Ok(MtpAlignedReport { target_tokens_checked: output.len(), shortlist_rows: MTP_SHORTLIST_ROWS, stop_tokens: STOP_TOKENS, rows })
    }

    fn reset_chain_replay(&mut self, replay: &ChainReplay) {
        self.mtp.as_mut().unwrap().next_pos = replay.pos;
        self.copy_probe_hidden(&replay.hidden, 0, 0, false);
        self.device.poll(wgpu::Maintain::Wait);
    }

    fn serial_chain_replay(&mut self, replay: &ChainReplay, head: RecursiveHead) -> Result<([usize; 2], [f64; 2]), String> {
        self.reset_chain_replay(replay);
        let start = Instant::now();
        let d2 = self.probe_mtp_step(replay.token, replay.pos, 0, head);
        let d2_ms = ms_since(start);
        if STOP_TOKENS.contains(&d2) { return Err(format!("MTP replay d2 predicted stop with {head:?}; choose another anchor")); }
        let start = Instant::now();
        let d3 = self.probe_mtp_step(d2, replay.pos + 1, 0, head);
        Ok(([d2, d3], [d2_ms, ms_since(start)]))
    }

    fn gpu_chain_replay(&mut self, replay: &ChainReplay, head: RecursiveHead, forced: Option<&wgpu::Buffer>) -> ((usize, usize, Option<usize>), f64) {
        self.reset_chain_replay(replay);
        let start = Instant::now();
        let pass = MtpPass::Draft(head);
        self.stage_mtp(&[replay.token], replay.pos, 0, pass);
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.encode_mtp(&mut enc.begin_compute_pass(&Default::default()), pass, 1);
        if let Some(buf) = forced {
            // Used only for stop-path checks, never in the timed hit path.
            enc.copy_buffer_to_buffer(buf, 0, &self.argmax_buf, 0, 4);
        }
        let mtp = self.mtp.as_ref().unwrap();
        let op_size = std::mem::size_of::<LayerOp>() as u64;
        for (i, slot) in [mtp.fa_qk_slot.0, mtp.fa_gqa_slot.0].into_iter().enumerate() {
            enc.copy_buffer_to_buffer(&replay.d3_ops, i as u64 * op_size, &self.ops_buf, u64::from(slot) * OPS_STRIDE, op_size);
        }
        {
            let mut cp = enc.begin_compute_pass(&Default::default());
            cp.set_pipeline(&replay.gather.pipelines[usize::from(head == RecursiveHead::Full)]);
            cp.set_bind_group(0, &replay.gather.bindings, &[]);
            cp.dispatch_workgroups(1, 1, 1);
            self.encode_mtp(&mut cp, pass, 1);
        }
        enc.copy_buffer_to_buffer(&replay.gather.result, 0, &self.readback_buf, 0, 8);
        enc.copy_buffer_to_buffer(&self.argmax_buf, 0, &self.readback_buf, 8, 4);
        self.queue.submit(Some(enc.finish()));
        let ids = self.read_argmax(3);
        // The logical cache cursor was deliberately not advanced. A blocked
        // step can only touch the already-tentative d2/d3 rows, not d1/prefix.
        ((ids[0], ids[1], (ids[1] == HIT).then(|| head.token(ids[2]))), ms_since(start))
    }

    fn marked_chain_step(&mut self, token: usize, pos: usize, head: RecursiveHead, timing: Option<&ForwardTiming>, stats: &mut ForwardStats) -> usize {
        let start = Instant::now();
        let Some(timing) = timing else {
            let id = self.probe_mtp_step(token, pos, 0, head);
            stats.wall_ms += ms_since(start);
            return id;
        };
        self.stage_mtp(&[token], pos, 0, MtpPass::Draft(head));
        let (block, cmds) = self.mtp.as_ref().unwrap().draft_parts(head);
        let (lm_head, argmax) = cmds.split_at(cmds.len() - 1);
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: Some(timing.pass_writes()) });
            self.encode_cmds(&mut cp, block, 1, &self.p_dn_ssm);
            cp.write_timestamp(&timing.queries, 1);
            self.encode_cmds(&mut cp, lm_head, 1, &self.p_dn_ssm);
            cp.write_timestamp(&timing.queries, 2);
            self.encode_cmds(&mut cp, argmax, 1, &self.p_dn_ssm);
        }
        enc.copy_buffer_to_buffer(&self.argmax_buf, 0, &self.readback_buf, 0, 4);
        timing.resolve(&mut enc);
        self.queue.submit(Some(enc.finish()));
        self.mtp.as_mut().unwrap().next_pos = pos + 1;
        let id = head.token(self.read_argmax(1)[0]);
        let wall_ms = ms_since(start);
        stats.wall_ms += wall_ms;
        timing.collect(&self.device, &self.queue, wall_ms, stats);
        id
    }

    fn measure_chain_arm(&mut self, replay: &ChainReplay, head: RecursiveHead, proposals: [usize; 2]) -> Result<ChainArm, String> {
        const BLOCKS: usize = 6; // 12 serial pairs and 12 chained pairs after warmup.
        const MARKED: usize = 8;
        for (i, stop) in STOP_TOKENS.into_iter().enumerate() {
            let raw = if head == RecursiveHead::Shortlist { MTP_SHORTLIST_ROWS + i } else { stop };
            let forced = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("MTP probe force stop"), contents: bytemuck::bytes_of(&(raw as u32)), usage: Usage::COPY_SRC,
            });
            let (got, _) = self.gpu_chain_replay(replay, head, Some(&forced));
            if got != (stop, STOP, None) { return Err(format!("MTP chain {head:?} stop mismatch: {got:?}")); }
        }
        let mut serial_ms = Vec::with_capacity(2 * BLOCKS);
        let mut chain_ms = Vec::with_capacity(2 * BLOCKS);
        for block in 0..=BLOCKS {
            for chained in [false, true, true, false] {
                if chained {
                    let (got, ms) = self.gpu_chain_replay(replay, head, None);
                    if got != (proposals[0], HIT, Some(proposals[1])) {
                        return Err(format!("MTP chain {head:?} hit mismatch: serial {proposals:?}, chain {got:?}"));
                    }
                    if block != 0 { chain_ms.push(ms); }
                } else {
                    let (got, ms) = self.serial_chain_replay(replay, head)?;
                    if got != proposals { return Err(format!("MTP serial {head:?} replay mismatch: {proposals:?} vs {got:?}")); }
                    if block != 0 { serial_ms.push(ms); }
                }
            }
        }
        let (block, cmds) = self.mtp.as_ref().unwrap().draft_parts(head);
        let timing = ForwardTiming::mtp_step(&self.device, block.len(), cmds.len());
        let [mut d2_stats, mut d3_stats] = [ForwardStats::default(), ForwardStats::default()];
        for _ in 0..MARKED {
            self.reset_chain_replay(replay);
            let d2 = self.marked_chain_step(replay.token, replay.pos, head, timing.as_ref(), &mut d2_stats);
            let d3 = self.marked_chain_step(d2, replay.pos + 1, head, timing.as_ref(), &mut d3_stats);
            if [d2, d3] != proposals { return Err(format!("MTP marked {head:?} replay changed proposals: {d2}, {d3}")); }
        }
        let stages = [d2_stats, d3_stats].map(|stats| StageReport::new(stats, MARKED));
        Ok(ChainArm { head, proposals, serial_ms, chain_ms, stages, miss_checked: true, stop_ids_checked: STOP_TOKENS })
    }

    pub(crate) fn probe_mtp_chain(&mut self, tokens: &[usize], output: &[usize], anchor: usize) -> Result<MtpChainReport, String> {
        if anchor.saturating_add(4) > output.len() { return Err("MTP chain anchor needs three following reference IDs".into()); }
        let mut lane = self.probe_prefill(tokens, output)?;
        for (i, &token) in output[..anchor].iter().enumerate() {
            let pos = tokens.len() + i;
            self.mtp_cache_gpu(&[token], pos - 1, lane)?;
            check_target(output, i + 1, self.forward_token_gpu(token, pos))?;
            lane = 0;
        }
        let pos = tokens.len() + anchor;
        let d1 = self.probe_mtp_step(output[anchor], pos - 1, lane, RecursiveHead::Full);
        if STOP_TOKENS.contains(&d1) { return Err("MTP replay d1 predicted stop; choose another anchor".into()); }
        let hidden = self.probe_hidden(1);
        self.copy_probe_hidden(&hidden, 0, 0, true);
        let mtp = self.mtp.as_ref().unwrap();
        let mut qk = mtp.fa_qk_slot.1;
        let mut gqa = mtp.fa_gqa_slot.1;
        qk.p6 = pos as u32 + 1;
        gqa.p3 = pos as u32 + 2;
        let d3_ops = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("MTP probe d3 positions"), contents: bytemuck::cast_slice(&[qk, gqa]), usage: Usage::COPY_SRC,
        });
        let replay = ChainReplay { token: d1, pos, hidden, d3_ops, gather: ChainGather::new(self) };
        let heads = [RecursiveHead::Shortlist, RecursiveHead::Full];
        let expected = [self.serial_chain_replay(&replay, heads[0])?.0, self.serial_chain_replay(&replay, heads[1])?.0];

        let d2_ids = [expected[0][0], expected[1][0]];
        let mut fillers = Vec::with_capacity(CACHE_ROWS);
        for id in tokens.iter().copied().chain(0..) {
            if !fillers.contains(&id) && !d2_ids.contains(&id) && !STOP_TOKENS.contains(&id) { fillers.push(id); }
            if fillers.len() == CACHE_ROWS { break; }
        }
        replay.gather.fill(self, &fillers);
        for (head, serial) in heads.into_iter().zip(expected) {
            let (got, _) = self.gpu_chain_replay(&replay, head, None);
            if got != (serial[0], MISS, None) { return Err(format!("MTP chain {head:?} miss mismatch: {got:?}")); }
        }
        // Force a known hit, not a measured production cache hit rate. Include
        // stop rows to verify stop handling wins over cache membership.
        let mut cache_ids = fillers;
        let mut end = CACHE_ROWS;
        for id in STOP_TOKENS.into_iter().chain(d2_ids) {
            if !cache_ids.contains(&id) { end -= 1; cache_ids[end] = id; }
        }
        let cache_fill_ms = replay.gather.fill(self, &cache_ids);
        let arms = [self.measure_chain_arm(&replay, heads[0], expected[0])?, self.measure_chain_arm(&replay, heads[1], expected[1])?];
        self.mtp.as_mut().unwrap().next_pos = pos;
        Ok(MtpChainReport { output_offset: anchor, d2_position: pos, d1, cache_ids, cache_fill_ms, cache_bytes: CACHE_BYTES, arms })
    }
}

#[test]
fn chain_gather_compiles_and_shortlist_stops_map_without_gpu() {
    let compile = super::shader_compiler(CHAIN_WGSL);
    for n in [0, MTP_SHORTLIST_ROWS] {
        compile("mtp_chain_gather", &[("SHORTLIST_ROWS", n as f64), ("STOP_A", STOP_TOKENS[0] as f64),
            ("STOP_B", STOP_TOKENS[1] as f64), ("EMBED_OFF", f64::from(OFF_PLE_EMB))]);
    }
    for (i, id) in STOP_TOKENS.into_iter().enumerate() {
        assert_eq!(RecursiveHead::Shortlist.token(MTP_SHORTLIST_ROWS + i), id);
        assert_eq!(RecursiveHead::Full.token(id), id);
    }
    assert_eq!(RecursiveHead::Shortlist.token(MTP_SHORTLIST_ROWS - 1), MTP_SHORTLIST_ROWS - 1);
    assert_eq!(RecursiveHead::Full.token(MTP_SHORTLIST_ROWS), MTP_SHORTLIST_ROWS);
}

#[test]
fn cyrillic_shortlist_keeps_budget_and_uses_only_recent_verified_ids() {
    let head = RecursiveHead::Cyrillic;
    let ids: Vec<_> = CYRILLIC_HEAD_RANGES.iter().flat_map(|&(start, len)| start..start + len)
        .chain(STOP_TOKENS).collect();
    assert_eq!(ids.len(), MTP_SHORTLIST_ROWS + STOP_TOKENS.len());
    assert!(ids.windows(2).all(|pair| pair[0] < pair[1]));
    for (raw, id) in ids.into_iter().enumerate() { assert_eq!(head.token(raw), id); }

    let id = CYRILLIC_HEAD_RANGES[1].0;
    assert_eq!(head.for_verified_suffix(&[id, 10]), RecursiveHead::Shortlist);
    assert_eq!(head.for_verified_suffix(&[id, 10, id + 1]), head);
    let mut expired = vec![id, id + 1];
    expired.extend([10; 16]);
    assert_eq!(head.for_verified_suffix(&expired), RecursiveHead::Shortlist);
    assert_eq!(RecursiveHead::Full.for_verified_suffix(&expired), RecursiveHead::Full);
}
