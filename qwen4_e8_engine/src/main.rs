mod draft;
mod forward;
mod gpu_runner;
mod loader;
mod sampling;

use draft::{AdaptiveDraft, DraftTrace, ADAPTIVE_MAX_DEPTH};
use forward::{AwqCalibCollector, Qwen4Runtime};
use gpu_runner::{DecodeProfile, GpuRunner, MtpAlignedReport, MtpChainReport, PagedKvReport, PrefixCache, QsaReport, RecursiveHead,
    RoutingStats, VerifierKernel, VerifierKernels, DEFAULT_MAX_SEQ, DEFAULT_QSA_RAM_MB, DEFAULT_QSA_SEQ, EXPERIMENTAL_QSA_SEQ, MAX_BATCH,
    MAX_DENSE_SEQ, MAX_QSA_SEQ, STOP_TOKENS};
use loader::{LoadedModel, StartupUpload};
use serde::{Deserialize, Deserializer, Serialize};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Deserialize)]
struct ServeRequest {
    tokens: Vec<usize>,
    #[serde(default = "default_max_new")]
    max_new_tokens: usize,
    #[serde(default)]
    speculation: Speculation,
    #[serde(default, deserialize_with = "explicit_mtp_depth")]
    mtp_depth: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    profile_decode: bool,
    #[serde(default)]
    dump_hidden: bool,
    temperature: Option<f64>,
    top_p: Option<f64>,
    repeat_penalty: Option<f64>,
    seed: Option<u64>,
}

#[derive(Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Speculation {
    Auto,
    Off,
    Ngram,
    Mtp,
    #[default]
    Adaptive,
}

fn default_max_new() -> usize {
    64
}

fn explicit_mtp_depth<'de, D: Deserializer<'de>>(input: D) -> Result<Option<usize>, D::Error> {
    // An omitted depth uses the mode's default; an explicit value is an integer.
    usize::deserialize(input).map(Some)
}

impl ServeRequest {
    fn generation_budget(&self, max_seq: usize) -> Result<usize, String> {
        if self.tokens.is_empty() || self.tokens.len() > max_seq {
            return Err(format!("Expected 1..={max_seq} input tokens"));
        }
        Ok(self.max_new_tokens.min(max_seq - self.tokens.len()))
    }

    fn effective_mtp_depth(&self) -> Result<usize, String> {
        let (default, max) = if self.speculation == Speculation::Adaptive {
            (ADAPTIVE_MAX_DEPTH, ADAPTIVE_MAX_DEPTH)
        } else {
            (1, MAX_BATCH - 1)
        };
        let depth = self.mtp_depth.unwrap_or(default);
        if !(1..=max).contains(&depth) {
            return Err(format!("mtp_depth must be in 1..={max}"));
        }
        Ok(depth)
    }
}

#[derive(Serialize)]
struct ServeResponse {
    generated_tokens: Vec<usize>,
    elapsed_ms: f64,
    prefix_reused: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_seq: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    decode: Option<DecodeStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    kv_location: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    paged_kv: Option<PagedKvReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    qsa: Option<QsaReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hidden_last: Option<Vec<f32>>,
}

// Only --bench-decode-kernels reads or returns the per-request selector.
#[derive(Deserialize)]
struct KernelBenchRequest {
    #[serde(flatten)]
    request: ServeRequest,
    verify_kernel: VerifierKernel,
}

#[derive(Serialize)]
struct KernelBenchResponse {
    #[serde(flatten)]
    response: ServeResponse,
    verify_kernel: VerifierKernel,
}

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
enum MtpBenchRequest {
    Decode {
        #[serde(flatten)] request: ServeRequest,
        recursive_head: RecursiveHead,
        #[serde(default)] fuse_linear_restore: bool,
    },
    Aligned { tokens: Vec<usize>, known_output: Vec<usize> },
    Chain { tokens: Vec<usize>, known_output: Vec<usize>, anchor: usize },
}

#[derive(Serialize)]
#[serde(untagged)]
enum MtpBenchResponse {
    Decode { #[serde(flatten)] response: ServeResponse, recursive_head: RecursiveHead, fuse_linear_restore: bool },
    Aligned(MtpAlignedReport),
    Chain(MtpChainReport),
}

#[derive(Default)]
struct ServeTuning {
    recursive_head: RecursiveHead,
    fuse_linear_restore: bool,
}

#[derive(Serialize)]
struct ServeChunk<'a> {
    event: &'static str,
    tokens: &'a [usize],
    #[serde(skip_serializing_if = "Option::is_none")]
    max_seq: Option<usize>,
}

#[derive(Deserialize)]
struct OracleRequest {
    tokens: Vec<usize>,
    known_output: Vec<usize>,
    batch_size: usize,
    #[serde(default)]
    skip_snapshots: bool,
}

#[derive(Serialize)]
struct OracleResponse {
    verified: usize,
    verify_cycles: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    routing: Option<RoutingStats>,
}

#[derive(Default, Serialize)]
struct DecodeStats {
    ms: f64,
    verify_cycles: usize,
    partial_rollbacks: usize,
    ngram_proposed: usize,
    ngram_accepted: usize,
    mtp_depth: usize,
    mtp_proposed: usize,
    mtp_accepted: usize,
    mtp_proposed_by_depth: [usize; MAX_BATCH - 1],
    mtp_accepted_by_depth: [usize; MAX_BATCH - 1],
    #[serde(skip_serializing_if = "Option::is_none")]
    mtp_fallback: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    draft_policy: Option<DraftTrace>,
    #[serde(skip_serializing_if = "Option::is_none")]
    profile: Option<DecodeProfile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    verify_batches: Option<[usize; MAX_BATCH]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cyrillic_d2: Option<usize>,
}

fn is_stop(token: usize) -> bool {
    STOP_TOKENS.contains(&token)
}

fn ngram_draft(history: &[usize], limit: usize) -> &[usize] {
    for n in [3, 2] {
        if history.len() <= n { continue; }
        let suffix = history.len() - n;
        for i in (0..suffix).rev() {
            if history[i..i + n] == history[suffix..] {
                let start = i + n;
                let tail = &history[start..(start + limit).min(history.len())];
                let len = tail.iter().position(|&t| is_stop(t)).map_or(tail.len(), |i| i + 1);
                return &tail[..len];
            }
        }
    }
    &[]
}

fn send_committed(out: &mut dyn Write, tokens: &[usize], max_seq: Option<usize>) -> Result<(), String> {
    if tokens.is_empty() { return Ok(()); }
    write_jsonl(out, &ServeChunk { event: "tokens", tokens, max_seq }).map_err(|e| e.to_string())
}

fn serve_prefill(rt: &mut GpuRunner, cache: &mut PrefixCache, tokens: &[usize], mut pos: usize, mtp: bool,
    dump_hidden: bool) -> Result<(usize, usize, Option<Vec<f32>>), String>
{
    loop {
        let end = prefill_end(pos, tokens.len(), rt.prefill_batch_limit());
        let last = end == tokens.len();
        let chunk = &tokens[pos..end];
        let preds = rt.prefill_batch_gpu(chunk, pos, last)?;
        let lane = chunk.len() - 1;
        let hidden = if last && dump_hidden { Some(rt.read_prefill_hidden(lane)?) } else { None };
        if mtp {
            // Row t of the draft cache sees target hidden[t] and input token[t+1].
            rt.mtp_cache_gpu(&tokens[pos + 1..(end + 1).min(tokens.len())], pos, 0)?;
        }
        rt.checkpoint_paged_kv(end)?;
        if last { return Ok((preds[lane], lane, hidden)); }
        cache.save(rt, tokens, end, mtp);
        pos = end;
    }
}

fn serve_sampled(rt: &mut GpuRunner, req: ServeRequest, config: sampling::Config, out: &mut dyn Write,
    max_new: usize, max_seq: Option<usize>, kv_host: bool, cache: &mut PrefixCache) -> Result<ServeResponse, String>
{
    let vocab = rt.model.index.tensors["lm_head.weight"].shape[0];
    if req.tokens.iter().any(|&id| id >= vocab) { return Err("Prompt token outside the sampling vocabulary".into()); }
    let t0 = Instant::now();
    let (prefix_reused, _) = cache.start(rt, &req.tokens, req.tokens.len() + max_new, false, false)?;
    let (_, lane, hidden_last) = serve_prefill(rt, cache, &req.tokens, prefix_reused, false, req.dump_hidden)?;
    let mut generated = Vec::with_capacity(max_new);
    let mut stats = DecodeStats::default();
    if max_new > 0 {
        let mut sampler = sampling::Sampler::new(config, vocab, &req.tokens);
        let readback = rt.sampling_readback(vocab)?;
        let mut next = rt.with_logits(lane, &readback, |logits| sampler.draw(logits))?;
        if req.stream { send_committed(out, &[next], max_seq)?; }
        let t_dec = Instant::now();
        let mut pos = req.tokens.len();
        loop {
            sampler.observe(next);
            generated.push(next);
            if is_stop(next) || generated.len() == max_new { break; }
            // Sampling uses only the target. Never accept a greedy MTP or
            // n-gram proposal against a different probability distribution.
            rt.prefill_batch_gpu(&[next], pos, true)?;
            next = rt.with_logits(0, &readback, |logits| sampler.draw(logits))?;
            pos += 1;
            stats.verify_cycles += 1;
            rt.checkpoint_paged_kv(pos)?;
            if req.stream { send_committed(out, &[next], None)?; }
        }
        stats.ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    }
    let paged_kv = rt.finish_paged_kv()?;
    let qsa = rt.qsa_report();
    Ok(ServeResponse {
        generated_tokens: generated, elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0, prefix_reused, max_seq, decode: Some(stats),
        kv_location: if paged_kv.is_some() || qsa.is_some() { Some("gpu+host") } else { kv_host.then_some("host") },
        paged_kv, qsa, hidden_last,
    })
}

fn serve_gpu(rt: &mut GpuRunner, req: ServeRequest, out: &mut dyn Write, kv_host: bool, bench_kernel: Option<VerifierKernel>,
    tuning: ServeTuning, cache: &mut PrefixCache) -> Result<ServeResponse, String>
{
    let vocab = rt.model.index.tensors["model.language_model.embed_tokens.weight"].shape[0];
    let max_new = req.generation_budget(rt.max_seq())?;
    let max_seq = (rt.max_seq() != DEFAULT_MAX_SEQ).then_some(rt.max_seq());
    if req.tokens.iter().any(|&id| id >= vocab) {
        return Err(format!("Input token ID is outside vocabulary (size {vocab})"));
    }
    if let Some(config) = sampling::Config::from_options(req.temperature, req.top_p, req.repeat_penalty, req.seed)? {
        if bench_kernel.is_some() || req.profile_decode { return Err("Sampling requires ordinary GPU --serve without decode profiling".into()); }
        return serve_sampled(rt, req, config, out, max_new, max_seq, kv_host, cache);
    }
    let mtp_depth = req.effective_mtp_depth()?;
    if req.speculation == Speculation::Mtp && !rt.has_mtp() {
        return Err(if rt.mtp_vram_fallback() { "MTP was not loaded after QSA VRAM allocation failed" }
            else { "MTP weights are not loaded" }.into());
    }
    let automatic = matches!(req.speculation, Speculation::Auto | Speculation::Adaptive);
    let mut policy = (req.speculation == Speculation::Adaptive).then(AdaptiveDraft::default);
    let mut mtp_active = rt.has_mtp() && (automatic || req.speculation == Speculation::Mtp);
    let ngram_active = automatic || req.speculation == Speculation::Ngram;
    if req.profile_decode {
        if rt.qsa_report().is_some() { return Err("profile_decode is not supported with --qsa".into()); }
        if req.speculation != Speculation::Auto || mtp_depth != 1 || max_new < 2 {
            return Err("profile_decode requires auto d1 and room for at least two output tokens".into());
        }
        if !rt.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return Err("profile_decode requires the engine flag --profile-decode".into());
        }
    }
    let t0 = Instant::now();
    let (prefix_reused, admitted_mtp) = cache.start(rt, &req.tokens, req.tokens.len() + max_new, mtp_active, automatic)?;
    let mtp_fallback = if mtp_active && !admitted_mtp { Some("qsa_ram") }
        else if automatic && rt.mtp_vram_fallback() { Some("qsa_vram") } else { None };
    mtp_active = admitted_mtp;

    let prompt_len = req.tokens.len();
    let (mut next_tok, mut last_lane, hidden_last) = serve_prefill(rt, cache, &req.tokens, prefix_reused, mtp_active, req.dump_hidden)?;
    // This prediction comes from target prefill, before any speculative work.
    let mut sent = 0;
    if req.stream && max_new > 0 {
        send_committed(out, &[next_tok], max_seq)?;
        sent = 1;
    }
    if mtp_active {
        rt.device.poll(wgpu::Maintain::Wait);
    }

    let mut history = req.tokens;
    let mut generated = Vec::with_capacity(max_new);
    let mut pos = prompt_len;
    let kernels = bench_kernel.map_or(VerifierKernels::OPT_IN, VerifierKernel::kernels);
    let mut stats = DecodeStats {
        mtp_depth,
        mtp_fallback,
        verify_batches: bench_kernel.map(|_| [0; MAX_BATCH]),
        cyrillic_d2: (tuning.recursive_head == RecursiveHead::Cyrillic).then_some(0),
        ..DecodeStats::default()
    };
    if req.profile_decode { rt.start_decode_profile(max_new - 1)?; }
    let mut pending_state_work = false;
    let t_dec = Instant::now();
    while generated.len() < max_new {
        generated.push(next_tok);
        history.push(next_tok);
        if req.stream && sent < generated.len() {
            // Send only verified drafts and the target prediction, in order.
            send_committed(out, &generated[sent..], None)?;
            sent = generated.len();
        }
        if is_stop(next_tok) || generated.len() == max_new { break; }

        let limit = (max_new - generated.len()).min(MAX_BATCH - 1);
        let mut batch = [next_tok; MAX_BATCH];
        let mut n_drafts = 0;
        if ngram_active {
            let draft = match policy.as_mut() {
                Some(policy) => policy.ngram(&history, limit.min(mtp_depth), mtp_active),
                None => ngram_draft(&history, limit),
            };
            n_drafts = draft.len();
            batch[1..1 + n_drafts].copy_from_slice(draft);
        }
        let mtp_draft = mtp_active && n_drafts == 0;
        if mtp_draft {
            let limit = mtp_depth.min(limit);
            let depth = match policy.as_mut() {
                Some(policy) => policy.mtp_depth(limit),
                None => limit,
            };
            let head = if depth > 1 { tuning.recursive_head.for_verified_suffix(&generated) } else { RecursiveHead::Shortlist };
            n_drafts = rt.mtp_draft_gpu(next_tok, pos - 1, last_lane, &mut batch[1..1 + depth], head)?;
            if let Some(count) = &mut stats.cyrillic_d2 {
                *count += usize::from(n_drafts > 1 && head == RecursiveHead::Cyrillic);
            }
        } else if mtp_active {
            // Even a step using the n-gram drafter must not leave a hole in MTP KV.
            rt.mtp_cache_gpu(&[next_tok], pos - 1, last_lane)?;
        }

        let batch = &batch[..1 + n_drafts];
        let preds = rt.verify_batch_gpu_with_kernels(batch, pos, kernels)?;
        pending_state_work = false; // Argmax readback fenced all preceding submissions.
        stats.verify_cycles += 1;
        if let Some(counts) = &mut stats.verify_batches { counts[n_drafts] += 1; }
        let accepted = batch[1..].iter().zip(&preds).take_while(|(d, p)| d == p).count();
        if mtp_draft {
            stats.mtp_proposed += n_drafts;
            stats.mtp_accepted += accepted;
            for n in &mut stats.mtp_proposed_by_depth[..n_drafts] { *n += 1; }
            for n in &mut stats.mtp_accepted_by_depth[..accepted] { *n += 1; }
            if let Some(policy) = policy.as_mut() { policy.observe_mtp(n_drafts, accepted); }
            // Judge the first draft separately from lower-confidence proposals.
            let p = stats.mtp_proposed_by_depth[0];
            let a = stats.mtp_accepted_by_depth[0];
            if automatic && p >= 8 && a * 3 < p {
                mtp_active = false;
                if let Some(policy) = policy.as_mut() { policy.trace.mtp_disabled += 1; }
            }
        } else {
            stats.ngram_proposed += n_drafts;
            stats.ngram_accepted += accepted;
            if n_drafts != 0 {
                if let Some(policy) = policy.as_mut() { policy.observe_ngram(accepted); }
            }
        }

        let committed = 1 + accepted;
        let before_drafts = generated.len();
        let mut stopped = false;
        for &tok in &batch[1..committed] {
            generated.push(tok);
            history.push(tok);
            if is_stop(tok) { stopped = true; break; }
        }
        if stopped || generated.len() == max_new {
            // Include the verified input row and only the drafts actually sent.
            rt.checkpoint_paged_kv(pos + 1 + generated.len() - before_drafts)?;
            break;
        }

        if mtp_active {
            rt.mtp_cache_gpu(&batch[1..committed], pos, 0)?;
            pending_state_work = accepted > 0;
        }
        if committed < batch.len() {
            stats.partial_rollbacks += usize::from(accepted > 0);
            rt.restore_linear_snap(accepted, tuning.fuse_linear_restore);
            pending_state_work = true;
        }
        last_lane = accepted;
        next_tok = preds[accepted];
        pos += committed;
        rt.checkpoint_paged_kv(pos)?;
    }
    if req.stream {
        // An accepted draft can itself end the reply, without another cycle.
        send_committed(out, &generated[sent..], None)?;
    }
    // If the final target token needs no verification pass, there is no next
    // argmax readback to fence the preceding async cache/rollback work.
    if pending_state_work { rt.wait_decode_tail(); }
    let paged_kv = rt.finish_paged_kv()?;
    let qsa = rt.qsa_report();
    stats.ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    stats.profile = rt.finish_decode_profile(stats.ms)?;
    stats.draft_policy = policy.map(|policy| policy.trace);
    let decoded = generated.len().saturating_sub(1); // First token comes from prefill.
    eprintln!(
        "[Serve] Decode: {} tok in {:.1} ms ({:.1} tok/s) | Total: {:.1} ms | MTP {}/{} | N-gram {}/{}",
        decoded, stats.ms, decoded as f64 * 1000.0 / stats.ms.max(0.001),
        elapsed_ms, stats.mtp_accepted, stats.mtp_proposed, stats.ngram_accepted, stats.ngram_proposed,
    );
    Ok(ServeResponse {
        generated_tokens: generated, elapsed_ms, prefix_reused, max_seq, decode: Some(stats),
        kv_location: if paged_kv.is_some() || qsa.is_some() { Some("gpu+host") } else { kv_host.then_some("host") },
        paged_kv, qsa, hidden_last,
    })
}

// Wide, headless work uses whole projection tiles. Preserve the original
// narrow tail so the head and first MTP draft see the same lanes as decode.
fn prefill_end(pos: usize, prompt_len: usize, limit: usize) -> usize {
    let head_start = (prompt_len - 1) / MAX_BATCH * MAX_BATCH;
    if pos == head_start { prompt_len } else { (pos + limit).min(head_start) }
}

fn bench_mtp_gpu(rt: &mut GpuRunner, req: MtpBenchRequest, out: &mut dyn Write) -> Result<MtpBenchResponse, String> {
    match req {
        MtpBenchRequest::Decode { request, recursive_head, fuse_linear_restore } => {
            if !matches!(request.speculation, Speculation::Off | Speculation::Mtp | Speculation::Adaptive) || request.profile_decode {
                return Err("MTP decode comparison requires speculation=off, mtp or adaptive, without profiling".into());
            }
            if recursive_head == RecursiveHead::Cyrillic && request.speculation != Speculation::Adaptive {
                return Err("The Cyrillic head experiment requires speculation=adaptive".into());
            }
            let tuning = ServeTuning { recursive_head, fuse_linear_restore };
            let response = serve_gpu(rt, request, out, false, Some(VerifierKernel::Legacy), tuning, &mut PrefixCache::new(false))?;
            Ok(MtpBenchResponse::Decode { response, recursive_head, fuse_linear_restore })
        }
        MtpBenchRequest::Aligned { tokens, known_output } => rt.probe_mtp_aligned(&tokens, &known_output).map(MtpBenchResponse::Aligned),
        MtpBenchRequest::Chain { tokens, known_output, anchor } => rt.probe_mtp_chain(&tokens, &known_output, anchor).map(MtpBenchResponse::Chain),
    }
}

// Replay a known greedy continuation through the actual target verifier. The
// first output is checked after prefill, but is not counted in the timed pass.
fn bench_oracle_gpu(rt: &mut GpuRunner, req: OracleRequest, trace_routing: bool) -> Result<OracleResponse, String> {
    let OracleRequest { tokens, known_output, batch_size, skip_snapshots } = req;
    if !(1..=MAX_BATCH).contains(&batch_size) {
        return Err(format!("batch_size must be in 1..={MAX_BATCH}"));
    }
    if tokens.is_empty() || known_output.len() < 2 || tokens.len().saturating_add(known_output.len()) > DEFAULT_MAX_SEQ {
        return Err(format!("Expected a nonempty prompt, at least two known output tokens and at most {DEFAULT_MAX_SEQ} total tokens"));
    }
    let vocab = rt.model.index.tensors["model.language_model.embed_tokens.weight"].shape[0];
    if tokens.iter().chain(&known_output).any(|&id| id >= vocab) {
        return Err(format!("Token ID is outside vocabulary (size {vocab})"));
    }
    let check = |offset: usize, count: usize, preds: &[usize]| -> Result<(), String> {
        if preds.len() != count {
            return Err(format!("Oracle verifier returned {} predictions, expected {count}", preds.len()));
        }
        for (i, &actual) in preds.iter().enumerate() {
            let index = offset + i;
            let expected = known_output[index];
            if actual != expected {
                return Err(format!("Oracle mismatch at output token {index}: expected {expected}, got {actual}"));
            }
        }
        Ok(())
    };

    rt.reset_state();
    for (i, chunk) in tokens.chunks(MAX_BATCH).enumerate() {
        let pos = i * MAX_BATCH;
        let last = pos + chunk.len() == tokens.len();
        let preds = rt.prefill_batch_gpu(chunk, pos, last)?;
        if last {
            let next = preds.last().ok_or("Oracle prefill returned no prediction")?;
            check(0, 1, std::slice::from_ref(next))?;
        }
    }

    let verified = known_output.len() - 1;
    let mut routing = trace_routing.then(RoutingStats::default);
    let start = Instant::now();
    for (i, batch) in known_output[..verified].chunks(batch_size).enumerate() {
        let offset = i * batch_size;
        let pos = tokens.len() + offset;
        let preds = if skip_snapshots {
            rt.prefill_batch_gpu(batch, pos, true)
        } else {
            rt.verify_batch_gpu(batch, pos)
        }?;
        check(offset + 1, batch.len(), &preds)?;
        if let Some(stats) = &mut routing { rt.collect_routing(batch.len(), stats)?; }
    }
    Ok(OracleResponse {
        verified,
        verify_cycles: verified.div_ceil(batch_size),
        // Route readback adds synchronization. Do not report speed in this mode.
        ms: (!trace_routing).then(|| start.elapsed().as_secs_f64() * 1000.0),
        routing,
    })
}

fn write_jsonl(out: &mut dyn Write, value: &impl Serialize) -> io::Result<()> {
    serde_json::to_writer(&mut *out, value)?;
    out.write_all(b"\n")?;
    out.flush()
}

#[cfg(test)]
mod serve_tests {
    use super::*;

    #[test]
    fn streaming_is_opt_in_and_chunks_use_newline_framing() {
        let plain: ServeRequest = serde_json::from_str(r#"{"tokens":[9]}"#).unwrap();
        assert!(!plain.stream);
        assert!(!plain.profile_decode);
        assert!(plain.speculation == Speculation::Adaptive);
        assert_eq!(plain.effective_mtp_depth().unwrap(), 2);
        assert!(serde_json::from_str::<ServeRequest>(r#"{"tokens":[9],"mtp_depth":null}"#).is_err());
        let streaming: ServeRequest = serde_json::from_str(r#"{"tokens":[9],"stream":true}"#).unwrap();
        assert!(streaming.stream);
        let mut out = Vec::new();
        send_committed(&mut out, &[8], None).unwrap();
        send_committed(&mut out, &[], None).unwrap();
        send_committed(&mut out, &[9, STOP_TOKENS[0]], None).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert_eq!(text, "{\"event\":\"tokens\",\"tokens\":[8]}\n{\"event\":\"tokens\",\"tokens\":[9,248044]}\n");
        let mut out = Vec::new();
        send_committed(&mut out, &[8], Some(DEFAULT_QSA_SEQ)).unwrap();
        assert_eq!(serde_json::from_slice::<serde_json::Value>(&out).unwrap()["max_seq"], DEFAULT_QSA_SEQ);
    }

    #[test]
    fn adaptive_is_bounded_to_two_drafts_and_auto_still_defaults_to_one() {
        let adaptive: ServeRequest = serde_json::from_str(r#"{"tokens":[9],"speculation":"adaptive"}"#).unwrap();
        assert!(adaptive.speculation == Speculation::Adaptive);
        assert_eq!(adaptive.effective_mtp_depth().unwrap(), 2);
        let capped: ServeRequest = serde_json::from_str(r#"{"tokens":[9],"speculation":"adaptive","mtp_depth":1}"#).unwrap();
        assert_eq!(capped.effective_mtp_depth().unwrap(), 1);
        let bad: ServeRequest = serde_json::from_str(r#"{"tokens":[9],"speculation":"adaptive","mtp_depth":3}"#).unwrap();
        assert!(bad.effective_mtp_depth().is_err());
        let fixed: ServeRequest = serde_json::from_str(r#"{"tokens":[9],"speculation":"auto","mtp_depth":3}"#).unwrap();
        assert_eq!(fixed.effective_mtp_depth().unwrap(), 3);
        let legacy: ServeRequest = serde_json::from_str(r#"{"tokens":[9],"speculation":"auto"}"#).unwrap();
        assert_eq!(legacy.effective_mtp_depth().unwrap(), 1);
        assert!(serde_json::to_value(DecodeStats::default()).unwrap().get("draft_policy").is_none());
    }

    #[test]
    fn max_seq_counts_prompt_and_reply_and_gates_sparse_context() {
        for bad in [None, Some("--serve"), Some("0"), Some("-1"), Some("n/a"), Some("2049"), Some("1048576")] {
            assert!(parse_max_seq(bad, false).is_err(), "accepted {bad:?}");
        }
        assert_eq!(parse_max_seq(Some("512"), false), Ok(DEFAULT_MAX_SEQ));
        assert_eq!(parse_max_seq(Some("2048"), false), Ok(MAX_DENSE_SEQ));
        assert_eq!(parse_max_seq(Some("131072"), true), Ok(131072));
        assert_eq!(parse_max_seq(Some("524288"), true), Ok(MAX_QSA_SEQ));
        assert_eq!(parse_max_seq(Some("1048576"), true), Ok(EXPERIMENTAL_QSA_SEQ));
        for bad in [Some("2048"), Some("524289"), Some("1048575"), Some("1048577")] { assert!(parse_max_seq(bad, true).is_err()); }
        let mut req: ServeRequest = serde_json::from_str(r#"{"tokens":[9],"max_new_tokens":64}"#).unwrap();
        req.tokens.resize(513, 9);
        assert!(req.generation_budget(DEFAULT_MAX_SEQ).is_err());
        assert_eq!(req.generation_budget(515), Ok(2));
        assert_eq!(req.generation_budget(513), Ok(0));
    }

    #[test]
    fn hidden_capture_is_opt_in_and_only_in_the_final_response() {
        assert!(!serde_json::from_str::<ServeRequest>(r#"{"tokens":[9]}"#).unwrap().dump_hidden);
        assert!(serde_json::from_str::<ServeRequest>(r#"{"tokens":[9],"dump_hidden":true}"#).unwrap().dump_hidden);
        let mut response = ServeResponse { generated_tokens: Vec::new(), elapsed_ms: 0.0, prefix_reused: 0, max_seq: None,
            decode: None, kv_location: None, paged_kv: None, qsa: None, hidden_last: None };
        assert!(serde_json::to_value(&response).unwrap().get("hidden_last").is_none());
        response.hidden_last = Some(vec![0.5; 2048]);
        let value = serde_json::to_value(&response).unwrap();
        assert_eq!(value["hidden_last"].as_array().unwrap().len(), 2048);
        assert_eq!(value["prefix_reused"], 0);
        let chunk = ServeChunk { event: "tokens", tokens: &[9], max_seq: None };
        assert!(serde_json::to_value(chunk).unwrap().get("prefix_reused").is_none());
    }

    #[test]
    fn verifier_kernel_is_only_read_by_the_diagnostic_protocol() {
        assert!(serde_json::from_str::<ServeRequest>(r#"{"tokens":[9],"verify_kernel":"unknown"}"#).is_ok());
        assert!(serde_json::from_str::<KernelBenchRequest>(r#"{"tokens":[9],"verify_kernel":"unknown"}"#).is_err());
        assert!(serde_json::from_str::<KernelBenchRequest>(r#"{"tokens":[9]}"#).is_err());
        for retired in ["q8_rows2", "e8_group"] {
            let req = format!(r#"{{"tokens":[9],"verify_kernel":"{retired}"}}"#);
            assert!(serde_json::from_str::<KernelBenchRequest>(&req).is_err());
        }
        let bench: KernelBenchRequest = serde_json::from_str(r#"{"tokens":[9],"verify_kernel":"ssm_retain"}"#).unwrap();
        assert!(bench.verify_kernel == VerifierKernel::SsmRetain);
        assert_eq!(bench.request.tokens, [9]);
        assert!(serde_json::to_value(DecodeStats::default()).unwrap().get("verify_batches").is_none());
    }

    #[test]
    fn wide_prefill_keeps_original_head_tail_and_stops_at_the_qsa_boundary() {
        let plan = |len, limit| {
            let mut pos = 0;
            let mut batches = Vec::new();
            while pos < len {
                let end = prefill_end(pos, len, limit);
                batches.push(end - pos);
                pos = end;
            }
            batches
        };
        assert_eq!(plan(16, 16), [12, 4]);
        assert_eq!(plan(17, 16), [16, 1]);
        assert_eq!(plan(20, 4), [4; 5]);
        assert_eq!(plan(2049, 16), [&[16; 128][..], &[1]].concat());
        assert_eq!(plan(3076, 16), [&[16; 192][..], &[4]].concat());
    }

    #[test]
    fn recursive_head_is_only_read_by_the_mtp_diagnostic_protocol() {
        assert!(serde_json::from_str::<ServeRequest>(r#"{"tokens":[9],"recursive_head":"unknown"}"#).is_ok());
        assert!(serde_json::from_str::<MtpBenchRequest>(r#"{"action":"decode","tokens":[9]}"#).is_err());
        let req: MtpBenchRequest = serde_json::from_str(r#"{"action":"decode","tokens":[9],"recursive_head":"full","speculation":"mtp","mtp_depth":3}"#).unwrap();
        assert!(matches!(req, MtpBenchRequest::Decode { recursive_head: RecursiveHead::Full, request, fuse_linear_restore: false } if request.effective_mtp_depth() == Ok(3)));
        let req: MtpBenchRequest = serde_json::from_str(r#"{"action":"decode","tokens":[9],"recursive_head":"cyrillic","speculation":"adaptive","fuse_linear_restore":true}"#).unwrap();
        assert!(matches!(req, MtpBenchRequest::Decode { recursive_head: RecursiveHead::Cyrillic, fuse_linear_restore: true, .. }));
        assert_eq!(RecursiveHead::default(), RecursiveHead::Shortlist);
    }
}

fn jsonl_loop<Req: serde::de::DeserializeOwned, Resp: Serialize>(mut run: impl FnMut(Req, &mut dyn Write) -> Result<Resp, String>) {
    jsonl_loop_with_errors(|req, out| req.and_then(|req| run(req, out)));
}

fn jsonl_loop_with_errors<Req: serde::de::DeserializeOwned, Resp: Serialize>(
    mut run: impl FnMut(Result<Req, String>, &mut dyn Write) -> Result<Resp, String>,
) {
    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) if !l.trim().is_empty() => l,
            _ => continue,
        };
        let req = serde_json::from_str(&line).map_err(|e| format!("Bad JSON: {e}"));
        let resp = run(req, &mut stdout);
        let written = match resp {
            Ok(resp) => write_jsonl(&mut stdout, &resp),
            Err(error) => write_jsonl(&mut stdout, &serde_json::json!({"error": error})),
        };
        if written.is_err() { break; }
    }
}

fn argmax(v: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &val) in v.iter().enumerate() {
        if val > best_v {
            best_v = val;
            best_i = i;
        }
    }
    best_i
}

fn parse_max_seq(value: Option<&str>, qsa: bool) -> Result<usize, String> {
    let range = if qsa { MAX_DENSE_SEQ + 1..=MAX_QSA_SEQ } else { 1..=MAX_DENSE_SEQ };
    let experimental = if qsa { format!(" (or {EXPERIMENTAL_QSA_SEQ} experimentally without MTP)") } else { String::new() };
    let max_seq = value.and_then(|s| s.parse::<usize>().ok()).filter(|&n| n > 0)
        .ok_or_else(|| format!("--max-seq expects an integer in {range:?}{experimental}"))?;
    if qsa && max_seq == EXPERIMENTAL_QSA_SEQ { return Ok(max_seq); }
    if !range.contains(&max_seq) {
        let hint = if !qsa && (max_seq <= MAX_QSA_SEQ || max_seq == EXPERIMENTAL_QSA_SEQ) { "; enable --qsa for a larger context" } else { "" };
        return Err(format!("--max-seq must be in {range:?}{experimental}{hint}"));
    }
    Ok(max_seq)
}

fn startup_error(phase: &str, error: impl std::fmt::Display) -> ! {
    eprintln!("[{phase}] {error}");
    std::process::exit(1);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = PathBuf::from("./out_qwen4_e8");
    let mut serve = false;
    let mut bench_decode_kernels = false;
    let mut bench_mtp = false;
    let mut profile_decode = false;
    let mut bench_breakdown = false;
    let mut bench_oracle = false;
    let mut trace_routing = false;
    let mut enable_mtp = true;
    let mut kv_host = false;
    let mut qsa = false;
    let mut qsa_probe_window = false;
    let mut ram_budget_mb = None;
    let mut requested_max_seq = None;
    let mut dump_awq_calib: Option<PathBuf> = None;
    let mut calib_tokens: Option<Vec<usize>> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                println!("Usage: qwen4_e8_engine --serve [--model-dir DIR] [--no-mtp] [--max-seq N] [--kv-host | --qsa]\n\
                          --max-seq N        Prompt + reply limit (default {DEFAULT_MAX_SEQ}, dense max {MAX_DENSE_SEQ})\n\
                          --qsa              Sparse KV with RAM or temporary file pages (default {DEFAULT_QSA_SEQ}, max {MAX_QSA_SEQ})\n\
                          --max-seq {EXPERIMENTAL_QSA_SEQ} Experimental QSA window; disables MTP and needs a larger KV budget\n\
                          --ram-budget-mb N  QSA page budget in MiB (default {DEFAULT_QSA_RAM_MB}); Q4_0 under pressure\n\
                          --qsa-probe-window Log full-window KV admission at startup, without allocating KV pages\n\
                          --kv-host          Legacy host-visible FP32 cache, only at or below {DEFAULT_MAX_SEQ}\n\
                          JSONL requests default to adaptive speculation (up to two drafts)");
                return;
            }
            "--model-dir" if i + 1 < args.len() => {
                model_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--serve" => {
                serve = true;
                i += 1;
            }
            "--bench-decode-kernels" => {
                bench_decode_kernels = true;
                i += 1;
            }
            "--bench-mtp" => {
                bench_mtp = true;
                i += 1;
            }
            "--profile-decode" => {
                profile_decode = true;
                i += 1;
            }
            "--bench-breakdown" => {
                bench_breakdown = true;
                i += 1;
            }
            "--bench-oracle" => {
                bench_oracle = true;
                i += 1;
            }
            "--bench-oracle-routing" => {
                trace_routing = true;
                i += 1;
            }
            "--no-mtp" => {
                enable_mtp = false;
                i += 1;
            }
            "--kv-host" => {
                kv_host = true;
                i += 1;
            }
            "--max-seq" => {
                requested_max_seq = Some(args.get(i + 1).map(String::as_str));
                i += 2;
            }
            "--qsa" => {
                qsa = true;
                i += 1;
            }
            "--qsa-probe-window" => {
                qsa_probe_window = true;
                i += 1;
            }
            "--ram-budget-mb" => {
                ram_budget_mb = Some(args.get(i + 1).and_then(|s| s.parse::<usize>().ok())
                    .filter(|&n| n > 0 && n.checked_mul(1024 * 1024).is_some()).unwrap_or_else(|| {
                        eprintln!("--ram-budget-mb expects a positive MiB count");
                        std::process::exit(2);
                    }));
                i += 2;
            }
            "--dump-awq-calib" if i + 1 < args.len() => {
                dump_awq_calib = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--calib-tokens" if i + 1 < args.len() => {
                calib_tokens = Some(
                    args[i + 1]
                        .split(',')
                        .filter_map(|s| s.trim().parse::<usize>().ok())
                        .collect(),
                );
                i += 2;
            }
            other if !other.starts_with('-') => {
                model_dir = PathBuf::from(other);
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }
    if bench_oracle && (serve || bench_breakdown || dump_awq_calib.is_some() || calib_tokens.is_some()) {
        eprintln!("--bench-oracle is a standalone diagnostic mode");
        std::process::exit(2);
    }
    if trace_routing && !bench_oracle {
        eprintln!("--bench-oracle-routing requires --bench-oracle");
        std::process::exit(2);
    }
    if kv_host && (!serve || bench_breakdown || dump_awq_calib.is_some() || calib_tokens.is_some()) {
        eprintln!("--kv-host requires GPU --serve mode");
        std::process::exit(2);
    }
    if (requested_max_seq.is_some() || qsa) && (!serve || bench_breakdown || bench_decode_kernels || bench_mtp
        || bench_oracle || dump_awq_calib.is_some() || calib_tokens.is_some()) {
        eprintln!("--max-seq and --qsa require ordinary GPU --serve mode");
        std::process::exit(2);
    }
    if qsa && (kv_host || profile_decode) || !qsa && (ram_budget_mb.is_some() || qsa_probe_window) {
        eprintln!("--qsa is incompatible with --kv-host and --profile-decode; --ram-budget-mb and --qsa-probe-window require --qsa");
        std::process::exit(2);
    }
    let qsa_budget = qsa.then(|| ram_budget_mb.unwrap_or(DEFAULT_QSA_RAM_MB) * 1024 * 1024);
    let max_seq = match requested_max_seq {
        Some(value) => parse_max_seq(value, qsa).unwrap_or_else(|error| { eprintln!("{error}"); std::process::exit(2); }),
        None if qsa => DEFAULT_QSA_SEQ,
        None => DEFAULT_MAX_SEQ,
    };
    if max_seq == EXPERIMENTAL_QSA_SEQ {
        eprintln!("[QSA] Experimental 1M window: MTP disabled before weight loading; full admission depends on host backing capacity");
        enable_mtp = false;
    }
    if kv_host && max_seq > DEFAULT_MAX_SEQ {
        eprintln!("--kv-host is only for FP32 at or below {DEFAULT_MAX_SEQ}; expanded Q8 pages already have RAM backing");
        std::process::exit(2);
    }
    if profile_decode && (!serve || bench_breakdown || dump_awq_calib.is_some() || calib_tokens.is_some()) {
        eprintln!("--profile-decode requires GPU --serve mode");
        std::process::exit(2);
    }
    if bench_decode_kernels && (!serve || bench_breakdown || profile_decode || dump_awq_calib.is_some() || calib_tokens.is_some()) {
        eprintln!("--bench-decode-kernels requires GPU --serve without decode profiling or calibration");
        std::process::exit(2);
    }
    if bench_mtp && (serve || bench_oracle || bench_breakdown || !enable_mtp || dump_awq_calib.is_some() || calib_tokens.is_some()) {
        eprintln!("--bench-mtp is a standalone diagnostic mode and requires MTP weights");
        std::process::exit(2);
    }

    let gpu_runner = bench_breakdown || ((serve || bench_oracle || bench_mtp) && dump_awq_calib.is_none());
    use loader::q8_pack::PackMode;
    let pack_q8 = PackMode::from_flags(gpu_runner, std::env::var("QWEN4_Q8_PACK").ok().as_deref(),
        std::env::var("QWEN4_Q8_DN_PACK").ok().as_deref());
    if pack_q8 != PackMode::Off && !gpu_runner {
        eprintln!("QWEN4_Q8_PACK=all and QWEN4_Q8_DN_PACK=1 require the GPU runner (--serve, --bench-oracle, --bench-mtp or --bench-breakdown without calibration)");
        std::process::exit(2);
    }

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("No Vulkan GPU adapter found");

    let info = adapter.get_info();
    let adapter_limits = adapter.limits();
    eprintln!(
        "[GPU] {} ({:?}) | max_storage_binding={} MiB",
        info.name,
        info.backend,
        adapter_limits.max_storage_buffer_binding_size / (1024 * 1024),
    );

    let mut req_features = adapter.features() & wgpu::Features::SUBGROUP;
    if kv_host {
        if !adapter.features().contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS) {
            eprintln!("[GPU] Host KV requires MAPPABLE_PRIMARY_BUFFERS on this adapter");
            std::process::exit(2);
        }
        req_features |= wgpu::Features::MAPPABLE_PRIMARY_BUFFERS;
    }
    if bench_breakdown || bench_mtp {
        req_features |= adapter.features()
            & (wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES);
    }
    if profile_decode {
        if !adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            eprintln!("--profile-decode requires GPU timestamps on this adapter");
            std::process::exit(2);
        }
        req_features |= adapter.features()
            & (wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
    }
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("rx6800_device"),
            required_features: req_features,
            required_limits: adapter_limits.clone(),
            memory_hints: if qsa { wgpu::MemoryHints::MemoryUsage } else { wgpu::MemoryHints::Performance },
        },
        None,
    ))
    .expect("Failed to create wgpu device");

    let max_slab = (adapter_limits.max_storage_buffer_binding_size as u64).min(1536 * 1024 * 1024);
    let t_load = Instant::now();
    let mut upload = StartupUpload::new(&device).unwrap_or_else(|e| startup_error("Upload", e));
    let model = LoadedModel::load(&model_dir, &device, &queue, &mut upload, max_slab, pack_q8)
        .unwrap_or_else(|e| startup_error("Load", e));
    eprintln!(
        "[Load] {} tensors, {} VRAM slab(s), engram_mmap={} in {:.2}s",
        model.index.tensors.len(),
        model.slabs.len(),
        model.engram_mmap.is_some(),
        t_load.elapsed().as_secs_f64()
    );

    let bin_path = model_dir.join("qwen4_e8.bin");
    if bench_breakdown {
        let mut gpu_rt = GpuRunner::new(model, device, queue, bin_path, upload, enable_mtp, false, DEFAULT_MAX_SEQ, false, None, false)
            .unwrap_or_else(|e| startup_error("GpuRunner", e));
        gpu_rt.bench_breakdown();
        return;
    }
    if (serve || bench_oracle || bench_mtp) && dump_awq_calib.is_none() {
        let mut gpu_rt = GpuRunner::new(model, device, queue, bin_path, upload, enable_mtp, trace_routing, max_seq, kv_host, qsa_budget, bench_mtp)
            .unwrap_or_else(|e| startup_error("GpuRunner", e));
        if qsa_probe_window { gpu_rt.probe_qsa_window(); }
        if bench_mtp {
            jsonl_loop(|req, out| bench_mtp_gpu(&mut gpu_rt, req, out));
        } else if bench_oracle {
            jsonl_loop(|req, _| bench_oracle_gpu(&mut gpu_rt, req, trace_routing));
        } else if bench_decode_kernels {
            jsonl_loop(|req: KernelBenchRequest, out| {
                let KernelBenchRequest { request, verify_kernel } = req;
                gpu_rt.check_verifier_kernel(verify_kernel)?;
                let response = serve_gpu(&mut gpu_rt, request, out, kv_host, Some(verify_kernel), ServeTuning::default(),
                    &mut PrefixCache::new(false))?;
                Ok(KernelBenchResponse { response, verify_kernel })
            });
        } else {
            let mut prefix = PrefixCache::new(!qsa_probe_window && std::env::var("QWEN4_PREFIX_CACHE").as_deref() != Ok("0"));
            jsonl_loop_with_errors(|request: Result<ServeRequest, String>, out| {
                let result = request.and_then(|req| {
                    if req.profile_decode {
                        prefix.invalidate();
                        serve_gpu(&mut gpu_rt, req, out, kv_host, None, ServeTuning::default(), &mut PrefixCache::new(false))
                    } else {
                        serve_gpu(&mut gpu_rt, req, out, kv_host, None, ServeTuning::default(), &mut prefix)
                    }
                });
                prefix.finish(&mut gpu_rt, result.is_ok());
                gpu_rt.release_qsa_files();
                result
            });
        }
        return;
    }

    drop(upload);
    let mut runtime = Qwen4Runtime::new(model, device, queue, bin_path);
    let mut calib = dump_awq_calib.as_ref().map(|_| AwqCalibCollector::default());

    if let Some(tokens) = calib_tokens {
        let t0 = Instant::now();
        for (pos, &tok) in tokens.iter().enumerate() {
            let _ = runtime.forward_token(tok, pos, calib.as_mut()).expect("forward failed");
        }
        eprintln!("[Calib] Processed {} tokens in {:.2}s", tokens.len(), t0.elapsed().as_secs_f64());
    } else if serve {
        let stdin = io::stdin();
        let mut stdout = io::stdout();
        for line in stdin.lock().lines() {
            let line = match line {
                Ok(l) if !l.trim().is_empty() => l,
                _ => continue,
            };
            let req: ServeRequest = match serde_json::from_str(&line) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("[Serve] Bad JSON: {e}");
                    continue;
                }
            };
            if req.dump_hidden {
                if write_jsonl(&mut stdout, &serde_json::json!({"error": "dump_hidden requires GPU --serve"})).is_err() { return; }
                continue;
            }
            runtime.reset_state();
            let t0 = Instant::now();
            let mut last_logits = Vec::new();
            for (pos, &tok) in req.tokens.iter().enumerate() {
                last_logits = runtime
                    .forward_token(tok, pos, calib.as_mut())
                    .expect("prefill forward failed");
            }
            let mut generated = Vec::new();
            let mut cur_pos = req.tokens.len();
            for _ in 0..req.max_new_tokens {
                let next_tok = argmax(&last_logits);
                generated.push(next_tok);
                if req.stream && send_committed(&mut stdout, &[next_tok], None).is_err() { return; }
                if next_tok == 248044 || next_tok == 248046 {
                    break;
                }
                last_logits = runtime
                    .forward_token(next_tok, cur_pos, calib.as_mut())
                    .expect("decode forward failed");
                cur_pos += 1;
            }
            let resp = ServeResponse {
                generated_tokens: generated,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                prefix_reused: 0,
                max_seq: None,
                decode: None,
                kv_location: None,
                paged_kv: None,
                qsa: None,
                hidden_last: None,
            };
            writeln!(stdout, "{}", serde_json::to_string(&resp).unwrap()).unwrap();
            stdout.flush().unwrap();
        }
    } else {
        // Quick GPU kernel verification & benchmark on first available E8 expert
        let (t_name, t_meta) = runtime
            .model
            .index
            .tensors
            .iter()
            .find(|(_, m)| m.quant == "E8_HIGH" || m.quant == "E8_MED")
            .expect("No E8 expert tensor found")
            .clone();
        let m_rows = t_meta.shape[1];
        let k_cols = t_meta.shape[2];
        let x_host: Vec<f32> = (0..k_cols)
            .map(|idx| ((idx as f32 * 0.6180339) % 2.0) - 1.0)
            .collect();

        let t0 = Instant::now();
        let y = runtime
            .gpu_e8_expert_matvec(&t_name, 0, &x_host, 0.60)
            .expect("GPU E8 MatVec failed");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let preview: Vec<String> = y.iter().take(6).map(|v| format!("{v:.5}")).collect();
        println!(
            "[GPU Test] {} ({}) [{}x{}] in {:.2} ms | y[0..6]=[{}]",
            t_name,
            t_meta.quant,
            m_rows,
            k_cols,
            ms,
            preview.join(", ")
        );
    }

    if let (Some(path), Some(col)) = (dump_awq_calib, calib) {
        col.save_json(&path).expect("Failed to save AWQ calibration");
        eprintln!("[Calib] Saved AWQ calibration to {}", path.display());
    }
}
