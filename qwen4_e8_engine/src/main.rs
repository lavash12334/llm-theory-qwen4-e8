mod forward;
mod gpu_runner;
mod loader;

use forward::{AwqCalibCollector, Qwen4Runtime};
use gpu_runner::{GpuRunner, RoutingStats, MAX_BATCH, MAX_SEQ, STOP_TOKENS};
use loader::LoadedModel;
use serde::{Deserialize, Serialize};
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
    #[serde(default = "default_mtp_depth")]
    mtp_depth: usize,
    #[serde(default)]
    stream: bool,
}

#[derive(Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Speculation {
    #[default]
    Auto,
    Off,
    Ngram,
    Mtp,
}

fn default_max_new() -> usize {
    64
}

fn default_mtp_depth() -> usize {
    1
}

#[derive(Serialize)]
struct ServeResponse {
    generated_tokens: Vec<usize>,
    elapsed_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    decode: Option<DecodeStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    kv_location: Option<&'static str>,
}

#[derive(Serialize)]
struct ServeChunk<'a> {
    event: &'static str,
    tokens: &'a [usize],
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

fn send_committed(out: &mut dyn Write, tokens: &[usize]) -> Result<(), String> {
    if tokens.is_empty() { return Ok(()); }
    write_jsonl(out, &ServeChunk { event: "tokens", tokens }).map_err(|e| e.to_string())
}

fn serve_gpu(rt: &mut GpuRunner, req: ServeRequest, out: &mut dyn Write, kv_host: bool) -> Result<ServeResponse, String> {
    let vocab = rt.model.index.tensors["model.language_model.embed_tokens.weight"].shape[0];
    if req.tokens.is_empty() || req.tokens.len() > MAX_SEQ {
        return Err(format!("Expected 1..={MAX_SEQ} input tokens"));
    }
    if req.tokens.iter().any(|&id| id >= vocab) {
        return Err(format!("Input token ID is outside vocabulary (size {vocab})"));
    }
    if !(1..MAX_BATCH).contains(&req.mtp_depth) {
        return Err(format!("mtp_depth must be in 1..={}", MAX_BATCH - 1));
    }
    if req.speculation == Speculation::Mtp && !rt.has_mtp() {
        return Err("MTP weights are not loaded".into());
    }
    let mut mtp_active = rt.has_mtp() && matches!(req.speculation, Speculation::Mtp | Speculation::Auto);
    let ngram_active = matches!(req.speculation, Speculation::Ngram | Speculation::Auto);
    let max_new = req.max_new_tokens.min(MAX_SEQ - req.tokens.len());
    let t0 = Instant::now();
    rt.reset_state();

    let mut next_tok = 0;
    let mut last_lane = 0;
    let prompt_len = req.tokens.len();
    for (i, chunk) in req.tokens.chunks(MAX_BATCH).enumerate() {
        let pos = i * MAX_BATCH;
        let end = pos + chunk.len();
        let preds = rt.prefill_batch_gpu(chunk, pos, end == prompt_len);
        if end == prompt_len {
            next_tok = *preds.last().unwrap();
            last_lane = chunk.len() - 1;
        }
        if mtp_active {
            // Row t of the draft cache sees target hidden[t] and input token[t+1].
            rt.mtp_cache_gpu(&req.tokens[pos + 1..(end + 1).min(prompt_len)], pos, 0);
        }
    }
    // This prediction comes from target prefill, before any speculative work.
    let mut sent = 0;
    if req.stream && max_new > 0 {
        send_committed(out, &[next_tok])?;
        sent = 1;
    }
    if mtp_active {
        rt.device.poll(wgpu::Maintain::Wait);
    }

    let mut history = req.tokens;
    let mut generated = Vec::with_capacity(max_new);
    let mut pos = prompt_len;
    let mut stats = DecodeStats { mtp_depth: req.mtp_depth, ..DecodeStats::default() };
    let t_dec = Instant::now();
    'decode: while generated.len() < max_new {
        generated.push(next_tok);
        history.push(next_tok);
        if req.stream && sent < generated.len() {
            // Send only verified drafts and the target prediction, in order.
            send_committed(out, &generated[sent..])?;
            sent = generated.len();
        }
        if is_stop(next_tok) || generated.len() == max_new { break; }

        let limit = (max_new - generated.len()).min(MAX_BATCH - 1);
        let mut batch = [next_tok; MAX_BATCH];
        let mut n_drafts = 0;
        if ngram_active {
            let draft = ngram_draft(&history, limit);
            n_drafts = draft.len();
            batch[1..1 + n_drafts].copy_from_slice(draft);
        }
        let mtp_draft = mtp_active && n_drafts == 0;
        if mtp_draft {
            let depth = req.mtp_depth.min(limit);
            n_drafts = rt.mtp_draft_gpu(next_tok, pos - 1, last_lane, &mut batch[1..1 + depth]);
        } else if mtp_active {
            // Even a step using the n-gram drafter must not leave a hole in MTP KV.
            rt.mtp_cache_gpu(&[next_tok], pos - 1, last_lane);
        }

        let batch = &batch[..1 + n_drafts];
        let preds = rt.verify_batch_gpu(batch, pos);
        stats.verify_cycles += 1;
        let accepted = batch[1..].iter().zip(&preds).take_while(|(d, p)| d == p).count();
        if mtp_draft {
            stats.mtp_proposed += n_drafts;
            stats.mtp_accepted += accepted;
            for n in &mut stats.mtp_proposed_by_depth[..n_drafts] { *n += 1; }
            for n in &mut stats.mtp_accepted_by_depth[..accepted] { *n += 1; }
            // Judge the first draft separately from lower-confidence proposals.
            let p = stats.mtp_proposed_by_depth[0];
            let a = stats.mtp_accepted_by_depth[0];
            if req.speculation == Speculation::Auto && p >= 8 && a * 3 < p {
                mtp_active = false;
            }
        } else {
            stats.ngram_proposed += n_drafts;
            stats.ngram_accepted += accepted;
        }

        let committed = 1 + accepted;
        for &tok in &batch[1..committed] {
            generated.push(tok);
            history.push(tok);
            if is_stop(tok) { break 'decode; }
        }
        if generated.len() == max_new { break; }

        if mtp_active {
            rt.mtp_cache_gpu(&batch[1..committed], pos, 0);
        }
        if committed < batch.len() {
            stats.partial_rollbacks += usize::from(accepted > 0);
            rt.restore_linear_snap(accepted);
        }
        last_lane = accepted;
        next_tok = preds[accepted];
        pos += committed;
    }
    if req.stream {
        // An accepted draft can itself end the reply, without another cycle.
        send_committed(out, &generated[sent..])?;
    }
    stats.ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let decoded = generated.len().saturating_sub(1); // First token comes from prefill.
    eprintln!(
        "[Serve] Decode: {} tok in {:.1} ms ({:.1} tok/s) | Total: {:.1} ms | MTP {}/{} | N-gram {}/{}",
        decoded, stats.ms, decoded as f64 * 1000.0 / stats.ms.max(0.001),
        elapsed_ms, stats.mtp_accepted, stats.mtp_proposed, stats.ngram_accepted, stats.ngram_proposed,
    );
    Ok(ServeResponse {
        generated_tokens: generated, elapsed_ms, decode: Some(stats),
        kv_location: kv_host.then_some("host"),
    })
}

// Replay a known greedy continuation through the actual target verifier. The
// first output is checked after prefill, but is not counted in the timed pass.
fn bench_oracle_gpu(rt: &mut GpuRunner, req: OracleRequest, trace_routing: bool) -> Result<OracleResponse, String> {
    let OracleRequest { tokens, known_output, batch_size, skip_snapshots } = req;
    if !(1..=MAX_BATCH).contains(&batch_size) {
        return Err(format!("batch_size must be in 1..={MAX_BATCH}"));
    }
    if tokens.is_empty() || known_output.len() < 2 || tokens.len().saturating_add(known_output.len()) > MAX_SEQ {
        return Err(format!("Expected a nonempty prompt, at least two known output tokens and at most {MAX_SEQ} total tokens"));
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
        let preds = rt.prefill_batch_gpu(chunk, pos, last);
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
        };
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
        let legacy: ServeRequest = serde_json::from_str(r#"{"tokens":[9]}"#).unwrap();
        assert!(!legacy.stream);
        let streaming: ServeRequest = serde_json::from_str(r#"{"tokens":[9],"stream":true}"#).unwrap();
        assert!(streaming.stream);
        let mut out = Vec::new();
        send_committed(&mut out, &[8]).unwrap();
        send_committed(&mut out, &[]).unwrap();
        send_committed(&mut out, &[9, STOP_TOKENS[0]]).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert_eq!(text, "{\"event\":\"tokens\",\"tokens\":[8]}\n{\"event\":\"tokens\",\"tokens\":[9,248044]}\n");
    }
}

fn jsonl_loop<Req: serde::de::DeserializeOwned, Resp: Serialize>(mut run: impl FnMut(Req, &mut dyn Write) -> Result<Resp, String>) {
    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) if !l.trim().is_empty() => l,
            _ => continue,
        };
        let resp = serde_json::from_str(&line).map_err(|e| format!("Bad JSON: {e}"))
            .and_then(|req| run(req, &mut stdout));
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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = PathBuf::from("./out_qwen4_e8");
    let mut serve = false;
    let mut bench_breakdown = false;
    let mut bench_oracle = false;
    let mut trace_routing = false;
    let mut enable_mtp = true;
    let mut kv_host = false;
    let mut dump_awq_calib: Option<PathBuf> = None;
    let mut calib_tokens: Option<Vec<usize>> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" if i + 1 < args.len() => {
                model_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--serve" => {
                serve = true;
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

    let gpu_runner = bench_breakdown || ((serve || bench_oracle) && dump_awq_calib.is_none());
    let pack_deltanet = std::env::var("QWEN4_Q8_DN_PACK").as_deref() == Ok("1");
    if pack_deltanet && !gpu_runner {
        eprintln!("QWEN4_Q8_DN_PACK=1 requires --serve, --bench-oracle, or --bench-breakdown without calibration");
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
    if bench_breakdown {
        req_features |= adapter.features()
            & (wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES);
    }
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("rx6800_device"),
            required_features: req_features,
            required_limits: adapter_limits.clone(),
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .expect("Failed to create wgpu device");

    let max_slab = (adapter_limits.max_storage_buffer_binding_size as u64).min(1536 * 1024 * 1024);
    let t_load = Instant::now();
    let model = LoadedModel::load(&model_dir, &device, &queue, max_slab, pack_deltanet).expect("Failed to load model");
    eprintln!(
        "[Load] {} tensors, {} VRAM slab(s), engram_mmap={} in {:.2}s",
        model.index.tensors.len(),
        model.slabs.len(),
        model.engram_mmap.is_some(),
        t_load.elapsed().as_secs_f64()
    );

    let bin_path = model_dir.join("qwen4_e8.bin");
    if bench_breakdown {
        let mut gpu_rt = GpuRunner::new(model, device, queue, bin_path, enable_mtp, false, false).expect("Failed to init GpuRunner");
        gpu_rt.bench_breakdown();
        return;
    }
    if (serve || bench_oracle) && dump_awq_calib.is_none() {
        let mut gpu_rt = GpuRunner::new(model, device, queue, bin_path, enable_mtp, trace_routing, kv_host).expect("Failed to init GpuRunner");
        if bench_oracle {
            jsonl_loop(|req, _| bench_oracle_gpu(&mut gpu_rt, req, trace_routing));
        } else {
            jsonl_loop(|req, out| serve_gpu(&mut gpu_rt, req, out, kv_host));
        }
        return;
    }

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
                if req.stream && send_committed(&mut stdout, &[next_tok]).is_err() { return; }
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
                decode: None,
                kv_location: None,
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
