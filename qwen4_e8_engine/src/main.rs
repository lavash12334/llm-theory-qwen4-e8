mod forward;
mod gpu_runner;
mod loader;

use forward::{AwqCalibCollector, Qwen4Runtime};
use gpu_runner::{GpuRunner, MAX_BATCH, MAX_SEQ};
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

#[derive(Serialize)]
struct ServeResponse {
    generated_tokens: Vec<usize>,
    elapsed_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    decode: Option<DecodeStats>,
}

#[derive(Default, Serialize)]
struct DecodeStats {
    ms: f64,
    ngram_proposed: usize,
    ngram_accepted: usize,
    mtp_proposed: usize,
    mtp_accepted: usize,
}

fn is_stop(token: usize) -> bool {
    matches!(token, 248044 | 248046)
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

fn serve_gpu(rt: &mut GpuRunner, req: ServeRequest) -> Result<ServeResponse, String> {
    let vocab = rt.model.index.tensors["model.language_model.embed_tokens.weight"].shape[0];
    if req.tokens.is_empty() || req.tokens.len() > MAX_SEQ {
        return Err(format!("Expected 1..={MAX_SEQ} input tokens"));
    }
    if req.tokens.iter().any(|&id| id >= vocab) {
        return Err(format!("Input token ID is outside vocabulary (size {vocab})"));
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
    if mtp_active {
        rt.device.poll(wgpu::Maintain::Wait);
    }

    let mut history = req.tokens;
    let mut generated = Vec::with_capacity(max_new);
    let mut pos = prompt_len;
    let mut stats = DecodeStats::default();
    let t_dec = Instant::now();
    'decode: while generated.len() < max_new {
        generated.push(next_tok);
        history.push(next_tok);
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
            batch[1] = rt.mtp_draft_gpu(next_tok, pos - 1, last_lane);
            n_drafts = 1;
        } else if mtp_active {
            // Even a step using the n-gram drafter must not leave a hole in MTP KV.
            rt.mtp_cache_gpu(&[next_tok], pos - 1, last_lane);
        }

        let batch = &batch[..1 + n_drafts];
        let preds = rt.verify_batch_gpu(batch, pos);
        let accepted = batch[1..].iter().zip(&preds).take_while(|(d, p)| d == p).count();
        if mtp_draft {
            stats.mtp_proposed += 1;
            stats.mtp_accepted += accepted;
            if req.speculation == Speculation::Auto && stats.mtp_proposed >= 8
                && stats.mtp_accepted * 3 < stats.mtp_proposed {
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
            rt.restore_linear_snap();
            last_lane = 0;
            if accepted != 0 {
                rt.prefill_batch_gpu(&batch[1..committed], pos + 1, false);
                last_lane = accepted - 1;
            }
        } else {
            last_lane = committed - 1;
        }
        next_tok = preds[accepted];
        pos += committed;
    }
    stats.ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let decoded = generated.len().saturating_sub(1); // First token comes from prefill.
    eprintln!(
        "[Serve] Decode: {} tok in {:.1} ms ({:.1} tok/s) | Total: {:.1} ms | MTP {}/{} | N-gram {}/{}",
        decoded, stats.ms, decoded as f64 * 1000.0 / stats.ms.max(0.001),
        elapsed_ms, stats.mtp_accepted, stats.mtp_proposed, stats.ngram_accepted, stats.ngram_proposed,
    );
    Ok(ServeResponse { generated_tokens: generated, elapsed_ms, decode: Some(stats) })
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
    let mut enable_mtp = true;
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
            "--no-mtp" => {
                enable_mtp = false;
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
    let model = LoadedModel::load(&model_dir, &device, &queue, max_slab).expect("Failed to load model");
    eprintln!(
        "[Load] {} tensors, {} VRAM slab(s), engram_mmap={} in {:.2}s",
        model.index.tensors.len(),
        model.slabs.len(),
        model.engram_mmap.is_some(),
        t_load.elapsed().as_secs_f64()
    );

    let bin_path = model_dir.join("qwen4_e8.bin");
    if bench_breakdown {
        let mut gpu_rt = GpuRunner::new(model, device, queue, bin_path, enable_mtp).expect("Failed to init GpuRunner");
        gpu_rt.bench_breakdown();
        return;
    }
    if serve && dump_awq_calib.is_none() {
        let mut gpu_rt = GpuRunner::new(model, device, queue, bin_path, enable_mtp).expect("Failed to init GpuRunner");
        let stdin = io::stdin();
        let mut stdout = io::stdout();
        for line in stdin.lock().lines() {
            let line = match line {
                Ok(l) if !l.trim().is_empty() => l,
                _ => continue,
            };
            let resp = serde_json::from_str(&line).map_err(|e| format!("Bad JSON: {e}"))
                .and_then(|req| serve_gpu(&mut gpu_rt, req));
            match resp {
                Ok(resp) => writeln!(stdout, "{}", serde_json::to_string(&resp).unwrap()).unwrap(),
                Err(error) => writeln!(stdout, "{}", serde_json::json!({"error": error})).unwrap(),
            }
            stdout.flush().unwrap();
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
