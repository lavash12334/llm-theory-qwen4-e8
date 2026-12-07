mod forward;
mod gpu_runner;
mod loader;

use forward::{AwqCalibCollector, Qwen4Runtime};
use gpu_runner::GpuRunner;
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
}

fn default_max_new() -> usize {
    64
}

#[derive(Serialize)]
struct ServeResponse {
    generated_tokens: Vec<usize>,
    elapsed_ms: f64,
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

    let req_features = adapter.features() & wgpu::Features::SUBGROUP;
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
        let mut gpu_rt = GpuRunner::new(model, device, queue, bin_path).expect("Failed to init GpuRunner");
        gpu_rt.bench_breakdown();
        return;
    }
    if serve && dump_awq_calib.is_none() {
        let mut gpu_rt = GpuRunner::new(model, device, queue, bin_path).expect("Failed to init GpuRunner");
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
            gpu_rt.reset_state();
            let t0 = Instant::now();
            let mut next_tok = 0usize;
            let mut pos = 0usize;
            for chunk in req.tokens.chunks(4) {
                let preds = gpu_rt.forward_batch_gpu(chunk, pos);
                next_tok = *preds.last().unwrap();
                pos += chunk.len();
            }
            let mut history = req.tokens.clone();
            let mut generated = Vec::new();
            let mut cur_pos = req.tokens.len();
            let t_dec = Instant::now();
            let mut mtp_tries = 0usize;
            let mut mtp_hits = 0usize;
            while generated.len() < req.max_new_tokens {
                if next_tok == 248044 || next_tok == 248046 {
                    generated.push(next_tok);
                    break;
                }
                let rem = req.max_new_tokens - generated.len() - 1;
                if rem == 0 {
                    generated.push(next_tok);
                    break;
                }
                // 1) Draft up to 3 tokens via N-gram suffix lookup, or 1 token via MTP (adaptive)
                let mut drafts: Vec<usize> = Vec::new();
                let max_d = rem.min(3);
                history.push(next_tok);
                'ngram: for n in [3usize, 2usize] {
                    if history.len() <= n + 1 { continue; }
                    let pat = &history[history.len() - n..];
                    for i in (0..history.len() - n - 1).rev() {
                        if &history[i..i + n] == pat {
                            let avail = (history.len() - 1 - (i + n)).min(max_d);
                            if avail > 0 {
                                drafts.extend_from_slice(&history[i + n..i + n + avail]);
                                break 'ngram;
                            }
                        }
                    }
                }
                let mut used_mtp = false;
                if drafts.is_empty() && gpu_rt.has_mtp() && (mtp_tries < 6 || mtp_hits * 3 >= mtp_tries) {
                    if let Some(d0) = gpu_rt.mtp_draft_gpu(next_tok, cur_pos) {
                        drafts.push(d0);
                        used_mtp = true;
                        mtp_tries += 1;
                    }
                }

                // 2) Verify [next_tok, drafts...] in ONE batched GPU pass
                let mut batch = Vec::with_capacity(1 + drafts.len());
                batch.push(next_tok);
                batch.extend_from_slice(&drafts);
                let preds = gpu_rt.forward_batch_gpu(&batch, cur_pos);

                generated.push(next_tok);
                cur_pos += 1;

                let mut all_accepted = true;
                for i in 0..drafts.len() {
                    if preds[i] == drafts[i] {
                        if used_mtp && i == 0 { mtp_hits += 1; }
                        generated.push(drafts[i]);
                        history.push(drafts[i]);
                        cur_pos += 1;
                        if drafts[i] == 248044 || drafts[i] == 248046 || generated.len() >= req.max_new_tokens {
                            all_accepted = false;
                            if i + 1 < drafts.len() {
                                gpu_rt.restore_linear_snap();
                                let _ = gpu_rt.forward_batch_gpu(&drafts[..i + 1], cur_pos - (i + 1));
                            }
                            next_tok = 248046;
                            break;
                        }
                    } else {
                        all_accepted = false;
                        next_tok = preds[i];
                        gpu_rt.restore_linear_snap();
                        if i > 0 {
                            let _ = gpu_rt.forward_batch_gpu(&drafts[..i], cur_pos - i);
                        }
                        break;
                    }
                }
                if all_accepted {
                    next_tok = *preds.last().unwrap();
                }
                if next_tok == 248044 || next_tok == 248046 {
                    if generated.len() < req.max_new_tokens && *generated.last().unwrap() != next_tok {
                        generated.push(next_tok);
                    }
                    break;
                }
            }
            let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[Serve] Decode: {} tok in {:.1} ms ({:.1} tok/s) | Total: {:.1} ms",
                generated.len(),
                dec_ms,
                (generated.len() as f64) * 1000.0 / dec_ms.max(0.001),
                t0.elapsed().as_secs_f64() * 1000.0
            );
            let resp = ServeResponse {
                generated_tokens: generated,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
            writeln!(stdout, "{}", serde_json::to_string(&resp).unwrap()).unwrap();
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
