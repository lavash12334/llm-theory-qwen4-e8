# Qwen4-35B-A3B E8 + Engram (16 GB VRAM Inference & Streaming Converter)

High-density quantization and Vulkan/RDNA2 inference engine for **Qwen4-35B-A3B (`qwen4_moe`)**, engineered to fit into **16 GB VRAM (AMD Radeon RX 6800)** with **1.20 GiB KV-cache headroom** and **< 3 GB host RAM** during conversion.

## Architecture & Quantization

- **Mixed-Precision E8 Lattice (`E8_HIGH` + `E8_MED`):**
  - `E8_HIGH` (E8-24, ~3.51 bpe): `[-4, 3]` D8+1/2 projection, 6-bit micro-scales per 16 elements, FP16 row scale, CSR-24 outlier extraction. Applied to all 40 `down_proj` layers and critical edge `gate_up_proj` layers.
  - `E8_MED` (E8-20 Base-5, ~2.83 bpe): `[-2, 2]` + 1-bit `sub_gain_low` (`0.60`), packed 2 blocks into 5 bytes (20 bits/block), unpacked on GPU via `_divmod5_magic` (`mul_hi_u32(v, 0xCCCCCCCD) >> 2`).
  - **FWHT + AWQ:** Fast Walsh–Hadamard Transform orthogonalizes weights before E8 projection; optional `--awq-calib` scales channels by real activation RMS (`act_rms`).
- **Q8_0 (32-element blocks + FP16 scale):** `embed_tokens`, `lm_head`, `linear_attn.*`, `self_attn.*`, `shared_expert.*`, `hyper_connection.*`.
- **Lossless (`FP16` / `FP32` / `INT64`):** `mlp.gate.weight` routers, RMSNorms, `A_log`, `dt_bias`, and `ple.*` buffers.
- **Engram NVMe/RAM Streaming (`engram_table.bin`):** `layers.1` n-gram embedding shards (`0..127`) concatenated into a flat `mmap`-backed binary table (~41 GB).
- **Full 40-Layer `qwen4_moe` Forward Pass (`qwen4_e8_engine`):**
  - 30× `GatedDeltaNet` (`linear_attention`) + 10× GQA `self_attn` (16Q/2KV, partial RoPE `0.25`) + `layers.1.ple` (16-head n-gram lookup + dilated `conv1d`) + 4-stream `hyper_connection` + Top-8 MoE + `shared_expert`.

## Observed Benchmarks (AMD Radeon RX 6800, Vulkan)

| Kernel / Tensor | Shape | Precision | Cosine (vs FP32) | Speed |
|---|---|---|---|---|
| `layers.0.down_proj` (AWQ) | `2048 × 512` | `E8_HIGH` | `0.99530` | — |
| `layers.1.gate_up_proj` | `1024 × 2048` | `E8_HIGH` | `0.995+` | `0.054 ms/expert` (100-dispatch avg) |

## Repository Layout

- `convert_qwen4_e8.py` — Streaming shard converter (`--stream-hf` with background shard prefetching + `--resume`, or `--local-dir`).
- `hf_dl/` — Multi-connection Rust HTTP Range downloader (`hf_dl.exe`) designed for VPN split-tunneling.
- `qwen4_e8_engine/` — Rust + `wgpu` (Vulkan) inference engine with WGSL RDNA2 compute shaders (`fwht`, `e8_high_matvec`, `e8_med_matvec`, `q8_0_matvec`) and `--dump-awq-calib`.
- `chat_runner.py` — Interactive chat & AWQ calibration runner using `encoding_qwen4.py` (`Qwen4ChatEncoder`).
- `web_chat.py` + `web_chat/` — Offline browser chat for the same engine and local tokenizer.

### Local web chat

From the repository root, with the weights (`out_qwen4_e8` or `out_qwen4_e8_uncensored`) and a release engine already built, double-click **`start_chat.bat`** or run:

```powershell
.\.venv\Scripts\python.exe .\web_chat.py --qsa --max-seq 32768 --ram-budget-mb 4096
```

Open [127.0.0.1:8765](http://127.0.0.1:8765/). Use `--engine` to select a specific executable, `--model-dir` to pick a model directory, and `--port` if `8765` is taken. The first message loads the model (or click **Выгрузить модель** to release GPU memory without clearing the chat). Model (`out_qwen4_e8` / `out_qwen4_e8_uncensored`) and context window (`512` / `32k` / `128k`) can be switched directly in the sidebar. No data is sent to any external service.

Both `web_chat.py` and `chat_runner.py` default to `adaptive` speculation (up to 2 GPU MTP drafts, always target-verified) and the fast RDNA2 GPU preset (`QWEN4_Q8_TILED=all`, `QWEN4_E8_FAST=all`, `QWEN4_Q8_DN_PACK=1`, `QWEN4_Q8_PACK=all`, `QWEN4_E8_GATE_UP_TILE=1`, `QWEN4_E8_DOWN_TILE=1`, `QWEN4_E8_FUSE_DOWN_FWHT=1`).

The context selector switches between the **512-token** FP32 baseline (`43.67 tok/s` on RX 6800) and **32k / 128k** QSA sparse paged RAM KV-cache (`28–34.5 tok/s` decode, 2,051-row GPU pool + lazy RAM pages). Older complete turns are dropped automatically when the window fills; **Закреплённые факты** (up to `1024` tokens) stay pinned in context. **Рассуждения Qwen** supports `off`, `low`, `high`, and `xhigh` (the native `Qwen4ChatEncoder` template does not define a `medium` tier).

### Opt-in expanded context

Use a separate build to preserve the verified 512-token release. Check for existing inference processes and the live web chat, and do not start a second engine.

```powershell
$build = Join-Path $env:TEMP 'opencode\qwen4-paged-kv-local'
cargo build --release --offline --locked --manifest-path .\qwen4_e8_engine\Cargo.toml --target-dir $build
if ($LASTEXITCODE -ne 0) { throw 'Build failed' }
.\.venv\Scripts\python.exe -c "from bench_mtp import preflight; preflight(print)"
if ($LASTEXITCODE -ne 0) { throw 'GPU isolation not confirmed' }
.\.venv\Scripts\python.exe .\chat_runner.py --engine (Join-Path $build 'release\qwen4_e8_engine.exe') --max-seq 2048
```

Use the same `--max-seq 2048` flag with `web_chat.py`, or pass `--serve --max-seq 2048` directly to the engine. At 512 or below the engine keeps the FP32 cache; 513–2048 uses dense attention over 64-token paged Q8_0. Fully committed pages are backed by process RAM while the active prefix stays on the GPU (23.375 MiB at 2048 with MTP). This is not GPU eviction. The final JSONL reply reports `paged_kv` metrics. Quantization can change greedy IDs relative to FP32.

For experimental sparse QSA in the web chat, pass `--qsa --max-seq 32768 --ram-budget-mb 4096` with the isolated `--engine`. Direct JSONL clients can pass the same flags with `--serve`. `--qsa` defaults to 32,768, accepts 2049–131,072 as configuration values, and uses lazy RAM pages with a shared 2,051-row GPU pool. It uploads only selected misses; it does not read the full cold KV cache over PCIe. The final JSONL `qsa` report includes page and transfer counters. The server checks the reported window on the first streamed token and final reply; archived default binaries still work without the new flags.

Neither expanded mode combines with `--kv-host`; QSA also excludes decode profiling. The 32k/128k settings are not a claim of model validation at those lengths; see [HANDOFF.md](HANDOFF.md) for the tested context and throughput.

## Quick Start

### 1. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 2. Build Rust tools (`hf_dl` & `qwen4_e8_engine`)
```bash
cd hf_dl && cargo build --release && copy target\release\hf_dl.exe ..
cd ../qwen4_e8_engine && cargo build --release
```

### 3. Stream-convert `Qwen/Qwen4-35B-A3B`
```bash
python -u convert_qwen4_e8.py \
  --stream-hf Qwen/Qwen4-35B-A3B \
  --out-dir ./out_qwen4_e8 \
  --sigma-thresh 3.8 --sub-gain 0.60 --dl-workers 8 --resume
```

### 4. Run inference & collect real AWQ calibration
```bash
python chat_runner.py \
  --model-dir ./out_qwen4_e8 \
  --dump-awq-calib ./awq_calib.json
```

### 5. Re-pack with real AWQ calibration (optional)

The converter can produce AWQ-scaled weights, but the current inference engine does not yet apply the inverse activation scales. The `out_qwen4_e8` chat/benchmark pack is not AWQ-calibrated. Repacking alone is not a supported quality upgrade; runtime support and a held-out quality comparison are still needed.

```bash
python -u convert_qwen4_e8.py \
  --stream-hf Qwen/Qwen4-35B-A3B \
  --out-dir ./out_qwen4_e8_awq \
  --awq-calib ./awq_calib.json \
  --sigma-thresh 3.8 --sub-gain 0.60
```
