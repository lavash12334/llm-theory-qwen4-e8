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

From the repository root, with the weights and a release engine already built:

```powershell
.\.venv\Scripts\python.exe .\web_chat.py
```

Open [127.0.0.1:8765](http://127.0.0.1:8765/). Use `--engine` to select a specific executable, and `--port` if that port is already taken. The first message loads the model. Enter `exit` in an existing console chat first. **Выгрузить модель** releases the web chat's GPU memory without clearing the browser transcript. No assets, prompts or answers are sent to a service.

The engine's **512-token window includes both input and output**. The reply can use all remaining space. The chat drops oldest complete turns from the model's input, not from the transcript, and shows the actual token counts. **Продолжить** appends to a clipped reply. If the full prefix doesn't fit, it continues from the tail; that is not the same as extending the context window. Short pinned facts are included even when history is dropped.

Build the current engine for live output: the web chat displays confirmed tokens as they arrive and shows time to first token (including model loading on a cold start). **Рассуждения Qwen** (off by default) requests `reasoning_effort="low"` and shows the model's reasoning separately. It shares the same 512-token window with the answer.

**KV-кэш в ОЗУ** is experimental and off by default. It requests a host-visible Vulkan allocation for the attention cache (about 22 MiB with MTP); weights and DeltaNet state stay on the GPU path. This does not increase the context window. Unload the model before changing the setting.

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
