# Qwen4-35B-A3B (`qwen4_moe`) RX 6800 Inference Engine — Handoff

## 1. Цель проекта
Запуск **Qwen4-35B-A3B** на **AMD Radeon RX 6800 (16 GB VRAM, Vulkan через `wgpu 24.0.5`)** со скоростью **>= 50 tok/s** за счёт квантизации `E8` + `Q8_0`, 1-submit GPU pipeline, батчинга (`B = 1..4`) и спекулятивного декодирования (MTP + N-gram).

---

## 2. Что уже готово и проверено

### Модель и данные (`c:\LLM_theory\out_qwen4_e8\`)
- **`qwen4_e8.bin` (`14.645 GiB`) + `qwen4_e8.index.json`**: полностью сконвертирована (`974` тензора) скриптом `convert_qwen4_e8.py` и уплотнена `compact_qwen4_e8.py`.
  - В VRAM помещаются `10` slab-буферов по `1536 MiB` (`gpu_end_offset = 14.142 GiB`).
  - `embed_tokens.weight` вынесен в конец файла и читается с CPU.
- **`engram_table.bin` (`38.15 GiB`)**: mmap с диска/RAM для PLE слоя 1.
- **`mtp_e8.bin` (`346.5 MiB`) + `mtp_e8.index.json`**: извлечены и квантованы все `31` тензор `mtp.*` скриптом `extract_mtp.py` из шардов `c:\LLM_theory\_mtp_cache\model-00031..00033.safetensors` (`53.5 MiB` dense `Q8_0`, `1.1 MiB` `FP16`, `292 MiB` эксперты `E8_HIGH`/`E8_MED`).

### Движок (`c:\LLM_theory\qwen4_e8_engine\`)
- **`src/loader.rs`**: загрузка `10` VRAM slabs (`14.142 GiB`) + `engram_mmap` + опциональный `engram_table` (`#[serde(default)]`) для загрузки `mtp_e8.index.json`.
- **`src/shaders/gpu_q8.wgsl`**:
  - Коалесцированные `Q8_0` MatVec (`q8_matvec_state`, `q8_matvec_1row`, `q8_matvec_small_m`, `q8_matvec_multi`), `fp_matvec_state`, `argmax_state`.
  - **Критический фикс Wave32/Wave64 для AMD RDNA2 Vulkan:** драйвер AMD на RX 6800 запускает compute-шейдеры в **Wave32 (`subgroup_size = 32`)**, поэтому редукция через `subgroupAdd` дополнена объединением 2 подгрупп через `sg_red` при `sg_size == 32u`.
  - **Критический фикс LDS occupancy:** `smem_x` установлен в `2048` (`8 KB` LDS вместо `32 KB`), что ускорило `lm_head` с `11.33 ms` до `~3.06 ms`.
  - Поддержка батча `B = 1..4` (`OFF_BATCH_SIZE = 1560576u`, `BATCH_STRIDE = 128000u`, `OFF_LOGITS = 512000u`) — веса читаются 1 раз на весь батч.
  - Фьюз `do_silu` (старший бит `k_cols`) в `q8_matvec_1row`, убравший `81` отдельный dispatch `SiluInplace`.
- **`src/shaders/gpu_e8.wgsl`**:
  - 1-submit 8-expert batched MoE (`fwht_batch`, `e8_moe_gate_up_8`, `e8_moe_down_8`, `moe_reduce_8`) с поддержкой батча `B = 1..4` через `wid.y` / `wid.z`.
- **`src/shaders/gpu_layers.wgsl`**:
  - Все слойные операции (`hc_norm_div` с фьюзом `HyperAdd`, `hc_mix`, `hyper_add`, `ple_layer_1_combine`, `deltanet_conv1d`, `deltanet_ssm`, `full_attn_qk_rope`, `full_attn_gqa`, `router_topk_8`, `swiglu_batch`, `sh_swiglu`, `sh_scale`, `mtp_pre_fc`, `mtp_repeat_hyper`).
  - `linear_state` переведён в **упакованный `f16` (`array<u32>`, `33.0 MiB` вместо `65.9 MiB`)** с парной обработкой каналов/голов без гонок; добавлен буфер отката `linear_state_snap` (`33.0 MiB`) для спекулятивного декодирования.
  - `kv_cache` уменьшен до `max_seq = 512` (`11` слоёв с учётом MTP = `22 MiB` вместо `40 MiB`).
  - `hc_norm_div`, `hc_mix`, `full_attn_qk_rope`, `full_attn_gqa`, `router_topk_8`, `swiglu_batch`, `sh_swiglu`, `sh_scale` распараллелены по `wid.y`/`wid.z` для батча `B = 1..4`.
- **`src/gpu_runner.rs`**:
  - 1-submit 40-слойный пайплайн (`1050` ops, `84.5 MiB` `fp_weights` в `f16`).
  - Автоматическая загрузка `mtp_e8.bin` в `slab10` (`53.5 MiB` dense `Q8_0`) + динамическая подгрузка 8 активных экспертов MTP в `slab11` (`12 MiB`).
  - Методы: `forward_batch_gpu(&[usize], pos)`, `forward_token_gpu(tok, pos)`, `mtp_draft_gpu(tok, pos)`, `restore_linear_snap()`, `bench_breakdown()`.
- **`src/main.rs`**:
  - `--serve`: 4-токеновый батчевый префилл (`req.tokens.chunks(4)`).
  - Спекулятивное декодирование: N-gram Suffix Lookup (до 3 драфт-токенов за `~0.001 ms`) + адаптивный fallback на `mtp_draft_gpu` + батчевая верификация `B = 1..4` с откатом `linear_state_snap`.
- **`chat_runner.py` + `encoding_qwen4.py`**: чат-раннер на базе `Qwen4ChatEncoder` и `qwen4_e8_engine.exe --serve`.

---

## 3. Актуальные замеры (после последнего `cargo build --release`)

Из прогона `qwen4_e8_engine.exe --model-dir ..\out_qwen4_e8 --bench-breakdown`:
```text
[Load] 974 tensors, 10 VRAM slab(s), engram_mmap=true in 24.4s
[GpuRunner] Compiled 1-submit 40-layer pipeline (1050 ops, 84.5 MiB fp_weights)
[MTP] Loaded 1-layer speculative head into VRAM (53.5 MiB dense + 12 MiB active MoE)
[Bench] Q8Matvec (non-lm_head)         |  402 ops |  17.37 ms
[Bench] Q8Matvec (lm_head)             |    1 ops |   3.06 ms
[Bench] FpMatvec (gate/hc)             |   82 ops |   1.66 ms
[Bench] E8 GateUp8 (40x8)              |   40 ops |   2.96 ms
[Bench] E8 Down8 (40x8)                |   40 ops |   2.80 ms
[Bench] LayerOps (HC/DN/FA/SwiGLU)     |  564 ops |  10.54 ms
[Batch B=1]  37.44 ms (26.7 tok/s if all accepted)
[Batch B=2]  43.45 ms (46.0 tok/s if all accepted)
[Batch B=3]  50.34 ms (59.6 tok/s if all accepted)
[Batch B=4]  58.20 ms (68.7 tok/s if all accepted)
[MTP] Draft latency: 10.17 ms/tok | Match rate: 0/20 (0.0%)
```
Связность проверена через `chat_runner.py`:
- `"What is 2+2?"` -> `2 + 2 = **4**`
- `"Repeat this exact sentence 4 times: Fast GPUs make AI inference fly."` -> точный повтор 4 раза.

---

## 4. Что осталось сделать для стабильных >= 50 tok/s

1. **Починить match rate MTP (`mtp_draft_gpu` сейчас даёт 0–10% попаданий):**
   - Проверить точный граф `mtp.*` по оригинальной реализации Qwen4 (`transformers` / конфиг модели):
     - У `mtp.pre_fc_norm_hidden.weight` форма `[8192]`, а у `mtp.fc_hidden.weight` форма `[2048, 2048]`. Все 4 чанка `[4, 2048]` обучены по-разному (`means: -0.184, -0.199, -0.008, -0.951`).
     - Нужно выяснить, как именно `[8192]` сворачивается в `[2048]` (проверить `rms_norm` по всей длине 8192 vs по 2048 + линейная комбинация / `hyper_connection_mixer` / какой именно hidden state подаётся в `mtp`, и не забывать заполнять `mtp` KV-cache на каждом токене префилла без пропусков).
     - Также проверить, используются ли `mtp.layers.0.self_attn.indexer.*` (`index_qk_proj`, `q_layernorm`, `k_layernorm`) или при коротком контексте это обычный GQA.
2. **Ускорить `mtp_draft_gpu` (с `10.17 ms` до `~3–4 ms`):**
   - Сейчас `mtp_draft_gpu` делает 2 отдельных `queue.submit` и копирует `~9.6 MB` экспертов через `queue.write_buffer` каждый раз.
   - Вместо 14.1 GiB+65 MiB впритык можно держать 8/16 горячих экспертов или убрать лишний `poll` между pre и post (или использовать `staging` ring-buffer).
3. **Ускорить базовый forward pass (`B=1: 37.4 ms`, `B=4: 58.2 ms`):**
   - Около `~20 ms` из `37.4 ms` — это накладные расходы **1050 Vulkan UAV barriers** внутри одного `ComputePass` в `wgpu` (каждый `dispatch_workgroups`, пишущий в `state`, ставит барьер).
   - Главные кандидаты на дальнейший фьюз/ускорение:
     - Фьюзить мелкие шейдеры (`RouterTopk8` + `FpMatvec(gate)`, `ShSwiglu` + `ShScale`, `HcMix` + следующий matvec) или выносить батчевые проходы `B=4..8` (тогда `B=4` при 70–80% acceptance или N-gram даёт `60–70+ tok/s`).
     - Для `deltanet_ssm`: при `B=4` цикл `for b in 0..bs` работает последовательно по `32` workgroups; можно поднять occupancy или делать `B=6..8` для N-gram.

---

## 5. Полезные команды

```powershell
# Сборка
cd c:\LLM_theory\qwen4_e8_engine
cargo build --release

# Профилирование по категориям + B=1..4 + MTP
.\target\release\qwen4_e8_engine.exe --model-dir ..\out_qwen4_e8 --bench-breakdown

# Тест через chat_runner.py
cd c:\LLM_theory
.\.venv\Scripts\python.exe .\chat_runner.py --prompt "What is 2+2?" --max-new-tokens 32
```
