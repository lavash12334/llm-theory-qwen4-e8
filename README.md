# Qwen4-35B-A3B E8 + Engram (инференс в 16 ГБ VRAM и потоковый конвертер)

Квантование высокой плотности и движок инференса на Vulkan/RDNA2 для **Qwen4-35B-A3B (`qwen4_moe`)**, созданный специально под **16 ГБ VRAM (AMD Radeon RX 6800)** и **16 ГБ ОЗУ** (полная модель со всеми весами весит `~14.14 GiB` и помещается в видеопамять с запасом под KV-кэш).

## Архитектура и квантование

- **Смешанная решётка E8 (`E8_HIGH` + `E8_MED`):**
  - `E8_HIGH` (E8-24, ~3.51 бит/элемент): проекция D8+1/2 в `[-4, 3]`, 6-битные микрошкалы на каждые 16 элементов, построчный FP16-масштаб и извлечение выбросов CSR-24. Применяется ко всем 40 слоям `down_proj` и критическим `gate_up_proj`.
  - `E8_MED` (E8-20 Base-5, ~2.83 бит/элемент): `[-2, 2]` + 1 бит `sub_gain_low` (`0.60`), упаковка по 2 блока в 5 байт (20 бит/блок), распаковка на GPU через `_divmod5_magic`.
  - **FWHT + AWQ:** быстрое преобразование Уолша–Адамара ортогонализует веса перед проекцией E8; поддерживается калибровка `--awq-calib`.
- **Q8_0 (блоки по 32 элемента + FP16-масштаб):** `embed_tokens`, `lm_head`, `linear_attn.*`, `self_attn.*`, `shared_expert.*`, `hyper_connection.*`.
- **Без потерь (`FP16` / `FP32` / `INT64`):** роутеры `mlp.gate.weight`, RMSNorm, `A_log`, `dt_bias`, буферы `ple.*`.
- **Потоковый Engram с NVMe (`engram_table.bin`):** n-граммные эмбеддинги `layers.1` (шарды `0..127`) в плоском `mmap`-файле (~41 ГБ) без загрузки всей таблицы в ОЗУ.
- **Полный 40-слойный проход `qwen4_moe` (`qwen4_e8_engine`):** 30× `GatedDeltaNet` + 10× GQA `self_attn` (16Q/2KV, partial RoPE `0.25`) + `layers.1.ple` + 4-потоковый `hyper_connection` + Top-8 MoE + `shared_expert` + GPU MTP-2.

## Замеры на AMD Radeon RX 6800 (Vulkan)

| Режим | Контекст | Prefill | Decode (`adaptive` MTP) | Примечание |
|---|---|---|---|---|
| **FP32 KV (базовый)** | `512` | — | **`43.67 tok/s`** | Greedy, 100% точность |
| **QSA Sparse KV (V3, `B=16`)** | `32k` (`3076+48` ID) | **`143.7 tok/s`** (`21.40 с`) | **`36.15 tok/s`** | Бит-в-бит совпадает с V2 |
| **QSA Sparse KV (`off`)** | `32k` (`3076+48` ID) | **`145.2 tok/s`** (`21.18 с`) | **`28.43 tok/s`** | Без спекулятивного декодинга |

## Локальный веб-чат

При готовых весах (`out_qwen4_e8` или `out_qwen4_e8_uncensored`) и собранном `qwen4_e8_engine.exe` достаточно запустить **`start_chat.bat`** двойным кликом или выполнить:

```powershell
.\.venv\Scripts\python.exe .\web_chat.py --qsa --max-seq 32768 --ram-budget-mb 4096
```

После запуска откроется [127.0.0.1:8765](http://127.0.0.1:8765/). Все вычисления идут локально, ничего никуда не отправляется.

- **Выбор модели и окна прямо в боковой панели:** переключение между `out_qwen4_e8` (Base) и `out_qwen4_e8_uncensored` (abliterated), а также между окнами `512` (FP32) и `32k / 128k` (QSA paged RAM KV с пулом `2051` строк на GPU).
- **Уровни рассуждений (`Рассуждения Qwen`):** `off`, `low`, `high`, `xhigh` (в родном чат-шаблоне `Qwen4ChatEncoder` уровня `medium` нет).
- **Закреплённые факты:** до `1024` токенов — остаются в контексте даже при вытеснении старых сообщений.
- **Выгрузка из VRAM:** кнопка **Выгрузить модель** освобождает видеопамять без очистки истории чата.

## Состав репозитория

- `qwen4_e8_engine/` — движок на Rust + `wgpu` (Vulkan) с WGSL-шейдерами под RDNA2 (`fwht`, `e8_high_matvec`, `e8_med_matvec`, `q8_0_matvec`, QSA).
- `web_chat.py` + `web_chat/` — офлайн веб-чат на Python/JS/CSS.
- `start_chat.bat` — запуск веб-чата в один клик под Windows.
- `convert_qwen4_e8.py` — потоковый конвертер с `--stream-hf` (или `--local-dir`), потребляющий `< 3 ГБ` ОЗУ.
- `hf_dl/` — многопоточный HTTP Range загрузчик на Rust (`hf_dl.exe`).
- `chat_runner.py` + `encoding_qwen4.py` — консольный чат и нативный кодировщик `Qwen4ChatEncoder`.

## Быстрый старт (сборка из исходников)

1. **Зависимости Python:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Сборка Rust-утилит (`hf_dl` и `qwen4_e8_engine`):**
   ```bash
   cd hf_dl && cargo build --release && copy target\release\hf_dl.exe ..
   cd ../qwen4_e8_engine && cargo build --release
   ```
3. **Потоковая конвертация `Qwen/Qwen4-35B-A3B`:**
   ```bash
   python -u convert_qwen4_e8.py --stream-hf Qwen/Qwen4-35B-A3B --out-dir ./out_qwen4_e8 --sigma-thresh 3.8 --sub-gain 0.60 --dl-workers 8 --resume
   ```
4. **Запуск:** двойной клик по `start_chat.bat` или `.\.venv\Scripts\python.exe .\web_chat.py`.
