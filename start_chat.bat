@echo off
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1

set "PY_EXE="
if exist ".\.venv\Scripts\python.exe" set "PY_EXE=.\.venv\Scripts\python.exe"
if not defined PY_EXE (
  where python >nul 2>&1
  if not errorlevel 1 set "PY_EXE=python"
)
if not defined PY_EXE (
  echo [!] Python not found. Install Python 3.11+ and run: pip install -r requirements.txt
  pause
  exit /b 1
)

set "ENGINE_EXE="
if exist ".\qwen4_e8_engine.exe" set "ENGINE_EXE=.\qwen4_e8_engine.exe"
if not defined ENGINE_EXE if exist ".\qwen4_e8_engine\target\release\qwen4_e8_engine.exe" set "ENGINE_EXE=.\qwen4_e8_engine\target\release\qwen4_e8_engine.exe"
if not defined ENGINE_EXE (
  echo [!] qwen4_e8_engine.exe not found.
  pause
  exit /b 1
)

set "MODEL_DIR="
if exist ".\out_qwen4_e8_uncensored\qwen4_e8.index.json" set "MODEL_DIR=.\out_qwen4_e8_uncensored"
if not defined MODEL_DIR if exist ".\out_qwen4_e8\qwen4_e8.index.json" set "MODEL_DIR=.\out_qwen4_e8"
if not defined MODEL_DIR (
  for /d %%D in (out_qwen4_e8*) do (
    if exist "%%D\qwen4_e8.index.json" if not defined MODEL_DIR set "MODEL_DIR=%%D"
  )
)

if not defined MODEL_DIR (
  echo [!] Model weights folder not found ^(out_qwen4_e8 or out_qwen4_e8_uncensored^).
  echo     Place qwen4_e8.bin, qwen4_e8.index.json, mtp_e8.bin and engram_table.bin here,
  echo     or convert from Hugging Face:
  echo     %PY_EXE% convert_qwen4_e8.py --stream-hf Qwen/Qwen4-35B-A3B --out-dir ./out_qwen4_e8 --sigma-thresh 3.8 --sub-gain 0.60 --dl-workers 8 --resume
  pause
  exit /b 1
)

echo Engine: %ENGINE_EXE%
echo Model:  %MODEL_DIR%
start "" "http://127.0.0.1:8765"
"%PY_EXE%" .\web_chat.py --engine "%ENGINE_EXE%" --model-dir "%MODEL_DIR%" --qsa --max-seq 32768 --ram-budget-mb 4096
pause
