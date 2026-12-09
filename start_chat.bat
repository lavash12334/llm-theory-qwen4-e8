@echo off
cd /d "%~dp0"
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
start "" "http://127.0.0.1:8765"
.\.venv\Scripts\python.exe .\web_chat.py --engine .\qwen4_e8_engine\target\release\qwen4_e8_engine.exe --model-dir .\out_qwen4_e8_uncensored --qsa --max-seq 32768 --ram-budget-mb 4096
pause
