@echo off
setlocal
cd /d "%~dp0"
if exist "%~dp0qwen4_desktop.exe" (
  start "" "%~dp0qwen4_desktop.exe"
  exit /b 0
)
if exist "%~dp0qwen4_desktop\target\release\qwen4_desktop.exe" (
  start "" "%~dp0qwen4_desktop\target\release\qwen4_desktop.exe"
  exit /b 0
)
echo qwen4_desktop.exe not found. Build with: cd qwen4_desktop ^&^& cargo build --release
pause
