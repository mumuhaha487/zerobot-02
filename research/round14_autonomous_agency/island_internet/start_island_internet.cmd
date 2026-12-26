@echo off
setlocal
chcp 65001 >nul
set "SCRIPT_DIR=%~dp0"
set "PY_EXE=python"
if defined ZB_PYTHON (
    set "PY_EXE=%ZB_PYTHON%"
)
echo [island_internet] Formal policy: 01-ai/Yi-1.5-9B Base (80d5471b1eae28beae33e06eadbd4b48e74d4ce1) + NF4 + verified v18 LoRA ONLY.
echo [island_internet] Bare Base, Qwen2.5-0.5B, Chat, and unverified adapters are blocked before loading.
if "%~1"=="" (
    echo [island_internet] Starting local read-only observer UI on http://127.0.0.1:18722
    "%PY_EXE%" -B -u -X utf8 "%SCRIPT_DIR%cli.py" serve --host 127.0.0.1 --port 18722
) else (
    "%PY_EXE%" -B -u -X utf8 "%SCRIPT_DIR%cli.py" %*
)
if errorlevel 1 pause
