@echo off
setlocal
chcp 65001 >nul
set "SCRIPT_DIR=%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "HF_DATASETS_OFFLINE=1"
set "HF_HUB_DISABLE_TELEMETRY=1"
where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] python not found in PATH.
    echo Please install Python 3.10+ with numpy, torch, and transformers, and enable "Add Python to PATH".
    pause
    exit /b 1
)
echo [isolated_life_v1] Launching offline local dev backend (non-formal)...
python -B -u -X utf8 "%SCRIPT_DIR%cli.py" %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] Process exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
