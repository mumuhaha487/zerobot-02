@echo off
setlocal
chcp 65001 >nul
echo [POLICY BLOCK] ZeroBot-02 forbids launching Qwen2.5-0.5B or any non-Yi-1.5-9B Base model.
echo Only 01-ai/Yi-1.5-9B Base (revision 80d5471b1eae28beae33e06eadbd4b48e74d4ce1) is permitted.
echo Historical 0.5B archives remain read-only for audit only.
echo See ..\MODEL_POLICY_YI9B_ONLY.md for details.
pause
exit /b 2
