@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Missing .venv\Scripts\python.exe
    pause
    exit /b 1
)
".venv\Scripts\python.exe" run_web.py %*
if errorlevel 1 pause
