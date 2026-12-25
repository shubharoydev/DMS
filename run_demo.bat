@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [DMS] Virtual environment not found. Please run setup first:
    echo   py -3.12 -m venv .venv
    echo   .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

echo [DMS] Starting Real-Time Laptop Webcam Demo...
".venv\Scripts\python.exe" src\webcam_demo.py %*
pause
