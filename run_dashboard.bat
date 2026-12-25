@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [DMS] Python virtual environment not found. Please run setup first.
    pause
    exit /b 1
)

echo [DMS] Starting FastAPI Backend on http://127.0.0.1:8000 ...
start "DMS FastAPI Backend" cmd /k "cd /d "%~dp0" && .venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000"

timeout /t 2 /nobreak >nul

echo [DMS] Starting React + Vite Dashboard on http://127.0.0.1:5173 ...
start "DMS React Dashboard" cmd /k "cd /d "%~dp0frontend" && npm run dev"

echo.
echo [DMS] Dashboard launching! Open http://127.0.0.1:5173 in your browser.
pause
