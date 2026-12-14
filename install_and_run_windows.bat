@echo off
setlocal
cd /d "%~dp0"
title AI Decision & Matrix Studio (Windows Launcher)

where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Python 3.11+ is not installed on this Windows PC.
    echo Download from https://www.python.org/downloads/ and check "Add python.exe to PATH".
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating local Python virtual environment (.venv)...
    python -m venv .venv
)

echo [2/3] Installing required libraries...
".venv\Scripts\python.exe" -m pip install --upgrade pip -q
".venv\Scripts\python.exe" -m pip install -r requirements.txt -q

if "%GOOGLE_API_KEY%"=="" (
    set /p GOOGLE_API_KEY="Optional: Paste GOOGLE_API_KEY for Gemini AI (or press Enter to skip): "
)

echo [3/3] Launching Studio in your browser...
".venv\Scripts\python.exe" -m streamlit run web_hub.py --server.address 127.0.0.1 --server.port 8501
pause
