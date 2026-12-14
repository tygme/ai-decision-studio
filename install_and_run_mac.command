#!/bin/zsh
cd "$(dirname "$0")"
if ! command -v python3 >/dev/null 2>&1; then
    echo "[ERROR] python3 was not found. Install Python 3.11+ from https://www.python.org/downloads/"
    read -k 1 "?Press any key to exit..."
    exit 1
fi

if [ ! -d ".venv" ]; then
    echo "[1/3] Creating local Python virtual environment (.venv)..."
    python3 -m venv .venv
fi

echo "[2/3] Installing required libraries..."
./.venv/bin/python -m pip install --upgrade pip -q
./.venv/bin/python -m pip install -r requirements.txt -q

if [ -z "$GOOGLE_API_KEY" ]; then
    read "GOOGLE_API_KEY?Optional: Paste GOOGLE_API_KEY for Gemini AI (or press Enter to skip): "
    export GOOGLE_API_KEY
fi

echo "[3/3] Starting Studio at http://127.0.0.1:8501 ..."
./.venv/bin/python -m streamlit run web_hub.py --server.address 127.0.0.1 --server.port 8501
