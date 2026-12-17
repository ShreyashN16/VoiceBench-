#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

python3 -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 &
API_PID=$!

trap 'kill "$API_PID" 2>/dev/null || true' EXIT

python3 -m streamlit run app.py --server.port 8501 --server.address 127.0.0.1
