#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

export PYTHONPATH="${ROOT_DIR}/backend:${PYTHONPATH:-}"
export FRONTEND_API_URL="${FRONTEND_API_URL:-http://127.0.0.1:8000}"

API_PORT="${API_PORT:-8000}"
UI_PORT="${PORT:-${UI_PORT:-8501}}"

echo "Starting MediGuide API on :${API_PORT}"
uvicorn app.main:app --host 0.0.0.0 --port "${API_PORT}" &
API_PID=$!

cleanup() {
  kill "${API_PID}" 2>/dev/null || true
}
trap cleanup EXIT

echo "Waiting for API health..."
for i in {1..60}; do
  if curl -fsS "http://127.0.0.1:${API_PORT}/health" >/dev/null 2>&1; then
    echo "API is healthy."
    break
  fi
  sleep 1
  if [[ "$i" -eq 60 ]]; then
    echo "API failed to become healthy in time."
    exit 1
  fi
done

echo "Starting Streamlit UI on :${UI_PORT}"
streamlit run frontend/app.py \
  --server.port "${UI_PORT}" \
  --server.address 0.0.0.0 \
  --server.headless true \
  --browser.gatherUsageStats false
