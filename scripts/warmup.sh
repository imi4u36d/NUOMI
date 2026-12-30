#!/usr/bin/env bash
#
# Warm up an already-installed FLiTo model bundle. NUOMI never downloads models
# here or at startup: install the model package through the MIMI model
# marketplace (or copy a bundle into <models-dir>/<id>/). Starts NUOMI on a
# temporary loopback port, waits for /health, then stops it.

set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${NUOMI_WARMUP_PORT:-18500}"
MODELS_DIR="${NUOMI_MODELS_DIR:-$HOME/Library/Application Support/NUOMI/models}"
MODEL="${NUOMI_MODEL:-${NUOMI_CHECKPOINT:-flito_1step}}"

# The engine resolves a model as a flat directory bundle: <models-dir>/<id>/model.json
# beside its .ckpt files and optional auxiliary caches.
if [[ -e "$MODEL" || "$MODEL" == */* || "$MODEL" == .* || "$MODEL" == /* ]]; then
  :
else
  BUNDLE="$MODELS_DIR/$MODEL"
  if [[ ! -d "$BUNDLE" || ! -f "$BUNDLE/model.json" ]]; then
    echo "error: model '$MODEL' is not installed at $BUNDLE" >&2
    echo "NUOMI does not download models. Install the model package via the MIMI model marketplace" >&2
    echo "or copy its bundle (model.json + weights) into $MODELS_DIR/$MODEL/." >&2
    exit 1
  fi
fi

echo "==> Starting NUOMI on 127.0.0.1:$PORT (model=$MODEL, models-dir=$MODELS_DIR)"
"$ROOT/bin/nuomi" serve --warmup sync --port "$PORT" --models-dir "$MODELS_DIR" --model "$MODEL" &
pid=$!
cleanup() {
  kill "$pid" 2>/dev/null || true
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.3
  done
  kill -9 "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  # pixi launches python as its child; make sure no listener stays behind.
  survivors="$(lsof -nP -iTCP:"$PORT" -sTCP:LISTEN -t 2>/dev/null || true)"
  if [[ -n "${survivors// /}" ]]; then
    kill $survivors 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

for _ in $(seq 1 1800); do
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "error: NUOMI exited before becoming ready" >&2
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "==> NUOMI is ready; local model is installed and warmed up"
    exit 0
  fi
  sleep 1
done
echo "error: NUOMI did not become ready within 30 minutes" >&2
exit 1
