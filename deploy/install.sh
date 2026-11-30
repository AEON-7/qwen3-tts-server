#!/usr/bin/env bash
# Creates ./venv with the pinned packages and downloads the two models into ./models.
#   bash deploy/install.sh               venv + models (about 8.6 GB of weights)
#   bash deploy/install.sh --no-models   venv only
# PYTHON picks the interpreter (default python3.12). Uses uv when it is on PATH, otherwise venv + pip.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python3.12}"
cd "$ROOT"
if [ ! -x venv/bin/python ]; then
  if command -v uv >/dev/null 2>&1; then uv venv --python "$PY" venv; else "$PY" -m venv venv; fi
fi
if command -v uv >/dev/null 2>&1; then
  uv pip install --python venv/bin/python --index-strategy unsafe-best-match -r requirements.txt
else
  venv/bin/python -m pip install --upgrade pip
  venv/bin/python -m pip install -r requirements.txt
fi
venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
mkdir -p models voices cache
if [ "${1:-}" != "--no-models" ]; then
  for m in Qwen3-TTS-12Hz-1.7B-VoiceDesign Qwen3-TTS-12Hz-1.7B-Base; do
    if [ -f "models/$m/config.json" ]; then echo "models/$m already present"; else venv/bin/hf download "Qwen/$m" --local-dir "models/$m"; fi
  done
fi
[ -f deploy/tts.env ] || echo "next: cp deploy/tts.env.rtx5090 deploy/tts.env   (or deploy/tts.env.dgx-spark), then bash deploy/run-tts.sh"
