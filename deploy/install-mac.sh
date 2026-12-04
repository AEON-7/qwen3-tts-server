#!/usr/bin/env bash
# Apple silicon: creates ./venv with the pinned MLX packages and downloads the two models into ./models.
#   bash deploy/install-mac.sh               venv + models (about 6 GB of weights at 8 bit)
#   bash deploy/install-mac.sh --no-models   venv only
# PYTHON picks the interpreter (default python3.12). Uses uv when it is on PATH, otherwise venv + pip.
# TTS_MLX_QUANT picks the weights: 8bit (default), 6bit, 5bit, 4bit or bf16. When it is not set, the value
# in deploy/tts.env is used if that file exists. See deploy/tts.env.mac.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python3.12}"
cd "$ROOT"
# the weights named in deploy/tts.env, when it exists, unless TTS_MLX_QUANT is set in the environment
if [ -z "${TTS_MLX_QUANT:-}" ] && [ -f deploy/tts.env ]; then
  TTS_MLX_QUANT="$(sed -n 's/^TTS_MLX_QUANT=//p' deploy/tts.env | tail -1)"
fi
Q="${TTS_MLX_QUANT:-8bit}"
case "$Q" in 8bit|6bit|5bit|4bit|bf16) ;; *) echo "TTS_MLX_QUANT must be 8bit, 6bit, 5bit, 4bit or bf16, not '$Q'" >&2; exit 1 ;; esac
if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "this installer is for Apple silicon Macs; on Linux or Windows use deploy/install.sh" >&2
  exit 1
fi
if [ ! -x venv/bin/python ]; then
  if command -v uv >/dev/null 2>&1; then uv venv --python "$PY" venv; else "$PY" -m venv venv; fi
fi
if command -v uv >/dev/null 2>&1; then
  uv pip install --python venv/bin/python -r requirements-mlx.txt
else
  venv/bin/python -m pip install --upgrade pip
  venv/bin/python -m pip install -r requirements-mlx.txt
fi
venv/bin/python -c "import mlx.core as mx, importlib.metadata as md; print('mlx', md.version('mlx'), 'mlx-audio', md.version('mlx-audio'), 'device', mx.default_device())"
mkdir -p models voices
if [ "${1:-}" != "--no-models" ]; then
  for m in "Qwen3-TTS-12Hz-1.7B-VoiceDesign-$Q" "Qwen3-TTS-12Hz-1.7B-Base-$Q"; do
    if [ -f "models/$m/config.json" ]; then echo "models/$m already present"; else venv/bin/hf download "mlx-community/$m" --local-dir "models/$m"; fi
  done
fi
[ -f deploy/tts.env ] || echo "next: cp deploy/tts.env.mac deploy/tts.env, then bash deploy/run-tts-mac.sh"
