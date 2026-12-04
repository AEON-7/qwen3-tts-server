#!/usr/bin/env bash
# Launcher for the MLX server on Apple silicon.
#   TTS_ENV         settings file (default: deploy/tts.env; copy deploy/tts.env.mac to it)
#   TTS_HOST        bind address (default 127.0.0.1; the server has no authentication)
#   TTS_PORT        port (default 8002)
#   TTS_MODELS_DIR  folder holding the two model folders (default: ./models)
#   TTS_VOICES_DIR  voice library (default: ./voices)
#   TTS_PYTHON      interpreter (default: ./venv/bin/python)
#   TTS_MLX_QUANT   weights to load: 8bit, 6bit, 5bit, 4bit or bf16 (default: the settings file, else 8bit)
# A QWEN_TTS_* or TTS_MLX_* variable already set in the environment wins over the settings file.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export TTS_ROOT="$ROOT"
TTS_ENV="${TTS_ENV:-$ROOT/deploy/tts.env}"
if [ ! -f "$TTS_ENV" ]; then
  echo "settings file not found: $TTS_ENV" >&2
  echo "copy deploy/tts.env.mac to deploy/tts.env, or set TTS_ENV" >&2
  exit 1
fi
preset="$(export -p | grep -E '^declare -x (QWEN_TTS_|TTS_MLX_)' || true)"
set -a
. "$TTS_ENV"
set +a
eval "$preset"
MODELS="${TTS_MODELS_DIR:-$ROOT/models}"
Q="${TTS_MLX_QUANT:-8bit}"
for m in "Qwen3-TTS-12Hz-1.7B-VoiceDesign-$Q" "Qwen3-TTS-12Hz-1.7B-Base-$Q"; do
  if [ ! -f "$MODELS/$m/config.json" ]; then
    echo "model folder not found: $MODELS/$m" >&2
    echo "download it with: TTS_MLX_QUANT=$Q bash deploy/install-mac.sh" >&2
    exit 1
  fi
done
exec "${TTS_PYTHON:-$ROOT/venv/bin/python}" "$ROOT/server_mlx.py" \
  --host "${TTS_HOST:-127.0.0.1}" --port "${TTS_PORT:-8002}" \
  --voices-dir "${TTS_VOICES_DIR:-$ROOT/voices}" \
  --design-model "$MODELS/Qwen3-TTS-12Hz-1.7B-VoiceDesign-$Q" \
  --clone-model "$MODELS/Qwen3-TTS-12Hz-1.7B-Base-$Q" "$@"
