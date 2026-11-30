#!/usr/bin/env bash
# Launcher for the streaming server.
#   TTS_ENV         settings file (default: deploy/tts.env; copy one of the tts.env.* profiles to it)
#   TTS_HOST        bind address (default 127.0.0.1; the server has no authentication)
#   TTS_PORT        port (default 8002)
#   TTS_MODELS_DIR  folder holding the two model folders (default: ./models)
#   TTS_VOICES_DIR  voice library (default: ./voices)
#   TTS_PYTHON      interpreter (default: ./venv/bin/python)
# A QWEN_TTS_*, TORCHINDUCTOR_* or TRITON_* variable already set in the environment wins over the settings file.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export TTS_ROOT="$ROOT"
TTS_ENV="${TTS_ENV:-$ROOT/deploy/tts.env}"
if [ ! -f "$TTS_ENV" ]; then
  echo "settings file not found: $TTS_ENV" >&2
  echo "copy deploy/tts.env.rtx5090 or deploy/tts.env.dgx-spark to deploy/tts.env, or set TTS_ENV" >&2
  exit 1
fi
preset="$(export -p | grep -E '^declare -x (QWEN_TTS_|TORCHINDUCTOR_|TRITON_)' || true)"
set -a
. "$TTS_ENV"
set +a
eval "$preset"
MODELS="${TTS_MODELS_DIR:-$ROOT/models}"
mkdir -p "$ROOT/cache"
exec "${TTS_PYTHON:-$ROOT/venv/bin/python}" "$ROOT/server.py" \
  --host "${TTS_HOST:-127.0.0.1}" --port "${TTS_PORT:-8002}" \
  --voices-dir "${TTS_VOICES_DIR:-$ROOT/voices}" \
  --design-model "$MODELS/Qwen3-TTS-12Hz-1.7B-VoiceDesign" \
  --clone-model "$MODELS/Qwen3-TTS-12Hz-1.7B-Base" "$@"
