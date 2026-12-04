# Streaming Qwen3-TTS server on the faster-qwen3-tts engine.
# Debian trixie, Python 3.12. The CUDA libraries come with the torch wheels (cu128); the host needs the
# NVIDIA container runtime. The base image digest is a multi-arch index (amd64 and arm64).
#   docker build -t qwen3-tts-server:streaming .
FROM python:3.12-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

# torch.compile builds small C sources at first start: it needs a compiler and Python.h (in this base image)
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc g++ libc6-dev \
 && rm -rf /var/lib/apt/lists/*

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY server.py THIRD_PARTY_NOTICES.md ./
COPY deploy/run-tts.sh deploy/tts.env.rtx5090 deploy/tts.env.dgx-spark ./deploy/
COPY scripts/smoke.py ./scripts/

# Models, voices and the compile cache are mounted: /app/models, /app/voices, /app/cache
ENV TTS_PYTHON=python3 \
    TTS_HOST=0.0.0.0 \
    TTS_ENV=/app/deploy/tts.env.rtx5090 \
    HF_HOME=/app/cache/hf

EXPOSE 8002
CMD ["bash", "deploy/run-tts.sh"]
