# Legacy v0.1 build

The first version of this server: a FastAPI wrapper around the `qwen-tts` SDK. One model, full synthesis
before the first byte, no streaming, no voice clone, no voice library. It is what the published image
`ghcr.io/aeon-7/qwen3-tts-server:latest` (and `:v1.0.0`, built 2026-05-02) contains.

It is kept here so that image can still be rebuilt. For new deployments use the streaming server in the
repository root, or its image `ghcr.io/aeon-7/qwen3-tts-server:streaming`.

```bash
# run the published image
bash legacy/deploy-tts.sh            # interactive model picker
# or build it from this folder
docker network create aeon-stack     # one time
cd legacy && docker compose up -d --build
curl http://localhost:8002/health    # {"status":"ok","model_loaded":true}
```

The base image in `Dockerfile` is built for aarch64 (NVIDIA DGX Spark).

## Settings

Read by `legacy/server.py`:

| variable | default | meaning |
|---|---|---|
| `QWEN_TTS_MODEL` | `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | Hugging Face repo id of the model |
| `QWEN_TTS_TOKENIZER` | `Qwen/Qwen3-TTS-Tokenizer-12Hz` | repo id of the codec tokenizer |
| `QWEN_TTS_DEFAULT_VOICE` | a neutral adult voice | description used when a request has no `voice` |
| `QWEN_TTS_ATTN_IMPL` | `flash_attention_2` if available, else `sdpa` | attention implementation |

Read by `legacy/deploy-tts.sh`:

| variable | default | meaning |
|---|---|---|
| `IMAGE` | `ghcr.io/aeon-7/qwen3-tts-server:latest` | image to pull |
| `PORT` | `8002` | host port |
| `NETWORK` | `aeon-stack` | Docker bridge, created if missing |
| `HF_CACHE` | `${HOME}/.cache/huggingface` | mounted into the container |
| `HF_TOKEN` | unset | forwarded if set |
| `CONTAINER` | `qwen3-tts` | container name |

Request fields: `input`, `voice` (the voice description), `response_format` (`wav`, `flac`, `mp3`),
`language` as a short code (`en`, `zh`, ...). Measured on a DGX Spark: 1.48 s to synthesize a 1.92 s clip.

## Credits

The v0.1 build wraps the Qwen team's own [`qwen-tts`](https://github.com/QwenLM/Qwen3-TTS) package
(Apache-2.0) and serves `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` (Apache-2.0). Its image starts from
our [vLLM](https://github.com/vllm-project/vllm) image (Apache-2.0), installs SoX and PyAV, and tries to
build [flash-attention](https://github.com/Dao-AILab/flash-attention) (BSD-3-Clause). The citation for the
model and the full list are in [../README.md](../README.md#credits-and-citations) and
[../THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
