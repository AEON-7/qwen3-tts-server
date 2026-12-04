# Integration Guides

How to wire `qwen3-tts-server` into popular voice / agent stacks. Each
section is self-contained: copy-pasteable config, no read-the-other-doc
required.

The convention used throughout: replace `${SPARK_HOST}` (or `${TTS_HOST}`)
with the host address where this image is running. Don't hardcode IPs in
checked-in code — keep them as env-var substitutions.

---

## 1. Matrix voice calls (recommended for AI-on-Matrix)

The fastest path to "I can dial my AI in a Matrix call" is to pair this
image with [**matrix-voip-agent**](https://github.com/AEON-7/matrix-voip-agent)
— a headless WebRTC bridge that auto-answers Matrix VoIP calls and pipes
audio between the call and your AI sidecars via PipeWire.

Combine matrix-voip-agent with **any Matrix homeserver** (stock
[Synapse](https://github.com/element-hq/synapse) /
[Conduit](https://gitlab.com/famedly/conduit), or our customized setup with
direct calling features) and you have an AI that's reachable from any
Matrix client (Element, nheko, FluffyChat, etc.) by dialing a contact.

### matrix-voip-agent `.env`

These are the env names the agent actually reads — full table in the
[matrix-voip-agent README](https://github.com/AEON-7/matrix-voip-agent#configuration)
and [AGENTS.md](https://github.com/AEON-7/matrix-voip-agent/blob/main/AGENTS.md):

```bash
# disable the old whisper.cpp + ElevenLabs paths
WHISPER_ENABLED=false
# ELEVENLABS_API_KEY=        # leave unset

# pair with qwen3-asr-server for the speech recognition leg
OMNI_ASR_ENABLED=true
OMNI_ASR_BASE_URL=http://${SPARK_HOST}:8001/v1
OMNI_ASR_MODEL=qwen3-asr

# wire to qwen3-tts-server (this repo)
VOXTRAL_ENABLED=true
VOXTRAL_BASE_URL=http://${SPARK_HOST}:8002/v1
VOXTRAL_MODEL=qwen3-tts              # qwen3-tts-clone for clone mode
VOXTRAL_VOICE_DESCRIPTION="A warm, expressive adult voice with natural cadence."
VOXTRAL_STREAMING=true               # recommended: speech starts while the reply is still generating
# VOXTRAL_API_KEY is not needed: the streaming server does not check a key
```

For a cloned voice set `VOXTRAL_MODEL=qwen3-tts-clone` and
`VOXTRAL_VOICE` to a voice id from `GET /v1/audio/voices`.

### Audio format on the wire

- **Streaming (recommended):** `stream: true` +
  `response_format: "pcm"` yields raw **s16le mono 24 kHz** chunks as
  they are generated (chunked transfer-encoding).
  matrix-voip-agent does exactly this when `VOXTRAL_STREAMING=true` and
  pipes the chunks straight into PipeWire. First audio arrives after
  about 0.4 s on a DGX Spark and under 0.1 s on an RTX 5090.
- **Non-streaming:** the server returns **WAV (24 kHz mono 16-bit PCM by
  default)**. matrix-voip-agent strips the RIFF header (`data` chunk
  offset) and pipes the raw PCM to `pw-play -r 24000 -f s16 -c 1`.
- If you're rolling your own bridge, that's the contract: POST JSON with
  `input` text, get back audio bytes (or a chunked stream). Read the
  sample rate from `sample_rate` in `GET /health` or from the WAV header
  (offset 24, little-endian uint32) — don't hardcode 24 kHz on the
  client side, future model variants may differ. A streamed WAV has an
  open length in its header (`0xFFFFFFFF`).

---

## 2. OpenAI SDK (Python / TS / anywhere)

This server speaks OpenAI's `/v1/audio/speech`. Drop in any OpenAI SDK
and point `base_url` at it:

### Python

```python
from openai import OpenAI

client = OpenAI(base_url=f"http://{SPARK_HOST}:8002/v1", api_key="<YOUR_API_KEY>")

resp = client.audio.speech.create(
    model="qwen3-tts",
    input="The quick brown fox jumps over the lazy dog.",
    voice="alloy",
    instructions="A warm, expressive adult voice.",
    response_format="wav",   # wav, pcm or flac; the streaming server has no mp3
)
resp.stream_to_file("speech.wav")
```

The voice description belongs in `instructions`. A description sent in
`voice` also reaches the model.

### TypeScript

```typescript
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: `http://${SPARK_HOST}:8002/v1`,
  apiKey: "<YOUR_API_KEY>",
});

const resp = await client.audio.speech.create({
  model: "qwen3-tts",
  input: "Hello world",
  voice: "A friendly assistant voice.",
  response_format: "wav",
});
const buf = Buffer.from(await resp.arrayBuffer());
fs.writeFileSync("speech.wav", buf);
```

---

## 3. OpenWebUI

> Sections 3 and 4 were written for the v0.1 build and have not been
> re-checked against the streaming server. It answers the same
> endpoint, but returns `wav`, `pcm` or `flac` only: a client that asks
> for `mp3` gets `400`.

OpenWebUI's Audio settings expect an OpenAI-compatible TTS endpoint:

```
Settings → Audio → Text-to-Speech Engine: OpenAI
  TTS API Base URL: http://${SPARK_HOST}:8002/v1
  TTS API Key:      <YOUR_API_KEY>
  TTS Model:        qwen3-tts
  TTS Voice:        A warm, expressive adult voice.
```

The "voice" field is sent as the OpenAI `voice` param, which this server
hands to the model as part of the voice instruction — so any
natural-language voice description works. (Set TTS Model to `qwen3-tts-clone` and Voice to a
cloned-voice id from `GET /v1/audio/voices` for clone mode.)

---

## 4. Home Assistant (`openai_conversation` integration)

Two paths:

### Via the [`openai_conversation` integration's TTS mode](https://www.home-assistant.io/integrations/openai_conversation/)

```yaml
# configuration.yaml
openai_conversation:
  - name: "Local TTS"
    url: !secret tts_url           # http://${SPARK_HOST}:8002/v1
    api_key: !secret tts_api_key   # any non-empty string
    tts_model: qwen3-tts
    tts_voice: "A friendly assistant voice."
```

### Via an Assist pipeline pointing at the same endpoint

In Settings → Voice Assistants → your pipeline → TTS, choose your
"OpenAI-compatible" provider and point it at the same URL. Pair with the
companion `qwen3-asr-server` for end-to-end Assist voice.

---

## 5. Custom client — raw HTTP

Dead simple, no SDK needed:

```bash
curl -sf -X POST http://${SPARK_HOST}:8002/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "input": "Hello world.",
    "voice": "A neutral assistant voice.",
    "response_format": "wav"
  }' \
  --output speech.wav
```

Request body fields of the streaming server (full reference in the
[README API reference](../README.md#api-reference)):

| field             | required | notes                                                      |
| ----------------- | :------: | ---------------------------------------------------------- |
| `input`           |    ✓     | Text to synthesize.                                        |
| `model`           |          | `qwen3-tts` (default, VoiceDesign) or `qwen3-tts-clone` (voice clone). |
| `mode`            |          | `voice_design` \| `voice_clone` — alternative to picking via `model`. |
| `voice`           |          | A voice id from `GET /v1/audio/voices` (clone mode). In VoiceDesign mode it is used only when `instructions` is absent. |
| `instructions`    |          | VoiceDesign voice description (aliases `instruct`, `prompt`). |
| `ref_audio` / `ref_text` |   | Clone reference clip + transcript, instead of a library voice. |
| `response_format` |          | `wav` (default), `pcm` (raw s16le — recommended for streaming) or `flac`. |
| `stream`          |          | `true` marks the request as live. `wav` and `pcm` are sent as they are generated either way. |
| `language`        |          | Full language name: `English`, `Chinese`, ... Default: the server's setting (`English`). |
| `speed`           |          | Accepted for OpenAI compatibility; **ignored**.            |
| sampling          |          | `max_new_tokens` for both modes; `temperature`, `top_k`, `top_p`, `do_sample` for clone mode. |

Auth: the streaming server has none and ignores the `Authorization`
header. Bind it to localhost or limit the port with a firewall, put an
auth proxy in front for any non-trusted network, and never expose port
8002 publicly.

---

## 6. Other LLM-orchestrated agents (LangChain, LlamaIndex, custom)

Anything that consumes an OpenAI TTS-compatible base URL works unchanged.
The deciding fact is the `/v1/audio/speech` shape, not the underlying
engine. If your framework's TTS abstraction lets you set a custom
`base_url` + `api_key`, it'll work here.

---

## A note on running this image elsewhere

This applies to the **legacy v0.1 image** in this repo
(`ghcr.io/aeon-7/qwen3-tts-server:latest`): nothing in it is
Spark-specific *except* the flash-attn 2 wheel, which is built for
`sm_120`. On other Blackwell / consumer / datacenter GPUs the image will
boot — flash-attn auto-falls back to SDPA at runtime if the kernel can't
load. Re-build with the right `FLASH_ATTN_CUDA_ARCHS` if you want native
flash-attn there too.

The **streaming server** runs on the
[faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts)
CUDA-graph engine instead. We have run it on aarch64 (DGX Spark) and on
x86_64 (RTX 5090 under WSL2) with the versions in `requirements.txt`.

On an Apple silicon Mac, `server_mlx.py` serves the same API on
[mlx-audio](https://github.com/Blaizzy/mlx-audio), with the versions in
`requirements-mlx.txt`. Every integration on this page talks to it the
same way. We have run it on an M4 Pro MacBook Pro with the client
scripts in `scripts/`; we have not yet put it behind a voice agent on a
live call.
