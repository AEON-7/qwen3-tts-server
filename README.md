# qwen3-tts-server

[![Buy me a coffee on LotusMake](https://lotusmake.com/badges/coffee-light.v2.svg)](https://lotusmake.com/support) [![Subscribe on lotusmake.com](https://lotusmake.com/badges/subscribe-light.v2.svg)](https://lotusmake.com/support?mode=tiers)

OpenAI-compatible `/v1/audio/speech` server for
[**Qwen3-TTS-12Hz-1.7B**](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign)
with **realtime chunked streaming**: audio is sent while the GPU is still
generating. It runs on the
[**faster-qwen3-tts**](https://github.com/andimarafioti/faster-qwen3-tts)
CUDA-graph engine. On an Apple silicon Mac the same API is served by
`server_mlx.py`, on [**mlx-audio**](https://github.com/Blaizzy/mlx-audio).

Two modes, served side by side from one process:

- **VoiceDesign** (`model: qwen3-tts`): describe the voice you want in
  plain language, per request.
- **Voice clone** (`model: qwen3-tts-clone`): speak in a voice from the
  server's library (`GET /v1/audio/voices`), or clone from a reference
  clip sent with the request.

**Faster than realtime on all three machines we ran it on**, measured in
November and December 2026 with [`scripts/bench.py`](scripts/bench.py):

| Host | First audio | Speed against realtime | Two voices at once |
| --- | --- | --- | --- |
| RTX 5090 (32 GB), WSL2 | **76 to 109 ms** | **3.5× to 5.6×** | 4.5× each |
| NVIDIA DGX Spark | **0.33 to 0.34 s** | **1.4× to 1.75×** | 1.2× each (with `QWEN_TTS_LOCK=per-model`) |
| MacBook Pro, M4 Pro (48 GB), MLX | **0.12 to 0.15 s** described, 0.36 to 0.40 s cloned | **2.2× to 3.25×** | 1.7× and 1.5× |

"Speed" is seconds of audio produced per second. The ranges are the
medians over short, medium and long lines with a designed and a cloned
voice; the full table and the conditions are under [Speed](#speed).

Qwen3-TTS (January 2026) is the newest Qwen text-to-speech model with
weights to download. The speech models of Qwen-Audio-3.1 (September
2026: synthesis, recognition, live conversation) are a hosted API on
Alibaba Cloud, so no local server can run them. The first open weights
with the 3.1 name,
[Qwen-Audio-3.1-Jev and Jev-Tiny](https://github.com/QwenAudio/Qwen-Audio-Jev)
(30 November 2026), are audio decision models: they judge audio and do
not speak. Checked on Hugging Face, ModelScope and GitHub on 2 December
2026; see [docs/MODELS.md](docs/MODELS.md#qwen-audio-31-is-not-among-them).

For the matching ASR server see
[**qwen3-asr-server**](https://github.com/AEON-7/qwen3-asr-server). For
the voice agent that uses both, and the full write-up of the tuning, see
[**matrix-voip-agent**](https://github.com/AEON-7/matrix-voip-agent) and its
[realtime voice page](https://github.com/AEON-7/matrix-voip-agent/blob/main/docs/REALTIME-VOICE.md).

> ## What is in this repo
>
> - **`server.py` is the streaming server we run**, build v2.3 of the
>   streaming line, plus optional switches added for a desktop GPU
>   (model copies, a CUDA stream per copy, exit on a CUDA error). It ran
>   on a DGX Spark and now runs on an RTX 5090.
> - **`server_mlx.py` is the same server for Apple silicon**, on MLX: the
>   same endpoints, request fields, voice library and client scripts, with
>   a different engine underneath. See [On a Mac](#on-a-mac-apple-silicon).
> - **`legacy/` is the first build (v0.1)**: non-streaming, one model, no
>   clone. The published image `ghcr.io/aeon-7/qwen3-tts-server:latest`
>   still contains that build. See [legacy/README.md](legacy/README.md).
> - **The streaming image is `ghcr.io/aeon-7/qwen3-tts-server:streaming`**, for x86_64 and
>   arm64, built from the `Dockerfile` here. `:latest` and `:v1.0.0`
>   are still the v0.1 build.
> - Earlier versions of this README described a `0.3.0` API read from a
>   server we ran before this one. Where the two differ (health fields,
>   the voice list, some request fields, response headers), the
>   reference below is the correct one: it is taken from this source.

## Quick start

You need an NVIDIA GPU with about 10 GB free, a recent driver, and
Python 3.12 or Docker with the NVIDIA container runtime. Or an Apple
silicon Mac and Python 3.12.

| Your machine | How it runs | Settings |
| --- | --- | --- |
| Linux, x86_64, NVIDIA GPU | Docker or a Python environment, below | `deploy/tts.env.rtx5090` |
| NVIDIA DGX Spark | Docker, with `-e TTS_ENV=/app/deploy/tts.env.dgx-spark` | `deploy/tts.env.dgx-spark` |
| Windows 11 | inside WSL2, then as on Linux | `deploy/tts.env.rtx5090` |
| Mac, Apple silicon | natively on MLX: `deploy/install-mac.sh`, then `deploy/run-tts-mac.sh` | `deploy/tts.env.mac` |
| Mac, Intel | not on the Mac: it is the client of a server on another machine | |

The steps for each, with what we tested and what we did not, are in
[skills/qwen3-tts-voice/references/platforms.md](skills/qwen3-tts-voice/references/platforms.md).

**Have an agent do it.** [skills/qwen3-tts-voice](skills/qwen3-tts-voice/SKILL.md)
is a skill for a coding agent: it finds out what machine it is on, brings
the server up with the right settings, connects your agent and gives a
persona its voice. Point your agent at that folder and say what you want.

### In a Python environment

This is how we run it.

```bash
git clone https://github.com/AEON-7/qwen3-tts-server
cd qwen3-tts-server
bash deploy/install.sh                      # ./venv, and both models into ./models (about 8.5 GB)
cp deploy/tts.env.rtx5090 deploy/tts.env    # or deploy/tts.env.dgx-spark
bash deploy/run-tts.sh                      # 127.0.0.1:8002
```

In a second terminal, once the log says `Ready`:

```bash
python3 scripts/smoke.py                    # health, both voices, time to first audio
```

`deploy/install.sh` uses [uv](https://docs.astral.sh/uv/) when it is
installed and plain `venv` + `pip` otherwise. `torch.compile` needs a C
compiler and the Python headers (`gcc` and `python3.12-dev` on Debian
and Ubuntu).

### In Docker

```bash
IMAGE=ghcr.io/aeon-7/qwen3-tts-server:streaming
docker pull "$IMAGE"                         # or build it: docker build -t "$IMAGE" .

# the models, once (the hf CLI is in the image)
mkdir -p models voices
for m in Qwen3-TTS-12Hz-1.7B-VoiceDesign Qwen3-TTS-12Hz-1.7B-Base; do
  docker run --rm -v "$PWD/models:/app/models" "$IMAGE" \
    hf download "Qwen/$m" --local-dir "/app/models/$m"
done

docker run -d --name qwen3-tts --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=all \
  -p 127.0.0.1:8002:8002 \
  -v "$PWD/models:/app/models:ro" -v "$PWD/voices:/app/voices" -v qwen3-tts-cache:/app/cache \
  --restart unless-stopped "$IMAGE"

docker logs -f qwen3-tts                    # wait for "Ready"
docker exec qwen3-tts python3 scripts/smoke.py
```

The image uses the RTX 5090 settings. For the Spark settings add
`-e TTS_ENV=/app/deploy/tts.env.dgx-spark`. Any `QWEN_TTS_*` variable
passed with `-e` overrides the settings file. The base image is Debian
trixie, pinned by digest.

The image is published for x86_64 and arm64. The x86_64 build was tested
on an RTX 5090. The arm64 build was tested on a DGX Spark with the Spark
settings (`-e TTS_ENV=/app/deploy/tts.env.dgx-spark`), beside an idle
LLM: about 11 GB of system memory, with a designed voice and a cloned
one. Its figures are under [Speed](#speed).

### On a Mac (Apple silicon)

```bash
git clone https://github.com/AEON-7/qwen3-tts-server
cd qwen3-tts-server
bash deploy/install-mac.sh                  # ./venv, and both models into ./models (about 6 GB)
cp deploy/tts.env.mac deploy/tts.env
bash deploy/run-tts-mac.sh                  # 127.0.0.1:8002, ready in seconds
```

In a second terminal, once the log says `Ready`:

```bash
python3 scripts/smoke.py                    # health, both voices, time to first audio
```

This starts `server_mlx.py`. It loads the MLX conversions of the same
two models
([`mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit`](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit)
and
[`...-Base-8bit`](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit))
and answers the API described below, so a client, `scripts/smoke.py`,
`scripts/bench.py` and `scripts/voice.py` work against it unchanged.
`/health` says `"backend": "mlx-audio"`.

- The installer needs Python 3.12 (`brew install python@3.12`), or
  [uv](https://docs.astral.sh/uv/), which fetches it. Docker is not a
  path on a Mac: a container there cannot reach the GPU.
- There is no compile step. With the models on disk the server was ready
  5 to 6 s after the launch command, and 21 s on its first start in a new
  folder. Once the models are there it needs no network: it was tested
  with `HF_HUB_OFFLINE=1`.
- With the 8-bit weights the server held 6.4 GB of memory, and 11 GB at
  its peak during the start. We ran it on a 48 GB Mac only. On a 16 GB
  Mac take the 4-bit weights (`TTS_MLX_QUANT=4bit` for the installer and
  in `deploy/tts.env`): 4.9 GB, 9.9 GB at the peak.
- A Mac that goes to sleep stops the server.
  `caffeinate -i bash deploy/run-tts-mac.sh` keeps it awake while the
  server runs. Closing the lid still sleeps a MacBook that has no
  external display.

What differs from `server.py` is listed under
[Settings on a Mac](#settings-on-a-mac). The figures are under
[Speed on Apple silicon](#speed-on-apple-silicon).

### Start time

The first start compiles the decode step and fills the cache folder.
On the RTX 5090 that took about four minutes. During the compile the
log shows `No valid triton configs` and `out of resource` lines: the
compiler is trying kernel variants, and they are not failures. Later
starts reuse the cache: 30 to 70 s on the RTX 5090, most of it model
loading and warm-up. On a DGX Spark with the Spark settings the first
start took about 180 s and later ones 70 to 80 s. The server opens its
port only after warm-up, so until then connections are refused.

Once the models are on disk the server needs no network. It was tested
with `HF_HUB_OFFLINE=1`.

## Speed

Both machines make speech faster than it plays, so a streamed reply
never runs dry, and the first audio arrives before a listener hears a
pause.

- **First audio**: time from sending the request to the first audio
  byte.
- **Speed**: seconds of audio produced per second of wall time, from
  sending the request to the last byte. At 2× a ten-second line is
  finished after five seconds.

Each cell is the median of ten requests, with the lowest and highest in
brackets.

| Voice and line | Audio | RTX 5090: first audio | RTX 5090: speed | DGX Spark: first audio | DGX Spark: speed |
| --- | --- | --- | --- | --- | --- |
| Designed, short line | about 2 s | 99 ms (72 to 231) | 3.8× (2.9 to 4.8) | 330 ms (322 to 337) | 1.51× (1.44 to 1.59) |
| Designed, medium line | about 5 s | 82 ms (72 to 222) | 4.7× (3.5 to 5.0) | 334 ms (328 to 473) | 1.66× (1.42 to 1.70) |
| Designed, long line | about 24 s | 109 ms (75 to 215) | 5.6× (4.7 to 6.0) | 332 ms (327 to 333) | 1.75× (1.74 to 1.75) |
| Cloned, short line | about 1.5 s | 78 ms (73 to 230) | 3.5× (2.0 to 4.1) | 336 ms (333 to 342) | 1.41× (1.33 to 1.45) |
| Cloned, medium line | about 5 to 7 s | 76 ms (71 to 151) | 5.2× (4.6 to 5.6) | 337 ms (330 to 341) | 1.64× (1.58 to 1.66) |
| Cloned, long line | about 20 to 25 s | 79 ms (71 to 274) | 5.3× (4.7 to 6.1) | 340 ms (334 to 344) | 1.74× (1.73 to 1.75) |

Short lines run at a lower multiple than long ones because the fixed
start-up cost is a larger share of them.

A designed and a cloned voice requested at the same moment, the long
line each:

| Host and `QWEN_TTS_LOCK` | Designed voice | Cloned voice | Both together |
| --- | --- | --- | --- |
| RTX 5090, `per-model` | 181 ms to first audio, 4.5× | 154 ms, 4.6× | 8.4 s of audio per second |
| DGX Spark, `per-model` | 478 ms, 1.26× | 482 ms, 1.18× | 2.3 s of audio per second |
| DGX Spark, `global` (its profile) | 338 ms, 1.75× | waits for the first: 15 s to first audio | 1.75 s of audio per second |

On the Spark both voices stay faster than realtime side by side with
`per-model`. Its profile keeps `global` because there the server shares
the GPU with a large LLM that is generating during a call, and the
figure above was taken while that LLM was idle.

How this was measured, on 30 November 2026:

- **RTX 5090 (32 GB), WSL2**: the service as we run it, with
  `deploy/tts.env.rtx5090`, sharing the card with a face-animation
  server and an idle image tool (26.4 of 32.6 GB in use).
- **NVIDIA DGX Spark (GB10, 128 GB unified memory)**: the published
  arm64 image with `deploy/tts.env.dgx-spark`, beside a loaded but idle
  55 GB LLM. The server held about 9 GB of GPU memory. With the LLM
  generating at the same time the numbers will be lower; we did not
  measure that with this build. An earlier revision measured about
  0.4 s and 1.65× to 1.75× on a Spark in June 2026.
- **The script** is [`scripts/bench.py`](scripts/bench.py), run on the
  server's own host. One request per case runs first and is not
  counted. The cloned voice is a library voice with a transcript.

```bash
python3 scripts/bench.py                    # add --json results.json to keep every single result
```

### Speed on Apple silicon

`server_mlx.py` with `deploy/tts.env.mac` (8-bit weights, four frames
per chunk, `per-model`) on a MacBook Pro with an M4 Pro. Each cell is
the median of ten requests, with the lowest and highest in brackets.

| Voice and line | Audio | First audio | Speed |
| --- | --- | --- | --- |
| Designed, short line | about 2 s | 116 ms (116 to 117) | 3.03× (2.97 to 3.08) |
| Designed, medium line | about 5 s | 133 ms (132 to 133) | 3.17× (3.15 to 3.20) |
| Designed, long line | about 25 s | 148 ms (147 to 148) | 3.25× (3.24 to 3.26) |
| Cloned, short line | about 2 s | 364 ms (363 to 365) | 2.19× (1.83 to 2.25) |
| Cloned, medium line | about 5.5 s | 369 ms (369 to 370) | 2.68× (2.66 to 2.69) |
| Cloned, long line | about 19 s | 396 ms (396 to 397) | 2.99× (2.98 to 2.99) |

A cloned voice starts later than a designed one here. The MLX engine
reads the whole reference clip and its transcript before the first
frame; with our 23 s clip that step alone took 0.19 s. A request with
`"xvec_only": true` reads the clip only for its speaker embedding and
leaves the clip and its transcript out of that step. It started after
195 ms in one test. We did not measure how close that voice stays to the
clip.

A designed and a cloned voice requested at the same moment, the long
line each:

| `QWEN_TTS_LOCK` | Designed voice | Cloned voice | Both together |
| --- | --- | --- | --- |
| `per-model` (the profile) | 149 ms to first audio, 1.72× | 541 ms, 1.54× | 3.1 s of audio per second |
| `global` | whichever request arrives first runs at full speed | the other one waits for it: 7 to 9 s to first audio | 3.1 s of audio per second |

The weights come in several sizes. Smaller ones are faster and need
less memory:

| `TTS_MLX_QUANT` | On disk, both models | Memory in use (peak at start) | Designed, long line | Cloned, long line | First audio, medium line: designed, cloned | Two at once: designed, cloned |
| --- | --- | --- | --- | --- | --- | --- |
| `8bit` (the profile) | 5.8 GB | 6.4 GB (11 GB) | 3.25× | 2.99× | 133 ms, 369 ms | 1.72×, 1.54× |
| `6bit` | 5.0 GB | 5.6 GB (10 GB) | 3.58× | 3.29× | 126 ms, 365 ms | 1.92×, 1.69× |
| `4bit` | 4.4 GB | 4.9 GB (9.9 GB) | 4.15× | 3.76× | 115 ms, 351 ms | 2.24×, 1.94× |

The unquantized `bf16` conversion was the slowest: 2.3× for a designed
voice, measured in the engine without the server. We did not measure a
`5bit` pair.

To see whether the smaller weights damage the speech, each size spoke
12 lines twice with a designed and twice with a cloned voice (48 takes
per size). Whisper large-v3-turbo wrote down every take, and the
model's speaker encoder compared each cloned take with the reference
clip:

| `TTS_MLX_QUANT` | Words heard differently, of 860 | Takes far too short or long | Likeness of cloned takes to the clip: median (lowest) |
| --- | --- | --- | --- |
| `8bit` | 3 | 0 of 48 | 0.992 (0.981) |
| `6bit` | 5 | 0 of 48 | 0.993 (0.981) |
| `4bit` | 4 | 0 of 48 | 0.991 (0.978) |

Ten of those twelve words are "I am" written down as "I'm". This check
finds broken or wrong speech. It does not find a subtle loss of sound
quality: we ran no listening test. The profile stays at 8 bit, the
largest of the quantized sizes. `4bit` is the choice for a Mac with
16 GB, and for more speed.

Frames per chunk (`QWEN_TTS_CHUNK_SIZE`, 8-bit weights, `global`,
medium line for first audio and long line for speed):

| Chunk | First audio, designed | First audio, cloned | Speed, designed | Speed, cloned |
| --- | --- | --- | --- | --- |
| `2` | 91 ms | 337 ms | 2.92× | 2.71× |
| `4` (the profile) | 134 ms | 370 ms | 3.26× | 3.02× |
| `8` | 227 ms | 480 ms | 3.34× | 3.04× |

How this was measured, on 3 December 2026:

- **MacBook Pro, M4 Pro** (14 CPU cores, 20 GPU cores, 48 GB), macOS
  26.5, on mains power. The Mac was in ordinary use; we started no other
  GPU work and did not check what else used the GPU. Python 3.12, mlx
  0.32.5, mlx-audio 0.6.9.
- **The script** is the same `scripts/bench.py`, run on the Mac itself.
  The cloned voice is a designed voice kept with `scripts/voice.py lock`:
  a 23 s clip with its transcript.
- **Not measured:** a language model generating on the same Mac at the
  same time, a Mac with less memory, and any other chip.

## Voice library

A voice is two files in the voices folder (`./voices`, or `/app/voices`
in the container):

```
voices/narrator.wav    reference clip
voices/narrator.txt    its transcript
```

Use the file name without the extension as `voice` with
`model: qwen3-tts-clone`. At start the server encodes every voice that
has a transcript, so the first request for a voice is as fast as any
other. Our reference clips are 28 to 42 s long.

## API reference

### Endpoints

| Endpoint | What it does |
| --- | --- |
| `GET /health` | readiness, load and settings |
| `GET /v1/models` | the loaded models: `qwen3-tts`, `qwen3-tts-clone` |
| `GET /v1/audio/voices` | the voice library |
| `POST /v1/audio/speech` | OpenAI body plus Qwen3 fields; returns audio as it is generated |

### `GET /health`

```json
{
  "status": "ok",
  "ready": true,
  "backend": "faster-qwen3-tts",
  "streaming": true,
  "chunk_size": 8,
  "chunk_schedule": [2, 4, 8],
  "sample_rate": 24000,
  "design_loaded": true,
  "clone_loaded": true,
  "custom_loaded": false,
  "voices_dir": "/app/voices",
  "voice_count": 13,
  "busy": 0,
  "queued": 0,
  "wedged": false,
  "lock_mode": "per-model",
  "runaway_guard": {"version": "2.3", "cap_basis": "estimated_spoken_chars+3/break",
                    "max_frames_per_char": 1.6, "max_frames_base": 35.0, "trailing_silence_s": 0.0,
                    "silence_arm_frames_per_char": 1.1, "caps_fired": 0, "silence_stops": 0}
}
```

`status` is `ok`, or `wedged` when a running request has made no
progress for 45 s; `deploy/tts-watchdog.sh` restarts the service on
that. `busy` and `queued` count requests that are generating and
waiting.

`server_mlx.py` reports `"backend": "mlx-audio"` and a single value in
`chunk_schedule`, and adds two fields: `versions` (of `mlx` and
`mlx-audio`) and `models` (the two model folders it loaded).

### `GET /v1/audio/voices`

```json
{"object": "list", "data": [{"id": "narrator", "path": "/voices/narrator.wav", "has_transcript": true}]}
```

### `POST /v1/audio/speech`

Only `input` is required.

| Field | Type, default | Notes |
| --- | --- | --- |
| `input` | string, required | Text to speak. |
| `model` | string, `qwen3-tts` | `qwen3-tts` (VoiceDesign) or `qwen3-tts-clone` (clone). `tts-1` is treated as `qwen3-tts`. |
| `mode` | string | `voice_design` or `voice_clone`. Overrides the choice made from `model`. |
| `voice` | string, `alloy` | Clone: a voice id from the library. VoiceDesign: used only when no description is given, as `Speak naturally as voice '<voice>'.`, so a description sent here still reaches the model. |
| `instructions` | string | VoiceDesign: the voice description. Aliases: `instruct`, `prompt`. |
| `ref_audio` | string | Clone from this clip instead of a library voice: a `/voices/<file>` path, a path on the server, or a `data:` URL with base64 audio. |
| `ref_text` | string | Transcript of `ref_audio`. Defaults to the `.txt` beside the clip. |
| `response_format` | string, `wav` | `wav`, `pcm` (raw s16le mono, the format to use for live playback) or `flac`. Anything else is refused with `400`. |
| `stream` | bool, `false` | Marks the request as live, see [Scheduling](#scheduling). `wav` and `pcm` bodies are sent as they are generated either way. |
| `language` | string | A full name such as `English` or `Chinese`. Default: the server's `QWEN_TTS_LANGUAGE` (`English`). |
| `max_new_tokens` | int | Upper bound on codec frames (12.5 per second of audio). The server also applies its own cap, see [Runaway guard](#runaway-guard). |
| `temperature`, `top_k`, `top_p`, `do_sample` | | Clone sampling. Defaults come from the settings (`0.5`, `30`, `0.9`, on in our profiles). VoiceDesign uses fixed sampling (0.9, 50, 1.0) and ignores these. |
| `xvec_only` | bool, `false` | Clone from the speaker embedding only. |
| `append_silence` | bool, `true` | Append silence to the clone prompt. |
| `non_streaming_mode` | bool | How the text is fed to the model: all at once (`true`), or one token per step. Default `true`, except for a clone request with `stream` and `pcm`. It does not change how audio is delivered. |
| `speed`, `seed` | | Accepted and ignored. |

A request with `ref_audio` and `model: qwen3-tts` is treated as a clone.

On a Mac (`server_mlx.py`) the same fields apply, with these
differences. `append_silence` and `non_streaming_mode` are accepted and
ignored. On a cloned voice `"do_sample": false` decodes greedily; a
designed voice ignores it, as on `server.py`. A `language` the model
does not know is refused with `400`, and `auto` lets the model decide.
A cloned voice with a transcript runs with the engine's repetition
penalty for cloning, 1.5.

### Responses

| Format | Body |
| --- | --- |
| `pcm` | raw s16le mono at 24 kHz, sent chunk by chunk |
| `wav` | a WAV header with an open length, then the same chunks |
| `flac` | one complete file after generation ends |

The sample rate is in `/health` (`sample_rate`) and in the WAV header.
The server sends no custom response headers.

Errors arrive before any audio: `400` for empty text or an unsupported
format, `404` for an unknown voice or reference clip, `503` when the
model for that mode is not loaded.

### Authentication

There is none. The server does not read the `Authorization` header, so a
client may send any key. `deploy/run-tts.sh` and
`deploy/run-tts-mac.sh` bind to `127.0.0.1` for that reason. To serve other machines, set `TTS_HOST` and limit who can
reach the port with a firewall or put a proxy with authentication in
front. Never expose the port to the internet.

## Streaming

`"response_format": "pcm"` with `"stream": true` gives raw audio that
can be piped straight into playback.

```bash
curl -N -X POST http://127.0.0.1:8002/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "input": "Streaming means playback starts before generation finishes.",
    "instructions": "A bright, expressive female voice with natural pacing.",
    "response_format": "pcm",
    "stream": true
  }' | pw-play --rate 24000 --format s16 --channels 1 -
```

(`aplay -r 24000 -f S16_LE -c 1` works as well.)

```python
import requests

with requests.post(
    "http://127.0.0.1:8002/v1/audio/speech",
    json={
        "input": "Streaming means playback starts before generation finishes.",
        "instructions": "A bright, expressive female voice with natural pacing.",
        "response_format": "pcm",
        "stream": True,
    },
    stream=True,
) as r:
    r.raise_for_status()
    for chunk in r.iter_content(chunk_size=4096):
        play(chunk, 24000)  # feed your audio sink as chunks arrive
```

When the client disconnects, generation stops and the GPU is free for
the next request. A voice agent uses this for barge-in.

## Voice design

With `model: qwen3-tts`, `instructions` is a free description of the
voice, applied per request:

- `"A neutral, friendly adult voice with clear pronunciation, moderate pace, and natural intonation."`
- `"An elderly British man, gravelly and warm, slow and deliberate."`
- `"A cheerful young woman with a slight French accent, energetic pacing."`

To hear a description and to keep the voice you like as a library
voice, so it sounds the same every time:

```bash
python3 scripts/voice.py audition --description "An elderly British man, gravelly and warm, slow and deliberate."
python3 scripts/voice.py lock narrator --description "An elderly British man, gravelly and warm, slow and deliberate."
```

`lock` writes `voices/narrator.wav` and `voices/narrator.txt`. The voice is
then `"model": "qwen3-tts-clone", "voice": "narrator"`, with no restart.
More in [personas.md](skills/qwen3-tts-voice/references/personas.md).

## Voice clone

```bash
# a voice from the library
curl -X POST http://127.0.0.1:8002/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-tts-clone","input":"Hello from the library.","voice":"narrator"}' \
  --output clone.wav

# or a reference clip sent with the request
curl -X POST http://127.0.0.1:8002/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3-tts-clone",
    "input": "This sentence is spoken in the cloned voice.",
    "ref_audio": "/voices/narrator.wav",
    "ref_text": "Transcript of the reference clip."
  }' --output clone.wav
```

Clone voices are erratic on very short text: a bare "Hmm." came out
between 0.4 and 3.8 s long in our tests. A voice agent that needs short
fillers should synthesize them once, check them and replay them.

## OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8002/v1", api_key="unused")
with client.audio.speech.with_streaming_response.create(
    model="qwen3-tts",
    input="The quick brown fox jumps over the lazy dog.",
    voice="alloy",
    instructions="A bright, expressive female voice with clear pronunciation.",
    response_format="wav",   # wav, pcm or flac; mp3 is not supported
) as resp:
    resp.stream_to_file("speech.wav")
```

## Settings

Settings are environment variables, read from the file `TTS_ENV` points
at. Each has a command-line flag of the same meaning
(`python server.py --help`). Two profiles for `server.py` are in
`deploy/`: `tts.env.rtx5090` and `tts.env.dgx-spark`. The Mac has its
own, `tts.env.mac`; see [Settings on a Mac](#settings-on-a-mac).

| Variable | Default | RTX 5090 | DGX Spark | Meaning |
| --- | --- | --- | --- | --- |
| `QWEN_TTS_CHUNK_SCHEDULE` | `8` | `2,4,8` | `4,6,8` | Codec frames per streamed chunk; the last value repeats. A small first chunk gives earlier first audio. |
| `QWEN_TTS_COMPILE` | `none` | `max-autotune-no-cudagraphs` | same | `torch.compile` mode for the decode step and the predictor loop, applied before CUDA-graph capture. |
| `QWEN_TTS_LOCK` | `global` | `per-model` | `global` | `global`: one generation at a time. `per-model`: a designed and a cloned voice generate at once, each on its own CUDA stream. |
| `QWEN_TTS_CLONE_REPLICAS`, `QWEN_TTS_DESIGN_REPLICAS` | `1` | `1` | `1` | Copies of a model. Two clone copies let two cloned voices speak at once, for about 4.4 GB more. Needs `per-model`. |
| `QWEN_TTS_CLONE_REF_CTX` | `25` | `25` | `25` | Reference frames used as acoustic context for the first clone chunks. `0` uses the whole clip, which stalls playback with long clips. |
| `QWEN_TTS_MAX_SEQ_LEN` | `2048` | `2048` | `2048` | Static KV cache length. |
| `QWEN_TTS_DECODE_LOOP` | `synclight` | `synclight` | `synclight` | Frame loop. `synclight` syncs with the GPU once per chunk; `upstream` is the engine's own loop. |
| `QWEN_TTS_LIVE_MAX_CHARS` | `300` | `300` | `300` | Requests up to this length count as live even without `stream`. |
| `QWEN_TTS_CLONE_TEMPERATURE`, `_TOP_K`, `_TOP_P`, `_DO_SAMPLE` | `0.5`, `20`, `0.9`, `1` | `0.5`, `30`, `0.9`, `1` | same | Clone sampling when the request sets none. |
| `QWEN_TTS_MAX_FRAMES_PER_CHAR`, `QWEN_TTS_MAX_FRAMES_BASE` | `1.6`, `35` | same | same | Runaway guard, see below. `0` turns the cap off. |
| `QWEN_TTS_TRAILING_SILENCE_S` | `2.0` | `0` | `0` | Stop after this much trailing near-silence. Off in both profiles, see below. |
| `QWEN_TTS_EXIT_ON_CUDA_ERROR` | `0` | `1` | unset | Exit on a CUDA error so the service manager restarts the server. |
| `QWEN_TTS_GRAPH_DECODE_MAX` | `0` | `0` | `0` | CUDA-graph the codec decoder for windows up to this many frames. Bit-exact, but no gain in our tests. |
| `QWEN_TTS_LANGUAGE` | `English` | | | Language when a request names none. |
| `QWEN_TTS_VOICES_DIR`, `QWEN_TTS_DESIGN_MODEL`, `QWEN_TTS_CLONE_MODEL` | `voices`, `models/...` | | | Folders. `deploy/run-tts.sh` sets them from `TTS_VOICES_DIR` and `TTS_MODELS_DIR`. Models are local folders, not Hub ids. |

On the RTX 5090 the server holds 9.8 GB of GPU memory with both models
loaded. What we tried and rejected on that card, with the numbers, is in
the [realtime voice page](https://github.com/AEON-7/matrix-voip-agent/blob/main/docs/REALTIME-VOICE.md#what-the-tts-benchmark-showed).

### Settings on a Mac

`deploy/run-tts-mac.sh` reads these from `deploy/tts.env`, a copy of
`deploy/tts.env.mac`, and hands them to `server_mlx.py`
(`python server_mlx.py --help` lists its flags). `TTS_MLX_QUANT` is
read by the installer and the launcher, not by the server:

| Variable | Default | `tts.env.mac` | Meaning |
| --- | --- | --- | --- |
| `TTS_MLX_QUANT` | `8bit` | `8bit` | Which weights the installer downloads and the launcher loads: `8bit`, `6bit`, `5bit`, `4bit` or `bf16`. See [Speed on Apple silicon](#speed-on-apple-silicon). |
| `QWEN_TTS_CHUNK_SIZE` | `4` | `4` | Codec frames per streamed chunk. One size for the whole stream. |
| `QWEN_TTS_LOCK` | `global` | `per-model` | `global`: one generation at a time. `per-model`: a designed and a cloned voice generate side by side and share the speed. Use `global` when a language model generates on the same Mac while speech is made. |
| `QWEN_TTS_LIVE_MAX_CHARS` | `300` | `300` | As above. |
| `QWEN_TTS_CLONE_TEMPERATURE`, `_TOP_K`, `_TOP_P`, `_DO_SAMPLE` | `0.5`, `20`, `0.9`, `1` | `0.5`, `30`, `0.9`, `1` | Clone sampling when the request sets none. |
| `QWEN_TTS_MAX_FRAMES_PER_CHAR`, `QWEN_TTS_MAX_FRAMES_BASE`, `QWEN_TTS_TRAILING_SILENCE_S` | `1.6`, `35`, `2.0` | `1.6`, `35`, `0` | The runaway guard, as below. |
| `QWEN_TTS_LANGUAGE`, `QWEN_TTS_VOICES_DIR`, `QWEN_TTS_DESIGN_MODEL`, `QWEN_TTS_CLONE_MODEL` | | | As above. `deploy/run-tts-mac.sh` sets the folders. |

It does not read the variables that steer the CUDA engine:
`QWEN_TTS_CHUNK_SCHEDULE`, `QWEN_TTS_COMPILE`, the `_REPLICAS` pair,
`QWEN_TTS_CLONE_REF_CTX`, `QWEN_TTS_MAX_SEQ_LEN`, `QWEN_TTS_DECODE_LOOP`,
`QWEN_TTS_EXIT_ON_CUDA_ERROR` and `QWEN_TTS_GRAPH_DECODE_MAX`.

What else differs from `server.py`:

- One chunk size in place of a schedule. The MLX decoder decodes only
  the new frames of each chunk, so small chunks cost little.
- One worker thread does all generation. With `per-model` a designed
  and a cloned voice take turns, one chunk each. Two requests for the
  same model always run one after the other.
- No CustomVoice model and no model copies.
- The model has no minimum length on this engine. When a take comes out
  empty the server asks for it again, up to three times in all.

### Scheduling

Requests wait in a first-in, first-out queue with two classes. Live
requests (`stream: true`, or text up to `QWEN_TTS_LIVE_MAX_CHARS`) go
ahead of long non-streaming jobs. A request whose client has gone away
leaves the queue.

### Runaway guard

Now and then the model does not stop at the end of the text and keeps
producing sound. One 113-character line ran for 27 s. The server
therefore caps the frames of every request:

```
cap = ceil(1.6 × estimated spoken length + 35)
```

Normal speech needs 0.75 to 0.95 frames per character. The estimate is
the character count, raised for text that is spoken longer than it is
written: digits, symbols such as `$` and `%`, acronyms, hex strings,
emoji, laughter, and three more per sentence break. The log has a
`runaway cap fired` line each time, and `/health` counts them.

The second guard, stopping on trailing silence, is off in both
profiles. In production it cut 2 of 57 clone requests short, and one
clone paused for 2.16 s and then went on speaking, which a silence rule
cannot tell from a runaway. The cap bounds every runaway on its own.

## Running as a service

`deploy/qwen3-tts.service` is a systemd user unit that starts
`deploy/run-tts.sh` and restarts it on exit.
`deploy/qwen3-tts-watchdog.timer` runs `deploy/tts-watchdog.sh` every
two minutes, which restarts the unit when `/health` does not answer or
reports `wedged`.

On a host that shares memory with a large LLM, such as the DGX Spark,
start the LLM first and let TTS load only when enough memory is free.
Ours waited for 25 GB available before loading.

For the Mac the repository has no service definition and no watchdog.
Run `deploy/run-tts-mac.sh` in a terminal or under your own launchd
job.

## What the server changes at start

- If `/voices` does not exist and the process may create it, it becomes
  a link to the voices folder.
- If the installed `qwen_tts` package reads `config.rope_theta` without
  a fallback, the server patches that one line in the installed file
  before it loads the package. Without the patch the codec fails to
  load with current `transformers`.

`server_mlx.py` does neither. It only creates the voices folder when it
is missing.

## Wire it into a Matrix voice agent

```
+-------------+   WebRTC    +--------------------+   HTTP    +------------+
| Matrix      | <---------> | matrix-voip-agent  | --------> | qwen3-tts  |
| homeserver  |             | (PipeWire bridge)  |           | (this)     |
+-------------+             |                    |           +------------+
                            |                    |     HTTP  +------------+
                            |                    | --------> | LLM main   |
                            |                    |           +------------+
                            |                    |     HTTP  +------------+
                            |                    | --------> | qwen3-asr  |
                            +--------------------+           +------------+
```

[**matrix-voip-agent**](https://github.com/AEON-7/matrix-voip-agent) is a
headless WebRTC bridge that answers Matrix calls and pipes audio to and
from these servers. In its `.env`:

```bash
VOXTRAL_ENABLED=true
VOXTRAL_BASE_URL=http://${TTS_HOST}:8002/v1
VOXTRAL_MODEL=qwen3-tts            # qwen3-tts-clone for a library voice
VOXTRAL_VOICE_DESCRIPTION="A warm, expressive adult voice with natural cadence."
VOXTRAL_STREAMING=true
```

With the agent's stream response mode and this server on an RTX 5090,
first words on a real call came after 0.9 to 1.9 s. The full
walkthrough is in
[docs/INTEGRATIONS.md](docs/INTEGRATIONS.md).

## Recommended pairing

| Service | Repo | Purpose |
| --- | --- | --- |
| LLM main | [aeon-7/Qwen3.6-27B-AEON-Ultimate-Uncensored-DFlash](https://github.com/AEON-7/Qwen3.6-27B-AEON-Ultimate-Uncensored-DFlash) | reasoning and chat |
| ASR | [aeon-7/qwen3-asr-server](https://github.com/AEON-7/qwen3-asr-server) | speech to text |
| **TTS** (this repo) | the streaming server | text to speech |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Support the work

AEON-7 models, drafters and tools are built and trained independently, on my own hardware. If they're useful to you, please consider supporting development.

Patreon wrongfully shut down our account without notice and never responded to our appeals, so we built something even better. You can now support the work on **LotusMake**: buy us a Lotus Tea, fund GPU hours, back a project you want to see done, or subscribe for early and full access to publications while supporting what we build. You can become a creator there too: join, apply to become a creator, and get paid for the work you do in public.

[![Buy me a coffee on LotusMake](https://lotusmake.com/badges/coffee-light.v2.svg)](https://lotusmake.com/support) [![Subscribe on lotusmake.com](https://lotusmake.com/badges/subscribe-light.v2.svg)](https://lotusmake.com/support?mode=tiers)

**[AEON FORGE on LotusMake → lotusmake.com/c/aeon-forge](https://lotusmake.com/c/aeon-forge)** · **[Subscribe for early and full access](https://lotusmake.com/support?mode=tiers&from=%2Fc%2Faeon-forge)**

Milestones unlock bigger work: reaching **500 paid supporters** will fund fine-tuning larger models and bigger project releases. Subscribers also get early access to new releases, such as the [AEON DFlash2 drafter](https://huggingface.co/AEON-7/AEON-DFlash2-Qwen3.8-27B).

## Credits and citations

This server is a layer over other people's work. The model, both
engines and the weights are theirs.

| Work | By | What it does here | License |
| --- | --- | --- | --- |
| [**Qwen3-TTS**](https://github.com/QwenLM/Qwen3-TTS): the model, its 12 Hz codec and the `qwen-tts` package | the Qwen team at Alibaba Cloud | Every voice this server makes. The weights are [VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign) and [Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | Apache-2.0 |
| [**faster-qwen3-tts**](https://github.com/andimarafioti/faster-qwen3-tts) | Andres Marafioti | The CUDA-graph engine under `server.py`. `server.py` descends from its example server, and its sampling, frame loop and streaming decode follow the engine's own | MIT |
| [**qwen-tts-hf**](https://pypi.org/project/qwen-tts-hf/) | an unofficial build of the Qwen team's `qwen-tts` package for Transformers 5; its source repository is [andimarafioti/Qwen3-TTS](https://github.com/andimarafioti/Qwen3-TTS/tree/distribution/qwen-tts-hf) | The model code `server.py` loads | Apache-2.0 |
| [**dgx-spark-faster-qwen3-tts**](https://github.com/mARTin-B78/dgx-spark-faster-qwen3-tts) | mARTin-B78 | Related work: a packaging of the same engine for the DGX Spark (GB10, arm64, CUDA 13), the machine this server was first built for. Not part of this repository | MIT |
| [**mlx-audio**](https://github.com/Blaizzy/mlx-audio) (now at Neywa-Labs/mlx-audio) | Prince Canuma and its contributors | The engine under `server_mlx.py`: its Qwen3-TTS model, streaming decoder and loaders | MIT |
| [**MLX**](https://github.com/ml-explore/mlx) | Apple machine learning research | The array framework mlx-audio runs on | MIT |
| [**mlx-community**](https://huggingface.co/mlx-community) conversions of the weights | the MLX community on Hugging Face | The weights the Mac server loads | Apache-2.0 on the model cards we read |
| [**Whisper**](https://github.com/openai/whisper) large-v3-turbo | OpenAI | The recogniser in the quality check under [Speed on Apple silicon](#speed-on-apple-silicon) | MIT |

faster-qwen3-tts in turn credits
[Qwen3-TTS-streaming](https://github.com/dffdeeq/Qwen3-TTS-streaming) by
dffdeeq for streaming code it adapted and
[nano-qwen3tts-vllm](https://github.com/tsdocode/nano-qwen3tts-vllm) by
tsdocode as the inspiration for its use of CUDA graphs.

The servers also stand on PyTorch and torchaudio, Hugging Face
Transformers, Accelerate and Hub, ONNX Runtime, FastAPI, Starlette,
Uvicorn, Pydantic, NumPy and python-soundfile, at the versions in
`requirements.txt` and `requirements-mlx.txt`.

Which parts of this repository are adapted from which project, and the
copyright and license notices, are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The notice for the
adapted code is also printed at the head of `server.py` and
`server_mlx.py`.

### Citations

If you publish work made with this server, cite the model, and the
engine you ran. The first three entries are the ones their authors ask
for.

The model:

```bibtex
@article{Qwen3-TTS,
  title={Qwen3-TTS Technical Report},
  author={Hangrui Hu and Xinfa Zhu and Ting He and Dake Guo and Bin Zhang and Xiong Wang and Zhifang Guo and Ziyue Jiang and Hongkun Hao and Zishan Guo and Xinyu Zhang and Pei Zhang and Baosong Yang and Jin Xu and Jingren Zhou and Junyang Lin},
  journal={arXiv preprint arXiv:2601.15621},
  year={2026}
}
```

On a Mac, the engine and its framework:

```bibtex
@misc{mlx-audio,
  author = {Canuma, Prince},
  title = {MLX Audio},
  year = {2025},
  howpublished = {\url{https://github.com/Blaizzy/mlx-audio}},
  note = {Audio processing library for Apple Silicon with TTS, STT, and STS capabilities.}
}

@software{mlx2023,
  author = {Awni Hannun and Jagrit Digani and Angelos Katharopoulos and Ronan Collobert},
  title = {{MLX}: Efficient and flexible machine learning on Apple silicon},
  url = {https://github.com/ml-explore},
  version = {0.0},
  year = {2023},
}
```

On an NVIDIA machine, the engine. Its repository offers no entry of its
own, so this one is ours:

```bibtex
@misc{faster-qwen3-tts,
  author = {Marafioti, Andres},
  title = {Faster Qwen3-TTS},
  year = {2026},
  howpublished = {\url{https://github.com/andimarafioti/faster-qwen3-tts}}
}
```

The recogniser in our quality check:

```bibtex
@article{radford2022whisper,
  title={Robust Speech Recognition via Large-Scale Weak Supervision},
  author={Alec Radford and Jong Wook Kim and Tao Xu and Greg Brockman and Christine McLeavey and Ilya Sutskever},
  journal={arXiv preprint arXiv:2212.04356},
  year={2022}
}
```

## Documentation index

- [docs/MODELS.md](docs/MODELS.md): the Qwen3-TTS variants
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): full-stack topology with an LLM, ASR and Matrix
- [docs/INTEGRATIONS.md](docs/INTEGRATIONS.md): Matrix voice calls, OpenAI SDK, OpenWebUI, Home Assistant, raw HTTP
- [agents.md](agents.md): bring-up runbook for an AI agent
- [skills/qwen3-tts-voice](skills/qwen3-tts-voice/SKILL.md): the agent skill, with [platforms](skills/qwen3-tts-voice/references/platforms.md), [settings](skills/qwen3-tts-voice/references/settings.md), [connecting an agent](skills/qwen3-tts-voice/references/connect.md) and [voices for personas](skills/qwen3-tts-voice/references/personas.md)
- [scripts/voice.py](scripts/voice.py): hear a described voice, and keep one as a library voice
- [scripts/smoke.py](scripts/smoke.py), [scripts/bench.py](scripts/bench.py): the check after a start, and the speed benchmark
- [legacy/README.md](legacy/README.md): the v0.1 build
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md): the projects this one is built on, their licenses and copyright notices

## License

Apache-2.0. The model weights are published by Qwen, also under
Apache-2.0; see the
[model card](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign).
The 8-bit MLX conversions carry the same license on their model cards.

The engines and libraries keep their own licenses, MIT for
faster-qwen3-tts, mlx-audio and MLX. `server.py` and `server_mlx.py`
contain code adapted from faster-qwen3-tts; its notice is at the head of
both files and in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The API follows the
shape of OpenAI's speech endpoint so that existing clients work; this
project is independent and not affiliated with Alibaba, OpenAI, Apple
or NVIDIA.
