# Connect an agent

The server speaks OpenAI's speech API: `POST /v1/audio/speech` with a JSON
body, audio in the reply. Anything that can make that request can speak.

## 1. The address

| Where the agent runs | Base URL | What must be true |
| --- | --- | --- |
| On the server's machine | `http://127.0.0.1:8002/v1` | nothing more |
| On Windows, server inside WSL2 on the same PC | `http://localhost:8002/v1` | WSL is running |
| On another machine, through an SSH tunnel | `http://127.0.0.1:8002/v1` | `ssh -N -L 8002:127.0.0.1:8002 USER@GPU_HOST` is running |
| On another machine, directly | `http://GPU_HOST:8002/v1` | the server listens beyond loopback and a firewall admits this machine only. Ask the user first |

Keep the host in a variable (`TTS_HOST`, `TTS_BASE_URL`). Never write an
address into a committed file.

Check from where the agent runs:

```bash
curl -s -m 5 "$TTS_BASE_URL/models"            # lists qwen3-tts and qwen3-tts-clone
```

## 2. The request

| Field | Use |
| --- | --- |
| `input` | the text to speak. The only required field |
| `model` | `qwen3-tts` for a described voice, `qwen3-tts-clone` for a library voice |
| `instructions` | the voice description, with `qwen3-tts` |
| `voice` | the library voice id, with `qwen3-tts-clone` |
| `response_format` | `pcm` for live playback, `wav` for a file, `flac` for a complete compressed file |
| `stream` | `true` marks the request as live: it is served ahead of long jobs. `wav` and `pcm` arrive as they are made either way; `flac` arrives whole |
| `language` | a full name such as `English` or `German`. Default: the server's setting |

**Not supported:** `mp3`, `opus`, `aac`. A request for one is refused with
`400`. Some clients ask for `mp3` unless told otherwise: set the format, or
that client cannot use this server as it is.

**Authentication:** none. The server ignores the `Authorization` header, so a
client that demands a key may send any string.

## 3. An OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8002/v1", api_key="unused")
with client.audio.speech.with_streaming_response.create(
    model="qwen3-tts",
    input="The quick brown fox jumps over the lazy dog.",
    voice="alloy",                    # required by the SDK; not used when instructions are given
    instructions="A bright, expressive female voice with clear pronunciation.",
    response_format="wav",
) as resp:
    resp.stream_to_file("speech.wav")
```

A library voice: `model="qwen3-tts-clone", voice="<id>"`, no `instructions`.

## 4. Plain HTTP, for an agent with a shell

Speak to the loudspeaker as the audio arrives (Linux):

```bash
curl -sN http://127.0.0.1:8002/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input":"Streaming means playback starts before generation finishes.","instructions":"A calm adult narrator with a clear, even voice.","response_format":"pcm","stream":true}' \
  | pw-play --rate 24000 --format s16 --channels 1 -
```

`aplay -r 24000 -f S16_LE -c 1` works in place of `pw-play`. `-N` matters:
without it curl holds the audio back.

To a file, on any system:

```bash
python3 scripts/voice.py audition --description "A calm adult narrator with a clear, even voice." --text "Your build has finished." --out say.wav
```

Then play it: `pw-play say.wav` or `aplay say.wav` (Linux), `afplay say.wav`
(macOS), `start say.wav` (Windows). For a server on another address put
`--base` before the command:
`python3 scripts/voice.py --base http://HOST:8002 audition ...`.

## 5. A Matrix voice agent

[matrix-voip-agent](https://github.com/AEON-7/matrix-voip-agent) answers
voice calls in a Matrix room and speaks through this server. In its `.env`
(the `VOXTRAL_` prefix is an old name; these keys drive this server):

```bash
VOXTRAL_ENABLED=true
VOXTRAL_BASE_URL=http://${TTS_HOST}:8002/v1
VOXTRAL_STREAMING=true

# a described voice
VOXTRAL_TTS_MODE=voice_design
VOXTRAL_MODEL=qwen3-tts
VOXTRAL_VOICE_DESCRIPTION="A warm, expressive adult voice with natural cadence."

# or a library voice
# VOXTRAL_TTS_MODE=voice_clone
# VOXTRAL_MODEL=qwen3-tts-clone
# VOXTRAL_VOICE=narrator
```

The call settings that go with it are in `settings.md`, "Settings on a voice
agent". One agent process is one persona with one voice; for many personas
see `personas.md`.

## 6. Other clients

Any framework that lets you set a base URL, a model name and a voice for
OpenAI-style speech can use the server, provided it can ask for `wav`,
`pcm` or `flac`. The notes for Open WebUI and Home Assistant in
`docs/INTEGRATIONS.md` were written for the first build and have not been
checked against this one: tell the user so before you rely on them.

## 7. When speech does not come

| What you see | Cause | Do |
| --- | --- | --- |
| connection refused | the server is not up, still warming up, or WSL is stopped | `curl /health`; wait for `"ready":true`; on Windows check WSL |
| `400` | empty text, or a format other than `wav`, `pcm`, `flac` | fix the request |
| `404` | no library voice of that id, or its clip is missing | `python3 scripts/voice.py list` |
| `503` | the model for that kind of voice is not loaded | read the server log |
| every request fails, `/health` answers | sticky CUDA error (seen under WSL2) | restart the server |
| the first word comes late on a call | the language model, not speech | measure with `python3 scripts/smoke.py`: first audio should be near 0.1 s (RTX 5090) or 0.33 s (DGX Spark) |
| a second voice waits for the first | `QWEN_TTS_LOCK=global` | see `settings.md` |
