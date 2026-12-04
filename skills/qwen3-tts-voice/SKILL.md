---
name: qwen3-tts-voice
description: >
  Set up, tune and use qwen3-tts-server, a local streaming text-to-speech server
  for Qwen3-TTS with an OpenAI-compatible /v1/audio/speech endpoint. USE THIS
  SKILL when the user asks to: install or start local text-to-speech; give an
  agent, assistant, bot or persona a voice; design a voice from a description;
  clone a voice or add one to the voice library; make a voice stay the same
  between requests; connect a voice agent or an OpenAI-style client to the
  server; choose settings for an RTX desktop GPU, an NVIDIA DGX Spark or an
  Apple silicon Mac; or check why speech is slow, late or refused.
---

# Qwen3-TTS voice: set up, connect, give a persona a voice

You are working with **qwen3-tts-server**. Facts that never change:

- It serves `POST /v1/audio/speech` on port **8002** and sends audio while it
  is still generating.
- Two models are loaded at once. `qwen3-tts` speaks in a voice you
  **describe** in words. `qwen3-tts-clone` speaks in a voice from the
  **library** (a reference clip and its transcript).
- Audio comes back as `wav`, `pcm` or `flac`. A request for `mp3` or `opus`
  is refused with `400`.
- There is **no authentication**. The launcher and the Docker command in
  this skill bind it to `127.0.0.1`. Keep that binding unless the user asks
  for more.
- It needs an **NVIDIA GPU** with about 10 GB of memory free, or an **Apple
  silicon Mac**. On the Mac a second server file, `server_mlx.py`, answers
  the same API on MLX (see `references/platforms.md`, section D).

The repository is https://github.com/AEON-7/qwen3-tts-server. Work from its
root folder. `agents.md` there is the bring-up runbook; this skill adds the
choice of machine, the settings, the agent wiring and the voices.

## 0. Rules

Ask the user first, and wait for a yes, before you:

1. run anything with `sudo`, or install system packages;
2. download the models (8.5 GB; on a Mac 5.8 GB, or 4.4 GB for the 4-bit
   weights) or the image (about 13 GB on disk): say the size;
3. make the server reachable from other machines (`TTS_HOST`, a firewall
   rule, a port forward);
4. make it start at boot;
5. add, replace or delete a voice in the library;
6. clone a voice from a recording of a person.

Never:

- expose port 8002 to the internet;
- write a host address, a token or a password into a file that is committed;
- clone a real person's voice unless the user states they have the right to
  it (their own voice, a licensed voice, a public-domain recording). When
  unsure, use a described voice: it imitates no one;
- change the pinned versions in `requirements.txt` or `requirements-mlx.txt`
  in passing.

## 1. Find out what machine this is

```bash
uname -sm                              # Linux x86_64 | Linux aarch64 | Darwin arm64
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
grep -qi microsoft /proc/version 2>/dev/null && echo "this Linux is WSL2 on Windows"
```

| You see | Go to | Settings profile |
| --- | --- | --- |
| Linux x86_64 with an NVIDIA GPU | `references/platforms.md` A | `deploy/tts.env.rtx5090` |
| Linux aarch64, GPU name contains `GB10` (NVIDIA DGX Spark) | `references/platforms.md` B | `deploy/tts.env.dgx-spark` |
| Windows, or Linux that reports WSL2 | `references/platforms.md` C | `deploy/tts.env.rtx5090` |
| Darwin arm64 (an Apple silicon Mac) | `references/platforms.md` D | `deploy/tts.env.mac` |
| Darwin x86_64 (an Intel Mac) | `references/platforms.md` D, "The Mac as a client" | none: the server runs elsewhere |
| Linux or Windows with no NVIDIA GPU, or under 10 GB free | stop and tell the user | |

Which profile on an NVIDIA machine, in one rule: **if a large language model
generates on the same GPU while speech is made, use `dgx-spark`. Otherwise use
`rtx5090`.** A Mac has one profile, `mac`. The reasons and every value are in
`references/settings.md`.

## 2. Bring it up

Follow the section of `references/platforms.md` chosen above. The shortest
path, with Docker and the NVIDIA runtime already installed (on Windows use
the Python path of section C instead):

```bash
git clone https://github.com/AEON-7/qwen3-tts-server      # the scripts and this skill
cd qwen3-tts-server
IMAGE=ghcr.io/aeon-7/qwen3-tts-server:streaming
docker pull "$IMAGE"
mkdir -p models voices
for m in Qwen3-TTS-12Hz-1.7B-VoiceDesign Qwen3-TTS-12Hz-1.7B-Base; do
  docker run --rm -v "$PWD/models:/app/models" "$IMAGE" \
    hf download "Qwen/$m" --local-dir "/app/models/$m"
done
docker run -d --name qwen3-tts --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=all \
  -p 127.0.0.1:8002:8002 \
  -v "$PWD/models:/app/models:ro" -v "$PWD/voices:/app/voices" -v qwen3-tts-cache:/app/cache \
  --restart unless-stopped "$IMAGE"
```

On a DGX Spark add `-e TTS_ENV=/app/deploy/tts.env.dgx-spark` to the
`docker run -d` command, and read `references/platforms.md` B first.

On a Mac there is no Docker path. Use the commands of
`references/platforms.md` D.

## 3. Wait, then check

The port opens only after warm-up. The first start compiles: about 4 minutes
on an RTX 5090, about 3 minutes on a DGX Spark. Later starts take 30 to 80 s.
Until then connections are refused; that is not a failure. A Mac compiles
nothing and is ready within seconds.

```bash
for i in $(seq 1 120); do                       # at most 10 minutes
  curl -sf -m 2 http://127.0.0.1:8002/health | grep -q '"ready":true' && break; sleep 5
done
curl -sf -m 2 http://127.0.0.1:8002/health | grep -q '"ready":true' || echo "NOT READY: read the log"
python3 scripts/smoke.py          # in Docker: docker exec qwen3-tts python3 scripts/smoke.py
```

`smoke.py` must end without a `FAIL` line. Expect first audio near 0.1 s on
an RTX 5090, near 0.33 s on a DGX Spark, and on an M4 Pro Mac near 0.13 s for
a described voice and 0.37 s for a library voice. For full figures:
`python3 scripts/bench.py` (a few minutes of GPU work).

If it does not become ready, use the log table in `agents.md`.

## 4. Connect the agent

Read `references/connect.md`. In short:

- Same machine: base URL `http://127.0.0.1:8002/v1`, any API key.
- Voice by description: `"model": "qwen3-tts"`, `"instructions": "<description>"`.
- Voice from the library: `"model": "qwen3-tts-clone"`, `"voice": "<id>"`.
- Live playback: `"response_format": "pcm"`, `"stream": true`. A file:
  `"response_format": "wav"`.

One line to prove the path from where the agent runs:

```bash
curl -s http://127.0.0.1:8002/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input":"The voice path works.","instructions":"A calm adult narrator with a clear, even voice.","response_format":"wav"}' \
  --output path-check.wav
```

## 5. Give a persona its voice

Read `references/personas.md`. The loop is three steps:

```bash
# 1. hear a described voice; change the words until it fits the character
python3 scripts/voice.py audition --description "A calm adult narrator with a clear, even voice."

# 2. keep it (ask first): one take becomes a library voice
python3 scripts/voice.py lock narrator --description "A calm adult narrator with a clear, even voice."

# 3. speak with it: no restart is needed
python3 scripts/voice.py audition --voice narrator
```

Run `voice.py lock` on the server's own host, from the repository folder, so
it writes into the server's `voices/`. The server reads a new voice on first
use. A restart (`docker restart qwen3-tts` or
`systemctl --user restart qwen3-tts`, then wait for ready as in section 3)
encodes every voice at start; do that only when nobody is using the server.
A new voice needs no restart on a Mac either. To restart there, stop the
server and start the launcher again (`references/platforms.md` D).

## 6. Report

```
qwen3-tts-server: OK
- machine: <RTX ... | DGX Spark | Mac with ...>, profile <rtx5090 | dgx-spark | mac>
- address: <host>:8002, reachable from <this machine only | named hosts>
- smoke test: first audio <ms>, <x> realtime
- voices in the library: <ids>
- connected: <what now speaks through it>
- not done: <anything you were asked for and did not do, with the reason>
```

On failure give the `/health` output and the last 20 log lines. Never paste a
token or a password.

## References

- `references/platforms.md`: Linux with an NVIDIA GPU, DGX Spark, Windows with WSL2, Mac
- `references/settings.md`: the profiles, what each value does, when to change one
- `references/connect.md`: OpenAI-style clients, raw HTTP, a Matrix voice agent, another host
- `references/personas.md`: describing, auditioning, locking and cloning a voice; persona sheets
