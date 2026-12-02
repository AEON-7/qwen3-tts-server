# agents.md: bring-up runbook

Instructions for an AI agent to bring this TTS server up on a fresh
host. Self-contained: you do not need to read README.md first.

This brings up the **streaming server** (`server.py`, faster-qwen3-tts
engine, VoiceDesign plus voice clone). The first build, v0.1, lives in
`legacy/` and is what the published image
`ghcr.io/aeon-7/qwen3-tts-server:latest` contains (the streaming image
is the `:streaming` tag); see
[legacy/README.md](legacy/README.md). To tell which one answers a port:
`curl /health`. The streaming server reports
`"backend": "faster-qwen3-tts"` and `"ready"`; v0.1 reports only
`{"status":"ok","model_loaded":true}`.

For the choice of machine (Linux, DGX Spark, Windows with WSL2, Mac), the
reasons behind the settings, connecting an agent and giving a persona a
voice, read the skill in
[skills/qwen3-tts-voice/SKILL.md](skills/qwen3-tts-voice/SKILL.md).

## Preconditions

1. **GPU**: NVIDIA, about 10 GB of memory free for both models
   (9.8 GB measured on an RTX 5090). Check with `nvidia-smi`.
2. **Software**: Python 3.12 with a C compiler and the Python headers
   (`gcc`, `python3.12-dev`), or Docker with the NVIDIA runtime
   (`docker info | grep -i runtimes` must list `nvidia`).
3. **Disk**: about 8.5 GB for the two models, plus 7 GB for the Python
   environment or 13 GB for the image.
4. **Network**: HTTPS to `github.com`, `huggingface.co`, and `pypi.org`
   and `download.pytorch.org` (Python path) or `ghcr.io` (Docker path)
   for the install. None at run time.

## Decisions to make before you start

1. **Settings profile.** `deploy/tts.env.rtx5090` for a GPU that TTS has
   mostly to itself. `deploy/tts.env.dgx-spark` when the GPU is shared
   with a large LLM (one generation at a time, one compile thread).
2. **Who may reach the port.** The server has no authentication. Keep
   the default `127.0.0.1` unless the user asked for LAN access; then
   set `TTS_HOST=0.0.0.0` and make sure a firewall limits the port to
   the machines that need it. Ask the user before opening a firewall.
3. **Voices.** Clone mode needs reference clips. Ask the user for them;
   do not invent or download voices. VoiceDesign needs none.

## Bring-up: Python environment

```bash
git clone https://github.com/AEON-7/qwen3-tts-server
cd qwen3-tts-server
bash deploy/install.sh                      # venv + both models
cp deploy/tts.env.rtx5090 deploy/tts.env    # or tts.env.dgx-spark
```

As a systemd user unit (the unit file assumes the repo is at
`~/qwen3-tts-server`; edit its two paths otherwise):

```bash
mkdir -p ~/.config/systemd/user
cp deploy/qwen3-tts.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user start qwen3-tts
journalctl --user -u qwen3-tts -f           # wait for "Ready"
```

Start at boot only if the user asked for it:
`systemctl --user enable qwen3-tts` and `loginctl enable-linger "$USER"`.

For a foreground test run instead: `bash deploy/run-tts.sh`.

## Bring-up: Docker

```bash
git clone https://github.com/AEON-7/qwen3-tts-server
cd qwen3-tts-server
IMAGE=ghcr.io/aeon-7/qwen3-tts-server:streaming
docker pull "$IMAGE"                         # x86_64 and arm64; or: docker build -t "$IMAGE" .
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

## Wait for ready

The first start compiles and warms up: about four minutes on an RTX
5090. Later starts take about a minute. The port opens only after
warm-up; until then connections are refused.
Lines with `No valid triton configs` or `out of resource` during the
first start are the compiler trying kernel variants, not failures.

```bash
until curl -sf -m 2 http://127.0.0.1:8002/health | grep -q '"ready":true'; do sleep 5; done
echo "TTS ready"
```

If it does not become ready, read the log
(`journalctl --user -u qwen3-tts -n 80` or `docker logs --tail 80 qwen3-tts`).

| Log line | Cause | Fix |
| --- | --- | --- |
| `settings file not found` | no `deploy/tts.env` | copy a profile to `deploy/tts.env` or set `TTS_ENV` |
| `VoiceDesign path missing` / `No TTS models loaded` | the model folders are not where the launcher looks | run `deploy/install.sh`, or set `TTS_MODELS_DIR` |
| `Python.h: No such file` during compile | Python headers missing | install `python3.12-dev`, or set `C_INCLUDE_PATH` |
| `CUDA out of memory` | under 10 GB free | free GPU memory; on a shared GPU start the LLM first with a lower memory share |
| `CUDA error: unknown error` on every request | sticky CUDA fault, seen under WSL2 | restart the service; `QWEN_TTS_EXIT_ON_CUDA_ERROR=1` makes it exit by itself |

## Smoke test

```bash
python3 scripts/smoke.py                       # or: docker exec qwen3-tts python3 scripts/smoke.py
```

It checks `/health`, both models, the voice library, a designed voice as
WAV and as streamed PCM with time to first audio, a cloned voice when
the library has one, and two error replies. It exits non-zero when a
check fails.

For speed figures run `python3 scripts/bench.py` (a few minutes of GPU
work; README, "Speed", has our numbers to compare with).

## Adding a voice

Put `<id>.wav` and `<id>.txt` (the transcript of the clip) into the
voices folder and restart the service, so the voice is encoded at start.
Then `{"model":"qwen3-tts-clone","voice":"<id>","input":"..."}`.

To make a described voice permanent, `python3 scripts/voice.py lock <id>
--description "..."` writes both files from one take. Ask the user first.

## Wire a voice agent on another host

See [docs/INTEGRATIONS.md](docs/INTEGRATIONS.md). Do not put host
addresses into checked-in files; use a variable such as `TTS_HOST`.

## Tear-down

```bash
systemctl --user stop qwen3-tts                 # Python environment
docker rm -f qwen3-tts                          # Docker
```

Models, voices and the compile cache stay on disk.

## Don'ts

- Don't bind port 8002 to a public interface. The server has no
  authentication.
- Don't change the pinned versions in `requirements.txt` in passing. The
  server reaches into the engine's internals; a new engine version needs
  a test run with `scripts/smoke.py` and a listen to the audio.
- Don't enable the unit at boot, open a firewall or add voices unless
  the user asked for it.

## Report format

```
qwen3-tts-server bring-up: OK
- build: streaming server, profile <rtx5090 | dgx-spark>
- address: <host>:8002
- models: qwen3-tts, qwen3-tts-clone
- voices in the library: <n>
- smoke test: first audio <ms>, <x> realtime
```

On failure, include the `/health` output and the last 20 log lines.
