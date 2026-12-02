# Platforms

One server, four kinds of machine. Each section says what we ran ourselves
and what we did not.

Every path needs: an NVIDIA GPU with about 10 GB of memory free, 8.5 GB of
disk for the two models, and 7 GB for the Python environment or about 13 GB
for the image.

| Section | Machine | Runs the server | We ran it |
| --- | --- | --- | --- |
| A | Linux, x86_64, NVIDIA GPU | yes | yes, but only as Ubuntu 24.04 inside WSL2 (RTX 5090); not on a bare-metal Linux host |
| B | NVIDIA DGX Spark (arm64) | yes | yes |
| C | Windows 11 | yes, inside WSL2 | yes: this is our daily setup |
| D | Mac | no | no |

## A. Linux, x86_64, NVIDIA GPU

Check first:

```bash
nvidia-smi                                   # the GPU and its free memory
docker info 2>/dev/null | grep -i runtimes   # must list "nvidia" for the Docker path
python3.12 --version; gcc --version | head -1  # for the Python path
```

**With Docker** (needs the NVIDIA container runtime): the commands in
`SKILL.md`, section 2.

**In a Python environment** (how we run it). Needs Python 3.12, `gcc` and the
Python headers; on Debian and Ubuntu the packages are `gcc` and
`python3.12-dev`. Installing them needs `sudo`: ask the user.

```bash
git clone https://github.com/AEON-7/qwen3-tts-server
cd qwen3-tts-server
bash deploy/install.sh                      # ./venv and both models into ./models
cp deploy/tts.env.rtx5090 deploy/tts.env
bash deploy/run-tts.sh                      # foreground, 127.0.0.1:8002
```

As a service, once the foreground run has reached `Ready` and been stopped
(the unit file assumes the repo is at `~/qwen3-tts-server`; edit its two
paths otherwise):

```bash
mkdir -p ~/.config/systemd/user
cp deploy/qwen3-tts.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user start qwen3-tts
journalctl --user -u qwen3-tts -f           # wait for "Ready"
```

Start at boot only if the user asked:
`systemctl --user enable qwen3-tts` and `loginctl enable-linger "$USER"`.

Measured on an RTX 5090 (32 GB): first start about 4 minutes, later starts
30 to 70 s, 9.8 GB of GPU memory, first audio 76 to 109 ms, 3.5 to 5.6 times
realtime. We have not run it on any other desktop card. A card with 10 GB
free should load both models with the same `rtx5090` settings; tell the user
that this is untested.

## B. NVIDIA DGX Spark

The image is published for arm64. Use the Docker path with the Spark profile:

```bash
IMAGE=ghcr.io/aeon-7/qwen3-tts-server:streaming
docker pull "$IMAGE"
mkdir -p models voices
for m in Qwen3-TTS-12Hz-1.7B-VoiceDesign Qwen3-TTS-12Hz-1.7B-Base; do
  docker run --rm -v "$PWD/models:/app/models" "$IMAGE" \
    hf download "Qwen/$m" --local-dir "/app/models/$m"
done
docker run -d --name qwen3-tts --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=all \
  -e TTS_ENV=/app/deploy/tts.env.dgx-spark \
  -p 127.0.0.1:8002:8002 \
  -v "$PWD/models:/app/models:ro" -v "$PWD/voices:/app/voices" -v qwen3-tts-cache:/app/cache \
  --restart unless-stopped "$IMAGE"
```

Rules for a Spark that also runs a large language model:

1. **Start the LLM first**, then check what is left before `docker run -d`:

   ```bash
   awk '/^MemAvailable:/{printf "%d GiB available\n", $2/1048576}' /proc/meminfo
   ```

   The speech server takes about 11 GiB. With less than that available,
   stop and tell the user. We started ours only with 25 GiB available.
2. Keep the profile's `QWEN_TTS_LOCK=global` while the LLM generates during
   speech. See `settings.md` for the one case where `per-model` is better.
3. Do not raise the LLM's memory share to the point where the speech server
   cannot load: it needs about 9 GB of GPU memory and about 11 GB of system
   memory.

Measured on a DGX Spark, beside a loaded but idle 55 GB LLM: first start
about 180 s, later starts 70 to 80 s, first audio 0.33 to 0.34 s, 1.4 to
1.75 times realtime. With the LLM generating at the same time the figures
will be lower; we did not measure that.

## C. Windows 11

The server runs inside **WSL2**, the Linux layer of Windows. Inside WSL the
steps are section A. Around it:

1. **Windows side** (the user does this; it needs administrator rights): a
   current NVIDIA driver, then in PowerShell `wsl --install -d Ubuntu-24.04`.
   Windows may ask for a restart.
2. **Inside WSL**, check the GPU is visible: `nvidia-smi` must list it. No
   driver is installed inside WSL. From PowerShell, a command runs inside
   WSL as `wsl -d Ubuntu-24.04 -- nvidia-smi`.
3. **systemd**, for the service unit: `/etc/wsl.conf` must contain

   ```
   [boot]
   systemd=true
   ```

   Changing that file needs `sudo`: ask the user. If it was added, the user
   runs `wsl --shutdown` in PowerShell once and opens WSL again.
4. Clone the repo into the Linux home folder (`~/qwen3-tts-server`) and
   follow section A, "In a Python environment". Ubuntu 24.04 has Python 3.12;
   `gcc` and `python3.12-dev` need `sudo apt install`: ask the user.
5. **From Windows itself** the server is at `http://localhost:8002`. WSL2
   passes `127.0.0.1` ports through to Windows' own loopback. Check from
   PowerShell with `curl.exe -s http://localhost:8002/health`.
6. **From another machine on the network** it is not reachable yet, because
   WSL2 does not pass those ports to the LAN. The two pieces that close the
   gap are in the matrix-voip-agent repository, folder
   `deploy/audio-gpu-host/windows/`: `lan_fwd.py`, a forwarder that needs no
   administrator rights, and `expose-firewall.ps1`, a firewall rule that
   admits only the hosts you name, run once as Administrator by the user.
   Never open the port to every address.

What to tell the user about WSL2:

- **WSL closes when its last session closes.** Windows stops a WSL
  distribution soon after the last `wsl.exe` session ends, and a systemd
  service does not count as a session: the server stops with it and does
  not come back by itself. We lost a running server this way. Keep one
  session open. From PowerShell, a hidden one (ask the user first; it ends
  at logoff):

  ```powershell
  Start-Process -WindowStyle Hidden wsl.exe -ArgumentList '-d','Ubuntu-24.04','--','sleep','infinity'
  ```

  A `wsl --shutdown` or a Windows restart stops the server as well. If the
  port stops answering, check that WSL is running before anything else.
- A CUDA error under WSL2 is sticky: every later request fails while
  `/health` still answers. The `rtx5090` profile sets
  `QWEN_TTS_EXIT_ON_CUDA_ERROR=1`, so the server exits and the service
  manager starts it again.
- `nvidia-smi` inside WSL shows the card's total use, not a figure per
  process.

Use the Python environment on Windows: it is what we run. The image was
tested there too, with Docker Engine and the NVIDIA runtime installed inside
the Ubuntu distribution, but installing those is outside this skill. Docker
Desktop was not tested.

## D. Mac

The server needs CUDA, which a Mac does not have. Do not try to install it
there. Offer the user these, in this order:

**1. The Mac is the client; the server runs on an NVIDIA machine.** This is
the path we stand behind. An SSH tunnel brings the port to the Mac without
opening anything on the network:

```bash
ssh -N -L 8002:127.0.0.1:8002 USER@GPU_HOST      # leave it running
curl -s http://127.0.0.1:8002/health             # in a second terminal
```

From then on everything in `connect.md` works on the Mac with the base URL
`http://127.0.0.1:8002/v1`. The tunnel adds a little delay to each new
connection (about 50 ms in our network), and it ends when the terminal
closes or the connection drops: start it again. Play a file with
`afplay FILE`. Auditions work from the Mac. `voice.py lock` writes into the
server's voices folder, so run it on the server's host over SSH.

**2. The same model, natively, with MLX.** The Qwen3-TTS weights are
converted for Apple silicon as `mlx-community/Qwen3-TTS-12Hz-...` and run
with the `mlx-audio` package. It is a different program with a different
interface, none of the settings or figures in this repository apply to it,
and **we have not run it**. Its own documentation gives:

```bash
pip install -U mlx-audio
python -m mlx_audio.tts.generate --model mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16 --text "Hello, this is a test."
```

Read https://github.com/Blaizzy/mlx-audio before you rely on it, and tell
the user it is untested here.

**3. A hosted service.** The speech models of Qwen-Audio-3.1 are offered by
Alibaba Cloud as an API. They have no downloadable weights, the text leaves
the machine, and they are billed by use. Only on the user's explicit choice.
