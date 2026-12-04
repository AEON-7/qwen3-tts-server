# Platforms

One server, four kinds of machine. Each section says what we ran ourselves
and what we did not.

Sections A to C need: an NVIDIA GPU with about 10 GB of memory free, 8.5 GB
of disk for the two models, and 7 GB for the Python environment or about
13 GB for the image. Section D needs an Apple silicon Mac and about 6.3 GB of
disk.

| Section | Machine | Runs the server | We ran it |
| --- | --- | --- | --- |
| A | Linux, x86_64, NVIDIA GPU | yes | yes, but only as Ubuntu 24.04 inside WSL2 (RTX 5090); not on a bare-metal Linux host |
| B | NVIDIA DGX Spark (arm64) | yes | yes |
| C | Windows 11 | yes, inside WSL2 | yes: this is our daily setup |
| D | Mac, Apple silicon | yes, natively on MLX (`server_mlx.py`) | yes: a MacBook Pro with an M4 Pro and 48 GB, macOS 26.5. No other Mac |
| D | Mac, Intel | no: it is a client only | no |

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

Check first:

```bash
uname -sm                                # Darwin arm64 = Apple silicon; Darwin x86_64 = Intel
sysctl -n hw.memsize | awk '{print $1/1073741824 " GB of memory"}'
python3.12 --version || uv --version     # one of the two is needed
df -h . | tail -1                        # about 6.3 GB are needed
```

An Intel Mac cannot run the server: go to "The Mac as a client" below.

### The server on the Mac (Apple silicon)

`server_mlx.py` is the same server on MLX, Apple's array library. It
answers the same API, so everything in `connect.md` and `personas.md`
applies unchanged, and so do `scripts/smoke.py`, `scripts/bench.py` and
`scripts/voice.py`.

```bash
git clone https://github.com/AEON-7/qwen3-tts-server
cd qwen3-tts-server
bash deploy/install-mac.sh                  # ./venv and both models, about 6 GB: ask the user first
cp deploy/tts.env.mac deploy/tts.env
caffeinate -i bash deploy/run-tts-mac.sh    # 127.0.0.1:8002; leave this terminal open
```

In a second terminal:

```bash
for i in $(seq 1 60); do
  curl -sf -m 2 http://127.0.0.1:8002/health | grep -q '"ready":true' && break; sleep 1
done
python3 scripts/smoke.py
```

To run it in the background instead:
`nohup caffeinate -i bash deploy/run-tts-mac.sh > tts.log 2>&1 &`. The log
is then `tts.log`.

To stop it, and to see that it has stopped:

```bash
kill "$(lsof -nP -tiTCP:8002 -sTCP:LISTEN)"      # the server; caffeinate ends with it
sleep 2; curl -s -m 2 http://127.0.0.1:8002/health || echo stopped
```

`smoke.py` prints one line per check and ends with `all checks passed`.
`bench.py` prints a `speed x realtime` column: seconds of speech made per
second. Above 1.0 the voice stays ahead of its own playback.

What we measured on the M4 Pro with this profile: a described voice
starts after 0.12 to 0.15 s and runs at about 3.0 to 3.25 times realtime;
a library voice starts after 0.36 to 0.40 s and runs at 2.2 to 3.0 times
realtime; one of each at the same moment run at 1.7 and 1.5 times
realtime. The install took one minute on a fast connection. The server
was ready 5 to 6 s after the launch command, 21 s on its first start in
a new folder.

Things that are particular to a Mac:

- **No Docker.** A container on a Mac cannot reach the GPU. Use the
  Python environment.
- **Python 3.12** is required by the installer. With `uv` on the PATH
  the installer lets it fetch Python; otherwise `python3.12` must
  exist. Either comes from Homebrew (`brew install python@3.12` or
  `brew install uv`): ask the user first. The scripts in `scripts/` need
  no environment and ran with the Mac's own `/usr/bin/python3` (3.9).
- **Weights, disk and memory.** `TTS_MLX_QUANT` names the weights. The
  Python environment adds 0.5 GB of disk to each row.

  | `TTS_MLX_QUANT` | Download, both models | Memory in use | Memory at the peak during the start |
  | --- | --- | --- | --- |
  | `8bit` (default) | 5.8 GB | 6.4 GB | 11 GB |
  | `6bit` | 5.0 GB | 5.6 GB | 10 GB |
  | `4bit` | 4.4 GB | 4.9 GB | 9.9 GB |

  On a Mac with 16 GB use `4bit` from the start. We ran a 48 GB Mac
  only, so tell the user the 16 GB case is untested.
- **Choosing or changing the weights.** Two places must name the same
  size: the installer downloads it and `deploy/tts.env` loads it. If
  they disagree the launcher stops with `model folder not found` and
  prints the command that fetches the missing size.

  ```bash
  kill "$(lsof -nP -tiTCP:8002 -sTCP:LISTEN)"      # only if the server runs
  TTS_MLX_QUANT=4bit bash deploy/install-mac.sh    # 4.4 GB: ask the user first
  sed -i '' 's/^TTS_MLX_QUANT=.*/TTS_MLX_QUANT=4bit/' deploy/tts.env
  nohup caffeinate -i bash deploy/run-tts-mac.sh > tts.log 2>&1 &
  sleep 8; curl -s http://127.0.0.1:8002/health    # "models" names the two folders that are loaded
  ```

  On a fresh install `deploy/tts.env` does not exist yet: copy
  `deploy/tts.env.mac` to it first, then run the `sed` line. The folders
  of the other size stay in `models/`; delete them only if the user
  asks.
- **Sleep.** A sleeping Mac serves nothing. `caffeinate -i` prevents
  idle sleep while the server runs. A MacBook with the lid closed and
  no external display sleeps anyway.
- **A language model on the same Mac.** We did not measure speech while
  a model generates on the same GPU, so measure it there: lock a voice
  (`personas.md`), then run `python3 scripts/bench.py` while the model
  generates. Every figure in the `speed x realtime` column must stay
  above 1.0, or speech will stutter. The last block of the output is a
  described and a library voice at the same moment. If those two speeds
  stay above 1.0, keep `QWEN_TTS_LOCK=per-model`. If they do not, set
  `QWEN_TTS_LOCK=global`: one voice then speaks at full speed and the
  other waits for it. With one voice at a time the two settings behave
  alike. The speech server also needs its memory beside the language
  model: start it when the peak figure of the table above is free.
- **A library voice starts later than a described one** (0.37 s against
  0.13 s), because this engine reads the whole reference clip before the
  first frame. That is normal here and not a fault.
- **No service unit.** There is no launchd job in the repository. Do not
  write one unless the user asks for the server to start at login.
- **Other machines.** The launcher binds to `127.0.0.1`. To serve other
  machines, `TTS_HOST=0.0.0.0` and the macOS firewall are both the
  user's decision: ask first. An SSH tunnel from the other machine needs
  neither.

Play a file with `afplay FILE`.

### The Mac as a client

For an Intel Mac, or when a faster NVIDIA machine already runs the
server. An SSH tunnel brings the port to the Mac without opening
anything on the network:

```bash
ssh -N -L 8002:127.0.0.1:8002 USER@GPU_HOST      # leave it running
curl -s http://127.0.0.1:8002/health             # in a second terminal
```

From then on everything in `connect.md` works on the Mac with the base URL
`http://127.0.0.1:8002/v1`. The tunnel adds a little delay to each new
connection (about 50 ms in our network), and it ends when the terminal
closes or the connection drops: start it again. The client scripts run on
the Mac with its own `python3`: `python3 scripts/smoke.py http://127.0.0.1:8002`
and `scripts/bench.py` take the address as their first argument,
`scripts/voice.py` takes `--base`. Auditions work from the Mac.
`voice.py lock` writes into the server's voices folder, so run it on the
server's host over SSH, from the repository folder there.

### A hosted service

The speech models of Qwen-Audio-3.1 are offered by Alibaba Cloud as an API.
They have no downloadable weights, the text leaves the machine, and they are
billed by use. Only on the user's explicit choice.
