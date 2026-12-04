# Settings

Settings are environment variables in the file `TTS_ENV` points at
(`deploy/tts.env` by default; in the image, `/app/deploy/tts.env.rtx5090`).
Three profiles are in `deploy/`: two for NVIDIA machines and one for a Mac.
A variable passed in the environment (`-e NAME=value` in Docker) wins over
the file.

## Which profile

| The GPU | Profile | Why |
| --- | --- | --- |
| A desktop card that speech has mostly to itself | `tts.env.rtx5090` | A described voice and a library voice may generate at once; the first chunk is small, so audio starts sooner |
| Shared with a large LLM that generates while speech is made (DGX Spark) | `tts.env.dgx-spark` | One generation at a time, one compile thread, so speech does not fight the LLM |
| An Apple silicon Mac | `tts.env.mac` | A different engine (MLX) with its own, shorter list of settings: see "On a Mac" below |

## The values that differ

| Variable | `rtx5090` | `dgx-spark` | What it does |
| --- | --- | --- | --- |
| `QWEN_TTS_CHUNK_SCHEDULE` | `2,4,8` | `4,6,8` | Codec frames in the first, second and all later chunks. One frame is 80 ms of audio. A small first chunk gives earlier first audio |
| `QWEN_TTS_LOCK` | `per-model` | `global` | `per-model`: a described voice and a library voice generate side by side. `global`: one at a time, the second waits |
| `QWEN_TTS_EXIT_ON_CUDA_ERROR` | `1` | unset | Exit on a CUDA error so the service manager restarts the server. Needed under WSL2 |
| `TORCHINDUCTOR_COMPILE_THREADS` | unset | `1` | One compile thread, to keep memory low while the LLM is loaded |

Everything else is the same in both: `QWEN_TTS_COMPILE=max-autotune-no-cudagraphs`,
`QWEN_TTS_MAX_SEQ_LEN=2048`, `QWEN_TTS_CLONE_REF_CTX=25`,
`QWEN_TTS_DECODE_LOOP=synclight`, `QWEN_TTS_LIVE_MAX_CHARS=300`, clone sampling
`0.5` / `30` / `0.9`, the runaway cap `1.6` and `35`, trailing-silence stop off.

## On a Mac

`deploy/tts.env` (a copy of `deploy/tts.env.mac`) is read by
`deploy/run-tts-mac.sh`, which hands the values to `server_mlx.py`. Edit
`deploy/tts.env`, then stop the server and start the launcher again; it
is back within seconds.

| Variable | `mac` | What it does |
| --- | --- | --- |
| `TTS_MLX_QUANT` | `8bit` | The weights: `8bit`, `6bit`, `5bit`, `4bit` or `bf16`. Each size is its own download (`TTS_MLX_QUANT=4bit bash deploy/install-mac.sh`) |
| `QWEN_TTS_CHUNK_SIZE` | `4` | Codec frames per chunk, one size for the whole stream. There is no chunk schedule on a Mac |
| `QWEN_TTS_LOCK` | `per-model` | As above. On an M4 Pro both voices stay above 1.5 times realtime side by side |

The clone sampling values, `QWEN_TTS_LIVE_MAX_CHARS` and the runaway cap
are the same as in the other profiles. The variables for compiling, CUDA
graphs, model copies and the reference context do not exist on a Mac.

| The user wants | Change | Cost, as we measured it on an M4 Pro |
| --- | --- | --- |
| Less memory (a 16 GB Mac), or more speed | `TTS_MLX_QUANT=4bit` | 4.9 GB in place of 6.4 GB, 4.15 in place of 3.25 times realtime. In our check (48 takes per size, transcribed by Whisper, cloned takes compared with their reference clip) the 4-bit speech was as correct as the 8-bit speech. We ran no listening test, so let the user hear both |
| The earliest possible first audio | `QWEN_TTS_CHUNK_SIZE=2` | A described voice starts after about 0.09 s in place of 0.13 s, and speed drops from 3.26 to 2.92 times realtime |
| Speech beside a language model that generates on the same Mac | Measure first: `python3 scripts/bench.py` while the model generates. Keep `per-model` if the last block (two voices at once) stays above 1.0 times realtime, else `QWEN_TTS_LOCK=global` | Not measured by us. With `global` the second of two voices waits for the first |

Leave `QWEN_TTS_CHUNK_SIZE=8` and `TTS_MLX_QUANT=bf16` alone: 8 frames
gave later first audio (0.23 s) for under 3 percent more speed, and the
bf16 weights were slower than every quantized size.

## When to change a value

Change one thing, apply it, run `python3 scripts/bench.py`, compare.

How to apply a change:

- **Python environment:** edit `deploy/tts.env`, then
  `systemctl --user restart qwen3-tts`.
- **Docker:** a restart does not change a container's environment. Remove
  the container and run it again with the variable added. Models, voices
  and the compile cache stay where they are:

  ```bash
  docker rm -f qwen3-tts
  docker run -d --name qwen3-tts ... -e QWEN_TTS_LOCK=per-model ... "$IMAGE"   # the same command as before, plus the -e
  ```

With a library voice in place, `python3 scripts/bench.py --runs 4` ends
with a block that requests a described and a library voice at the same
moment: that is the test for two voices at once.

| The user wants | Change | Cost, as we measured it |
| --- | --- | --- |
| Two personas to speak at once on a DGX Spark, one described and one from the library | `QWEN_TTS_LOCK=per-model` | Each drops to about 1.2 times realtime (from 1.75), still ahead of playback. With `global` the second voice waited about 15 s. Measured with the LLM idle |
| Two library voices to speak at once | `QWEN_TTS_CLONE_REPLICAS=2` (needs `per-model`) | About 4.4 GB more GPU memory. On an RTX 5090: first audio 152 to 176 ms, 2.6 to 4.5 times realtime each |
| A language other than English by default | `QWEN_TTS_LANGUAGE=<full name>` | none. A request may also send `"language": "German"` |
| The server reachable from other machines | `TTS_HOST=0.0.0.0` for `deploy/run-tts.sh`, or `-p 8002:8002` in Docker, **and** a firewall rule that names the allowed hosts | There is no authentication: ask the user first |

## Leave these alone

What we tried and dropped.

| Setting | What happened |
| --- | --- |
| `QWEN_TTS_COMPILE=max-autotune` | On an RTX 5090: a start took 162 s instead of 30 to 70 s, and short library-voice lines got slower |
| `QWEN_TTS_CHUNK_SCHEDULE=1,4,8` | On an RTX 5090: no gain over `2,4,8`, and one cut-off take |
| `QWEN_TTS_GRAPH_DECODE_MAX=64` | On an RTX 5090: no gain |
| `QWEN_TTS_TRAILING_SILENCE_S` above `0` | In production it cut 2 of 57 library-voice requests short. The frame cap already bounds a runaway |

Also leave `QWEN_TTS_CLONE_REF_CTX` at `25`. `0` uses the whole reference
clip as context, which stalls playback with long clips.

## Settings on the request

For speech that is played as it arrives:

```json
{"input": "One sentence at a time.", "model": "qwen3-tts", "instructions": "<the voice>",
 "response_format": "pcm", "stream": true}
```

- Send **one sentence or clause per request**, as the language model writes
  it. The first words then start while the rest is still being written.
- `pcm` is raw 16-bit mono at the rate `/health` reports as `sample_rate`
  (24000). Read the rate; do not hard-code it.
- `stream: true` puts the request ahead of long non-streaming jobs in the
  queue. Text up to 300 characters counts as live even without it.
- Closing the connection stops generation at once, for `wav` and `pcm`. Use
  that when the listener interrupts.
- `temperature`, `top_k`, `top_p` apply to library voices only. Described
  voices use fixed sampling.
- `"xvec_only": true` on a library voice clones from the speaker embedding
  alone. On a Mac that starts sooner than with the transcript (0.2 s
  against 0.37 s in one test), though not as soon as a described voice
  (0.13 s); how close the voice stays was not measured.
- `speed` and `seed` are accepted and ignored.

## Settings on a voice agent

These are the values we run in
[matrix-voip-agent](https://github.com/AEON-7/matrix-voip-agent), which
answers calls with this server. The reasons are in that repository's
`docs/REALTIME-VOICE.md`.

```bash
VOICE_TTS_RESPONSE_MODE=stream     # speak sentence by sentence while the LLM still writes
VOXTRAL_STREAMING=true
VLLM_VOICE_THINKING_MODE=off       # one reasoning turn took 47 s to its first word on a live call
VLLM_VOICE_TOOLS_THINKING=off
VLLM_TEMPERATURE=0.6
VLLM_TOP_P=0.95
VLLM_PRESENCE_PENALTY=0.5
VOICE_HESITATION_MS=1800           # a short filler only when a turn is slow
VOICE_FIRST_CHUNK_MIN_CHARS=25     # first words may start at an early clause break
MAC_ASR_END_SILENCE_MS=750         # the caller has finished after this much silence
MAC_ASR_EARLY_FIRE_MS=150          # send the audio for recognition early; drop it if they go on
```

With these and the speech server on an RTX 5090, first words on real calls
came after 0.9 to 1.9 s. The language model is the
slowest part of a turn, not speech.

## Memory

| What | GPU memory |
| --- | --- |
| Both models, as shipped | 9.8 GB on an RTX 5090, about 9 GB on a DGX Spark |
| Each further copy of the clone model | about 4.4 GB |
| On a Mac, both models: 8-bit, 6-bit, 4-bit weights | 6.4 GB, 5.6 GB, 4.9 GB of unified memory (11, 10 and 9.9 GB at the peak during the start) |
