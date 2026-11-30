# Supported TTS Models

> **Streaming server (`server.py`):** loads **two** variants at once on
> the
> [faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts)
> engine: `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` (served as
> `qwen3-tts`) and `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (served as
> `qwen3-tts-clone`). No redeploy is needed to switch between voice
> design and voice cloning; pick per request with `model` or `mode`.
> `--load-custom` also loads a CustomVoice model as `qwen3-tts-custom`;
> we do not run that one. The variant-switching workflow below
> (`QWEN_TTS_MODEL` + `legacy/deploy-tts.sh`) applies to the **legacy
> v0.1 build** only.

The legacy deploy script (`legacy/deploy-tts.sh`) accepts any of the
variants below. Pick interactively or set the `QWEN_TTS_MODEL` env var
to skip the prompt.

The legacy v0.1 image is **officially validated** with:

- **`Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`** — the deploy-script default

Other variants are supported but unbenchmarked on this image — they should
"just work" because they share architecture with the validated one.

## Qwen-Audio-3.1 is not among them

Qwen-Audio-3.1 (September 2026: TTS, TTS-Next, ASR, ASR-Next, Realtime)
is offered as a hosted API on Alibaba Cloud Model Studio. No weights
are published on Hugging Face or ModelScope, and the QwenLM GitHub
organisation has no repository for it (checked 30 November 2026), so it
cannot be served locally. Qwen3-TTS, below, is the newest Qwen speech
model with downloadable weights.

## Qwen3-TTS family

All variants share the codec tokenizer **`Qwen/Qwen3-TTS-Tokenizer-12Hz`**
(12.5 Hz, 16-codebook audio codec). Auto-pulled — you don't need to set
it unless using a custom fork.

| Repo ID                                        | Params | Variant       | When to pick                                                                                            | Status              |
| ---------------------------------------------- | -----: | ------------- | ------------------------------------------------------------------------------------------------------- | ------------------- |
| `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`         |  1.7B  | VoiceDesign   | Generate brand-new voices from a natural-language description (timbre / age / accent / emotion). Streaming + instruction control. | ✅ validated default |
| `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`         |  1.7B  | CustomVoice   | 9 fixed premium speakers + instruction-driven style control (zh dialects, en, ja, ko). Streaming + instruct. | user-selectable     |
| `Qwen/Qwen3-TTS-12Hz-1.7B-Base`                |  1.7B  | Base          | 3-second zero-shot voice cloning from a reference audio; intended fine-tuning base.                     | user-selectable     |
| `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`         |  0.6B  | CustomVoice   | Same 9 speakers as 1.7B, smaller / faster, **no** instruction control.                                  | user-selectable     |
| `Qwen/Qwen3-TTS-12Hz-0.6B-Base`                |  0.6B  | Base          | Smallest variant, 3-second zero-shot voice clone / fine-tuning base, no instruct.                       | user-selectable     |

## Picking the right variant

- **Want to *describe* a voice in words?** → **VoiceDesign 1.7B** (default).
  Best for "an elderly French man with a smoker's voice" / character-driven apps.
- **Want to *clone* an existing voice from a 3-sec sample?** → **Base** (1.7B
  for quality, 0.6B for speed). Best for personalization / branded voice.
  On the streaming server this is already loaded: use `model: qwen3-tts-clone`.
- **Want a fixed catalog of speakers + style instructions?** → **CustomVoice 1.7B**.
  Best when you need consistent voices across sessions.
- **Want the cheapest fixed-speaker option?** → **CustomVoice 0.6B**.
  Best for high-throughput batch synthesis.

## Memory tuning

Numbers are for **DGX Spark** (128 GB unified). Adjust proportionally on
other GPUs.

| variant      | resident      | notes                                                |
| ------------ | ------------- | ---------------------------------------------------- |
| 0.6B         | ~2 GB CUDA    | Tiny footprint; multi-instance friendly.             |
| 1.7B         | ~4 GB CUDA    | Comfortable next to a 27B LLM main on a single Spark.|

(TTS uses `transformers` directly, not vLLM — so there's no
`--gpu-memory-utilization` knob. The model just allocates what it needs.)

The streaming server loads two 1.7B models and keeps CUDA graphs and a
static KV cache for each: **9.8 GB** in total on an RTX 5090, and about
4.4 GB for each further copy of the clone model.

## Audio output format

Default WAV output: **24 kHz mono 16-bit PCM**. The exact sample rate
comes from the model — don't hardcode 24 kHz on the client side; read
`sample_rate` from `/health` (streaming server) or the RIFF header and
respect what arrives.

- **Streaming server:** `wav`, `pcm` (raw s16le, the format for live
  playback) and `flac`. No `mp3`.
- **Legacy v0.1:** `wav`, `flac` and `mp3`.

## Languages supported

All variants support: `auto`, `chinese`, `english`, `french`, `german`,
`italian`, `japanese`, `korean`, `portuguese`, `russian`, `spanish`.

- **Streaming server:** the `language` field takes **full names**:
  `English`, `Chinese`, ... When the field is omitted the server uses
  its default, `English` (`QWEN_TTS_LANGUAGE`).
- **Legacy v0.1:** the field is short codes (`zh`, `en`, `ja`, ...)
  mapped via the qwen-tts SDK. Omit it to let the model detect the
  language from the text.
