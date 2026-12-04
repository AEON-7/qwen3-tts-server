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
>
> **Mac server (`server_mlx.py`):** loads the MLX conversions of the same
> two variants, `mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-<size>`
> and `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-<size>`, on
> [mlx-audio](https://github.com/Blaizzy/mlx-audio). `<size>` is
> `8bit` (the default), `6bit`, `5bit`, `4bit` or `bf16`, set with
> `TTS_MLX_QUANT`. The launcher looks for these folder names.

The legacy deploy script (`legacy/deploy-tts.sh`) accepts any of the
variants below. Pick interactively or set the `QWEN_TTS_MODEL` env var
to skip the prompt.

The legacy v0.1 image is **officially validated** with:

- **`Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`** — the deploy-script default

Other variants are supported but unbenchmarked on this image — they should
"just work" because they share architecture with the validated one.

## Qwen-Audio-3.1 is not among them

The speech models of Qwen-Audio-3.1 (September 2026: synthesis,
recognition, live conversation, sound generation) are offered as a
hosted API on Alibaba Cloud Model Studio, under ids such as
`qwen-audio-3.1-tts-flash`. No weights for them are published on Hugging
Face or ModelScope, so they cannot be served locally. Qwen3-TTS, below,
is the newest Qwen text-to-speech model with downloadable weights.

One part of the 3.1 line is open. On 30 November 2026 the Qwen audio
team published
[Qwen-Audio-3.1-Jev and Qwen-Audio-3.1-Jev-Tiny](https://github.com/QwenAudio/Qwen-Audio-Jev)
(weights under `FunAudioLLM/` on Hugging Face and ModelScope, CC
BY-NC-SA 4.0). They are audio decision models: given audio and a
question they return a choice, a probability or a rating, and they do
not generate speech or text. The family lists speech activity and turn
completion among its tasks, and Jev-Tiny gives a streaming decision
every 160 ms, which makes it a candidate for the listening side of a
voice agent. We have not run it. Checked on 2 December 2026.

## Citation and license

Qwen3-TTS is the work of the Qwen team at Alibaba Cloud:
[code](https://github.com/QwenLM/Qwen3-TTS),
[paper](https://arxiv.org/abs/2601.15621),
[weights](https://huggingface.co/collections/Qwen/qwen3-tts). The
weights and the codec are published under Apache-2.0. The authors ask
for this citation:

```bibtex
@article{Qwen3-TTS,
  title={Qwen3-TTS Technical Report},
  author={Hangrui Hu and Xinfa Zhu and Ting He and Dake Guo and Bin Zhang and Xiong Wang and Zhifang Guo and Ziyue Jiang and Hongkun Hao and Zishan Guo and Xinyu Zhang and Pei Zhang and Baosong Yang and Jin Xu and Jingren Zhou and Junyang Lin},
  journal={arXiv preprint arXiv:2601.15621},
  year={2026}
}
```

The MLX conversions the Mac server loads are published by
[mlx-community](https://huggingface.co/mlx-community) and were made with
[mlx-audio](https://github.com/Blaizzy/mlx-audio). Every project this
repository builds on is listed in
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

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

The Mac server with both models held **6.4 GB** of unified memory with
the 8-bit weights, 5.6 GB with 6-bit and 4.9 GB with 4-bit (M4 Pro), and
4 to 5 GB more than that for a moment during the start.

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
- **Mac server:** full names as well. `auto` lets the model decide, and
  a name the model does not know is refused with `400`.
- **Legacy v0.1:** the field is short codes (`zh`, `en`, `ja`, ...)
  mapped via the qwen-tts SDK. Omit it to let the model detect the
  language from the text.
