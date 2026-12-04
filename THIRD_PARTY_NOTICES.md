# Third-party notices

qwen3-tts-server is published under Apache-2.0 (see the README). It
contains code adapted from one other project, runs on several more, and
serves model weights that belong to their authors. This file names them
with their licenses and copyright notices. The README has the short
version and the citations: [Credits and citations](README.md#credits-and-citations).

## 1. Code adapted into this repository

### faster-qwen3-tts

<https://github.com/andimarafioti/faster-qwen3-tts>, MIT License,
Copyright (c) 2026 Andres Marafioti.

Where its code and design are in this repository:

- **`server.py` descends from that project's example server**,
  `examples/openai_server.py`. The helpers `_to_pcm16` and `_wav_header`
  are its code. The request model, the speech endpoint and the streamed
  response follow its structure, and `_run_stream` relays chunks from a
  producer thread through a queue the way its `_stream_chunks` does.
- **`server.py`, `_sample_nosync`**: the sampling steps of
  `faster_qwen3_tts/sampling.py` (`sample_logits`), rewritten so that
  they do not wait for the GPU.
- **`server.py`, `_gen_frames_nosync`**: the frame loop of
  `faster_qwen3_tts/streaming.py` (`fast_generate_streaming`): the
  prefill, the embedding sum and the step logic are close to the
  original, rewritten to yield one frame at a time with about one host
  sync per frame.
- **`server.py`, `_stream_audio` and `_stream_audio_sl`**: the two-phase
  streaming decode of `faster_qwen3_tts/model.py` (an accumulated decode
  until the samples per frame are known, then a sliding window with 25
  frames of left context, and the cut that removes the reference clip
  from the first chunks). `_decode_eager` and `_decode_np` use that
  file's decode call.
- **`server_mlx.py`** carries the same `_to_pcm16` and `_wav_header`
  helpers, the same request model and the same chunk relay.

The MIT notice of faster-qwen3-tts is printed in full at the head of
`server.py` and `server_mlx.py`, so that it travels with either file,
and again at the end of this document.

## 2. Software this server runs on

None of this code is in the repository. The installers and the images
fetch it from its publishers.

| Project | Copyright or authors | License | Role here |
| --- | --- | --- | --- |
| [faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts) | Copyright (c) 2026 Andres Marafioti | MIT | the CUDA-graph engine under `server.py` |
| [qwen-tts](https://github.com/QwenLM/Qwen3-TTS) and [qwen-tts-hf](https://pypi.org/project/qwen-tts-hf/) | Alibaba Qwen team. `qwen-tts-hf` is an unofficial build of that package for Transformers 5; its source repository is [andimarafioti/Qwen3-TTS](https://github.com/andimarafioti/Qwen3-TTS/tree/distribution/qwen-tts-hf) | Apache-2.0 | the model code `server.py` (`qwen-tts-hf`) and the legacy build (`qwen-tts`) load |
| [mlx-audio](https://github.com/Blaizzy/mlx-audio) (the address now leads to Neywa-Labs/mlx-audio) | Copyright (c) 2024 Prince Canuma | MIT | the engine under `server_mlx.py` |
| [MLX](https://github.com/ml-explore/mlx) | Copyright © 2023 Apple Inc. | MIT | the array framework mlx-audio runs on |
| [Whisper](https://github.com/openai/whisper) | Copyright (c) 2022 OpenAI | MIT, code and model weights. The MLX conversion we ran, `mlx-community/whisper-large-v3-turbo`, states no license of its own | the recogniser in the quality check of the README; the server does not use it |
| [flash-attention](https://github.com/Dao-AILab/flash-attention) | Dao-AILab | BSD-3-Clause | the legacy v0.1 image tries to build it and runs without it when the build fails |

The servers also depend on PyTorch and torchaudio, Hugging Face
Transformers, Accelerate and Hub, ONNX Runtime, FastAPI, Starlette,
Uvicorn, Pydantic, NumPy and python-soundfile, each under its own
license. The versions are pinned in `requirements.txt` and
`requirements-mlx.txt`.

The PyTorch wheels bring NVIDIA's CUDA libraries, which keep NVIDIA's
own license terms. The streaming image is built on the Docker Official
Image for Python 3.12 on Debian trixie. The legacy v0.1 image is built
on our vLLM image ([vLLM](https://github.com/vllm-project/vllm),
Apache-2.0) and installs SoX and PyAV.

### Related work

[dgx-spark-faster-qwen3-tts](https://github.com/mARTin-B78/dgx-spark-faster-qwen3-tts)
by mARTin-B78 (MIT, Copyright (c) 2025 mARTin-B78) packages the same
engine for the DGX Spark (GB10, arm64, CUDA 13). This repository does
not contain or fetch it. It is named here as the earlier public work on
the machine this server was first built for.

## 3. Model weights

No weights are in this repository or in its image. The install scripts
download them from Hugging Face.

| Weights | Publisher | License |
| --- | --- | --- |
| [Qwen3-TTS-12Hz-1.7B-VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign), [Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) and the codec [Qwen3-TTS-Tokenizer-12Hz](https://huggingface.co/Qwen/Qwen3-TTS-Tokenizer-12Hz) | Qwen team, Alibaba Cloud | Apache-2.0 |
| The MLX conversions `mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-*` and `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-*`, made with mlx-audio | [mlx-community](https://huggingface.co/mlx-community) | Apache-2.0 on the model cards we read (the 8-bit pair, the 4-bit VoiceDesign and the 6-bit Base) |

## The MIT License

This notice applies to faster-qwen3-tts (Copyright (c) 2026 Andres
Marafioti), dgx-spark-faster-qwen3-tts (Copyright (c) 2025 mARTin-B78),
mlx-audio (Copyright (c) 2024 Prince Canuma), MLX (Copyright © 2023
Apple Inc.) and Whisper (Copyright (c) 2022 OpenAI).

```
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Trademarks

The API follows the shape of OpenAI's speech endpoint so that existing
clients work. This project is independent. It is not affiliated with or
endorsed by Alibaba, OpenAI, Apple or NVIDIA, whose names appear here
only to say what the software is and what it runs on.
