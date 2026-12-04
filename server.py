#!/usr/bin/env python3
"""
AEON multi-mode OpenAI-compatible TTS server on faster-qwen3-tts
(https://github.com/andimarafioti/faster-qwen3-tts).  v2 (2026-09-28)

Origins. The model is Qwen3-TTS by the Qwen team at Alibaba Cloud (Apache-2.0,
https://github.com/QwenLM/Qwen3-TTS). The engine is faster-qwen3-tts by Andres Marafioti, and this
file descends from that project's example server:
  * _to_pcm16 and _wav_header are from its examples/openai_server.py; the request model, the speech
    endpoint and the streamed response follow that file's structure, and _run_stream relays chunks from
    a producer thread the way its _stream_chunks does;
  * _sample_nosync follows faster_qwen3_tts/sampling.py (sample_logits);
  * _gen_frames_nosync follows faster_qwen3_tts/streaming.py (fast_generate_streaming);
  * _stream_audio and _stream_audio_sl follow the two-phase streaming decode of faster_qwen3_tts/model.py,
    and _decode_eager and _decode_np use its decode call.
Portions Copyright (c) 2026 Andres Marafioti, MIT License: the notice follows this docstring. Every
project this file builds on is listed in THIRD_PARTY_NOTICES.md.

Supports Matrix voip / Hermes contracts:
  - voice_design  (model qwen3-tts)      -> live-streamed VoiceDesign
  - voice_clone   (model qwen3-tts-clone)-> live-streamed Base ICL clone
  - custom_voice  (fallback speakers)    -> upstream generate_custom_voice_streaming

Audio streams chunk-by-chunk while the text is still being synthesized
(PCM s16le 24 kHz mono, or WAV with a streaming header).

v2 changes vs v1 (all behind flags; request contract unchanged):
  * --compile: torch.compile (inductor) of the CUDA-graphed talker decode step and
    the 15-codebook predictor loop before graph capture (GB10: 60 -> ~43 ms/step).
  * startup warmup (graph capture + compile) and pre-encoding of every library voice,
    so the first real call is as fast as any other; /health reports ready only after.
  * --chunk-schedule: frames per streamed chunk, e.g. "4,6,8" = small first chunk for
    low time-to-first-audio, then the steady chunk size (last value repeats).
  * clone streaming: phase-1 codec decode uses only the last --clone-ref-ctx reference
    frames as acoustic context instead of the full 28-42 s reference (was re-decoding
    300-500 ref frames per early chunk -> playback stalls).
  * FIFO scheduling lock (live/short requests ahead of long non-streaming jobs),
    cancellation when the client disconnects (barge-in frees the GPU immediately).
  * missing voice / model errors return 4xx before the stream starts.
  * --max-seq-len exposed (static KV cache length).
  * flac response_format (buffered) for Hermes.
  * /health: ready, busy, queue, wedged (no progress for 45 s while generating).

v2.1 (2026-09-28): runaway guard.
  * per-request codec-frame cap = min(client max_new_tokens, ceil(QWEN_TTS_MAX_FRAMES_PER_CHAR *
    chars + QWEN_TTS_MAX_FRAMES_BASE)); normal speech is 0.75-0.95 frames/char, a runaway ran to
    the client cap (113 chars -> 342 frames = 27 s). A warning is logged when the server cap fires.
  * trailing-silence stop: once frames >= QWEN_TTS_SILENCE_ARM_FRAMES_PER_CHAR * chars, stop after
    QWEN_TTS_TRAILING_SILENCE_S of consecutive near-silent audio (80 ms windows, RMS <
    QWEN_TTS_SILENCE_RMS). 0 disables either guard.

v2.2 (2026-09-28): guard review fixes.
  * the cap and the silence arming point use an ESTIMATED SPOKEN LENGTH instead of raw characters
    (_spoken_len): est = chars + 3*digits + 5*symbols [$%°&@#+=/€£¥] + 2*letters of all-caps acronyms
    + 2*chars of 0x-hex + 3*emoji + 2*chars of laughter (haha/hehe...); cap = ceil(1.6*est + 25).
    "$2,431.17" or "192.168.0.10" are spoken as 4-6x their characters, so a raw-char cap cut them off.
  * trailing-silence stop arms only after >= 1.1 frames per estimated spoken char (above the 0.95 90th
    percentile of normal speech) and needs >= 2.0 s of trailing near-silence (natural pauses <= 0.9 s).

v2.3 (2026-09-28, s10): cap headroom for short lines with many pauses.
  * est += 3 per sentence/pause break: [.?!\u2026;:] (plus closing quotes/brackets) followed by whitespace or the
    end of the text, and a run of emoji followed by whitespace or the end ("Hmm. Right. Okay." = 3 breaks;
    "Well..." = 1 break; "192.168.0.10" = 0). Base 25 -> 35 frames. Both only RAISE the cap:
    cap = ceil(1.6*est + 35). Pause-heavy lines ran at up to 0.82 of the v2.2 cap.
"""
# ---------------------------------------------------------------------------
# Portions of this file are adapted from faster-qwen3-tts
# (https://github.com/andimarafioti/faster-qwen3-tts), distributed under this license:
#
# MIT License
#
# Copyright (c) 2026 Andres Marafioti
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# ---------------------------------------------------------------------------
from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import heapq
import io
import itertools
import logging
import math
import os
import queue
import re
import struct
import tempfile
import threading
import time
from pathlib import Path
from typing import AsyncGenerator, Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("aeon-faster-tts")

app = FastAPI(title="AEON faster-qwen3-tts (design+clone) v2")
CHUNK_SIZE = 8
CHUNK_SCHEDULE: list[int] = [8]
SAMPLE_RATE = 24000
VOICES_DIR = Path(os.environ.get("QWEN_TTS_VOICES_DIR", "voices"))
LANGUAGE_DEFAULT = "English"
CLONE_REF_CTX = 25          # reference frames used as codec context in phase 1 (0 = full ref)
CONTEXT_FRAMES = 25         # sliding-window left context (upstream value)
LIVE_MAX_CHARS = 300        # non-streaming requests up to this length count as "live"
READY = False
LOCK_MODE = "global"
SYNC_LIGHT = True

# runaway guard (v2.1) - overridden from env in main()
MAX_FRAMES_PER_CHAR = 1.6    # 0 = no server cap (client max_new_tokens only)
MAX_FRAMES_BASE = 35         # v2.3: 25 -> 35
TRAILING_SILENCE_S = 2.0     # 0 = off
SILENCE_RMS = 0.005          # 80 ms window RMS (float audio) counted as near-silent
SILENCE_ARM_FPC = 1.1        # silence stop only after this many frames per ESTIMATED SPOKEN char
_guard_counts = {"cap": 0, "silence": 0}

# spoken-length estimate (v2.2): characters that are read out as several words weigh more
_RE_DIGIT = re.compile(r"[0-9]")
_RE_SYM = re.compile(r"[$%\u00b0&@#+=/\u20ac\u00a3\u00a5]")
_RE_ACRO = re.compile(r"\b[A-Z]{2,}\b")
_RE_HEX = re.compile(r"\b0[xX][0-9a-fA-F]+")
_RE_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2300-\u23FF\u2600-\u27BF\u2B00-\u2BFF]")
_RE_LAUGH = re.compile(r"(?i)\b(?:h[aeiou]){2,}h?\b")
# v2.3: sentence/pause breaks (+3 each): punctuation or an emoji run that ends a clause
_RE_BREAK = re.compile("[.?!\u2026;:][\"'\u201d\u2019)\\]]*(?=\\s|$)"
                       "|(?:[\U0001F000-\U0001FAFF\u2300-\u23FF\u2600-\u27BF\u2B00-\u2BFF][\uFE0F\u200D]*)+(?=\\s|$)")


def _spoken_len(text: Optional[str]) -> int:
    """Estimated spoken length in characters: len + 3*digits + 5*symbols + 2*acronym letters
    + 2*hex chars + 3*emoji + 2*laughter chars + 3*sentence/pause breaks (v2.3).
    Prose without any of these -> len(text) + 3*breaks."""
    t = text or ""
    return (len(t) + 3 * len(_RE_DIGIT.findall(t)) + 5 * len(_RE_SYM.findall(t))
            + 2 * sum(len(m) for m in _RE_ACRO.findall(t)) + 2 * sum(len(m) for m in _RE_HEX.findall(t))
            + 3 * len(_RE_EMOJI.findall(t)) + 2 * sum(len(m) for m in _RE_LAUGH.findall(t))
            + 3 * len(_RE_BREAK.findall(t)))

design_model = None  # FasterQwen3TTS VoiceDesign
clone_model = None   # FasterQwen3TTS Base
custom_model = None  # FasterQwen3TTS CustomVoice (optional fallback)

_state_lock = threading.Lock()
_active: dict[int, dict] = {}
_req_ids = itertools.count(1)


# --------------------------------------------------------------------------- scheduling
class FairLock:
    """FIFO lock with two priority classes (0 = live, 1 = batch) and cancellable waits.
    5090 port: optional N slots (one per model replica); acquire returns the slot index or None.
    With 1 slot it behaves exactly like the v2.3 lock."""

    def __init__(self, name: str, n_slots: int = 1):
        self.name = name
        self._cv = threading.Condition()
        self._heap: list[tuple[int, int]] = []
        self._seq = itertools.count()
        self._free: list[int] = list(range(max(1, n_slots)))
        self.n_slots = max(1, n_slots)

    def acquire(self, prio: int, cancel: threading.Event) -> Optional[int]:
        with self._cv:
            ticket = (prio, next(self._seq))
            heapq.heappush(self._heap, ticket)
            try:
                while not self._free or self._heap[0] != ticket:
                    if cancel.is_set():
                        return None
                    self._cv.wait(0.1)
                if cancel.is_set():
                    return None
                return self._free.pop(0)
            finally:
                self._heap.remove(ticket)
                heapq.heapify(self._heap)
                self._cv.notify_all()

    def release(self, slot: int = 0):
        with self._cv:
            if slot not in self._free:
                self._free.append(slot)
                self._free.sort()
            self._cv.notify_all()

    def queued(self) -> int:
        with self._cv:
            return len(self._heap)

    def held(self) -> bool:
        return len(self._free) < self.n_slots


_global_lock = FairLock("gpu")
_model_locks: dict[str, FairLock] = {}
# 5090 port: model replicas per mode (slot index -> model) and an optional CUDA stream per replica
MODELS: dict[str, list] = {}
STREAMS: dict[str, list] = {}


def _lock_for(mode: str) -> FairLock:
    if LOCK_MODE == "per-model":
        return _model_locks.setdefault(mode, FairLock(mode, len(MODELS.get(mode) or [None])))
    return _global_lock


# --------------------------------------------------------------------------- request model
class SpeechRequest(BaseModel):
    model: str = "qwen3-tts"
    input: str
    voice: str = "alloy"
    response_format: str = "wav"
    speed: float = 1.0
    stream: bool = False
    mode: Optional[str] = None
    language: Optional[str] = None
    instructions: Optional[str] = None
    instruct: Optional[str] = None
    prompt: Optional[str] = None
    ref_audio: Optional[str] = None
    ref_text: Optional[str] = None
    max_new_tokens: Optional[int] = None
    xvec_only: Optional[bool] = None
    append_silence: Optional[bool] = None
    seed: Optional[int] = None
    temperature: Optional[float] = None
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    do_sample: Optional[bool] = None
    non_streaming_mode: Optional[bool] = None


def _to_pcm16(pcm: np.ndarray) -> bytes:
    return np.clip(pcm * 32768, -32768, 32767).astype(np.int16).tobytes()


def _wav_header(sample_rate: int, data_len: int = 0xFFFFFFFF) -> bytes:
    n_channels, bits = 1, 16
    byte_rate = sample_rate * n_channels * bits // 8
    block_align = n_channels * bits // 8
    riff_size = 0xFFFFFFFF if data_len == 0xFFFFFFFF else 36 + data_len
    buf = io.BytesIO()
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", riff_size))
    buf.write(b"WAVE")
    buf.write(b"fmt ")
    buf.write(struct.pack("<IHHIIHH", 16, 1, n_channels, sample_rate, byte_rate, block_align, bits))
    buf.write(b"data")
    buf.write(struct.pack("<I", data_len))
    return buf.getvalue()


def _list_voice_library() -> list[dict]:
    voices = []
    if not VOICES_DIR.is_dir():
        return voices
    for wav in sorted(VOICES_DIR.glob("*.wav")):
        txt = wav.with_suffix(".txt")
        voices.append({
            "id": wav.stem,
            "path": f"/voices/{wav.name}",
            "has_transcript": txt.is_file(),
        })
    return voices


def _resolve_ref_audio(ref: str) -> tuple[str, Optional[str]]:
    """Return (local_path, cleanup_temp_path_or_None). Accepts /voices/*, abs path, data URL."""
    ref = (ref or "").strip()
    if not ref:
        raise HTTPException(400, "ref_audio is required for voice_clone")

    if ref.startswith("data:"):
        m = re.match(r"^data:([^;,]+)?(;base64)?,(.+)$", ref, re.DOTALL)
        if not m:
            raise HTTPException(400, "invalid data URL for ref_audio")
        raw = base64.b64decode(m.group(3))
        fd, tmp = tempfile.mkstemp(suffix=".wav", prefix="ref_")
        os.write(fd, raw)
        os.close(fd)
        return tmp, tmp

    if ref.startswith("/voices/"):
        name = Path(ref).name
        path = VOICES_DIR / name
        if not path.is_file():
            alt = VOICES_DIR / Path(ref).stem
            for cand in (path, alt.with_suffix(".wav"), VOICES_DIR / Path(ref).name):
                if cand.is_file():
                    return str(cand), None
            raise HTTPException(404, f"voice file not found: {ref}")
        return str(path), None

    p = Path(ref)
    if p.is_file():
        return str(p), None
    raise HTTPException(404, f"ref_audio not found: {ref}")


def _resolve_mode(req: SpeechRequest) -> str:
    mode = (req.mode or "").strip().lower()
    if mode in ("voice_design", "voice_clone", "custom_voice"):
        return mode
    mid = (req.model or "").lower()
    if "clone" in mid:
        return "voice_clone"
    if "design" in mid or mid in ("qwen3-tts", "tts-1", "voxtral"):
        if req.ref_audio:
            return "voice_clone"
        return "voice_design"
    if mid.startswith("qwen3-tts-custom") or mid == "custom":
        return "custom_voice"
    if req.ref_audio:
        return "voice_clone"
    return "voice_design"


def _design_text(req: SpeechRequest) -> str:
    for v in (req.instructions, req.instruct, req.prompt):
        if v and str(v).strip():
            return str(v).strip()
    return ""


# --------------------------------------------------------------------------- streaming core
EXIT_ON_CUDA_ERROR = os.environ.get("QWEN_TTS_EXIT_ON_CUDA_ERROR", "0").lower() in ("1", "true", "yes", "on")
GRAPH_DECODE_MAX = 0   # 5090 port: codec decode through CUDA graphs for windows up to this many frames (0 = off)
_graph_decoders: dict[int, "_GraphDecoder"] = {}


class _GraphDecoder:
    """5090 port: replays the codec decoder (speech_tokenizer.model.decoder) from one CUDA graph per window
    length. The graph replays exactly the kernels eager mode launches, so the audio is bit-identical (checked
    by a self-test at startup); it only removes per-kernel launch overhead (~10 -> ~4 ms per decode on the
    5090). One shared memory pool per tokenizer: decodes of one model never run concurrently (model lock)."""

    def __init__(self, speech_tokenizer, max_frames: int):
        import torch
        self.dec = speech_tokenizer.model.decoder
        self.nq = int(self.dec.config.num_quantizers)
        self.dev = next(self.dec.parameters()).device
        self.max = max_frames
        self.g: dict = {}
        self.pool = None
        self.torch = torch

    def capture(self, T: int):
        torch = self.torch
        xin = torch.zeros(1, self.nq, T, dtype=torch.long, device=self.dev)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.inference_mode(), torch.cuda.stream(s):
            for _ in range(2):
                self.dec(xin)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(g, pool=self.pool):
            out = self.dec(xin)
        if self.pool is None:
            self.pool = g.pool()
        self.g[T] = (g, xin, out)

    def __call__(self, codes) -> np.ndarray:
        g, xin, out = self.g[int(codes.shape[0])]
        with self.torch.inference_mode():
            xin.copy_(codes.clamp(min=0).transpose(0, 1).unsqueeze(0))
            g.replay()
            return out.reshape(-1).to(self.torch.float32).cpu().numpy()


def _setup_graph_decoder(model, label: str):
    """Capture graphs for window lengths 1..GRAPH_DECODE_MAX and verify bit-exactness against eager decode."""
    import torch
    tok = model.speech_tokenizer
    t = time.perf_counter()
    gd = _GraphDecoder(tok, GRAPH_DECODE_MAX)
    free0 = torch.cuda.mem_get_info()[0]
    # largest first: the shared pool is sized by the largest window (~0.3 GiB for 64 frames)
    for T in range(GRAPH_DECODE_MAX, 0, -1):
        gd.capture(T)
    torch.cuda.synchronize()
    used = (free0 - torch.cuda.mem_get_info()[0]) / 2**20
    # keep only window lengths whose graph output is bit-identical to eager decode on 3 random inputs;
    # cuDNN/cuBLAS may pick other (alignment-dependent) kernels under capture for some lengths, which changes
    # bf16 rounding. Those lengths stay on eager decode, so the audio is exactly what eager would produce.
    gen = torch.Generator(device="cpu").manual_seed(1234)
    kept, dropped = [], []
    for T in sorted(gd.g):
        ok, worst = True, 0.0
        for _ in range(3):
            c = torch.randint(0, 2048, (T, gd.nq), generator=gen).to(gd.dev)
            ref, _ = _decode_eager(tok, c)
            got = gd(c)
            if ref.shape != got.shape or not np.array_equal(ref, got):
                ok = False
                if ref.shape == got.shape:
                    worst = max(worst, float(np.abs(ref - got).max()))
        (kept if ok else dropped).append(T if ok else (T, round(worst, 4)))
    for T, _w in dropped:
        gd.g.pop(T, None)
    if not kept:
        logger.warning("graph decode disabled for %s (no window length was bit-exact)", label)
        return
    _graph_decoders[id(tok)] = gd
    logger.info("graph decode ready for %s in %.1fs, ~%.0f MiB: bit-exact lengths %s; eager for %s",
                label, time.perf_counter() - t, used, kept, dropped)


def _decode_eager(speech_tokenizer, codes):
    audio_list, sr = speech_tokenizer.decode({"audio_codes": codes.unsqueeze(0)})
    audio = audio_list[0]
    if hasattr(audio, "cpu"):
        audio = audio.flatten().float().cpu().numpy()
    else:
        audio = np.asarray(audio).flatten()
    return audio, sr


def _decode_np(speech_tokenizer, codes):
    gd = _graph_decoders.get(id(speech_tokenizer)) if GRAPH_DECODE_MAX > 0 else None
    if gd is not None and int(codes.shape[0]) in gd.g:
        return gd(codes), SAMPLE_RATE
    audio_list, sr = speech_tokenizer.decode({"audio_codes": codes.unsqueeze(0)})
    audio = audio_list[0]
    if hasattr(audio, "cpu"):
        audio = audio.flatten().float().cpu().numpy()
    else:
        audio = np.asarray(audio).flatten()
    return audio, sr


# --------------------------------------------------------------------------- sync-light decode loop
def _sample_nosync(logits, temperature, top_k, top_p, do_sample, suppress_mask, eos_mask, suppress_eos):
    """Same math/order as faster_qwen3_tts.sampling.sample_logits (suppress -> temperature ->
    top-k -> top-p -> multinomial) but without boolean-index assignments, which force a
    GPU->CPU sync on every call."""
    import torch
    import torch.nn.functional as F
    ninf = float("-inf")
    logits = logits.masked_fill(suppress_mask, ninf)
    if suppress_eos:
        logits = logits.masked_fill(eos_mask, ninf)
    if not do_sample:
        return torch.argmax(logits, dim=-1)
    logits = logits / temperature
    if top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.size(-1))).values[..., -1:]
        logits = logits.masked_fill(logits < kth, ninf)
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cum = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum > top_p
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, ninf)
        logits = torch.full_like(logits, ninf).scatter(-1, sorted_indices, sorted_logits)
    return torch.multinomial(F.softmax(logits, dim=-1), 1).squeeze(-1)


def _gen_frames_nosync(talker, tie, tam, tth, tpe, config, predictor_graph, talker_graph, max_new_tokens,
                       min_new_tokens, temperature, top_k, top_p, do_sample, repetition_penalty, stats):
    """Equivalent of faster_qwen3_tts.streaming.fast_generate_streaming (CUDA-graphed talker +
    predictor) that yields one [16] frame at a time with ~1 host sync per frame instead of 3-4:
    repetition penalty uses a GPU 'seen' mask (same set semantics as unique(history)), sampling
    avoids boolean indexing, and the EOS check is pipelined one frame behind (the frame after
    EOS is computed and discarded) so the GPU queue never drains while the host waits. That
    matters most when the GPU is time-sliced with the LLM process."""
    import torch
    eos_id = config.codec_eos_token_id
    vocab = config.vocab_size
    dev = tie.device
    suppress_mask = torch.zeros(vocab, dtype=torch.bool, device=dev)
    suppress_mask[max(0, vocab - 1024):] = True
    suppress_mask[eos_id] = False
    eos_mask = torch.zeros(vocab, dtype=torch.bool, device=dev)
    eos_mask[eos_id] = True
    seen = torch.zeros(vocab, dtype=torch.bool, device=dev)

    predictor = talker.code_predictor
    codec_embed = talker.get_input_embeddings()
    codec_head = talker.codec_head
    pred_embeds = predictor.get_input_embeddings()
    ncg = config.num_code_groups

    t0 = time.perf_counter()
    out = talker.forward(inputs_embeds=tie, attention_mask=tam, use_cache=True, output_hidden_states=True,
                         return_dict=True, trailing_text_hidden=tth, tts_pad_embed=tpe, generation_step=None,
                         past_hidden=None, past_key_values=None)
    past_hidden = out.past_hidden
    gen_step = out.generation_step
    tok = _sample_nosync(out.logits[:, -1, :], temperature, top_k, top_p, do_sample, suppress_mask, eos_mask,
                         min_new_tokens > 0)
    prefill_len = talker_graph.prefill_kv(out.past_key_values)
    talker_graph.set_generation_state(tam, getattr(talker, "rope_deltas", None))
    del out
    n_text = tth.shape[1]

    # EOS is detected lazily: each sampled token is copied async to pinned memory and polled
    # with Event.query() (never blocks). The consumer also truncates at EOS (frame[0]) before
    # decoding, so at most a few frames after EOS are computed and discarded.
    from collections import deque
    watch: deque = deque()

    def _watch(t):
        pin = torch.empty(1, dtype=torch.long, pin_memory=True)
        pin.copy_(t, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        watch.append((ev, pin))

    def _eos_seen() -> bool:
        while watch and watch[0][0].query():
            _ev, pin = watch.popleft()
            if int(pin.item()) == eos_id:
                return True
        return False

    _watch(tok)
    for i in range(max_new_tokens):
        if _eos_seen():
            return
        last_id_hidden = codec_embed(tok.view(1, 1))
        cb = predictor_graph.run(torch.cat((past_hidden, last_id_hidden), dim=1))
        frame = torch.cat([tok.view(1), cb])
        seen.index_fill_(0, tok.view(1), True)
        hs = [last_id_hidden]
        for j in range(ncg - 1):
            hs.append(pred_embeds[j](cb[j].view(1, 1)))
        emb = torch.cat(hs, dim=1).sum(1, keepdim=True)
        emb = emb + (tth[:, gen_step].unsqueeze(1) if gen_step < n_text else tpe)
        pos = prefill_len + i
        if pos >= talker_graph.max_seq_len - 1:
            yield frame
            return
        hidden = talker_graph.run(emb, position=pos)
        logits = codec_head(hidden[:, -1, :]).unsqueeze(0)
        if repetition_penalty != 1.0:
            logits = torch.where(seen, torch.where(logits > 0, logits / repetition_penalty,
                                                   logits * repetition_penalty), logits)
        tok = _sample_nosync(logits.squeeze(0), temperature, top_k, top_p, do_sample, suppress_mask,
                             eos_mask, (i + 1) < min_new_tokens)
        past_hidden = hidden[:, -1:, :].clone()
        gen_step += 1
        _watch(tok)
        yield frame


def _stream_audio_sl(model, prepared, gen_kwargs, schedule, cancel: threading.Event, stats: dict):
    """Chunked decode on top of _gen_frames_nosync: frames of a chunk are launched back-to-back
    with no host sync; one sync per chunk validates EOS (frame[0]) and truncates, then decodes."""
    import torch
    m, talker, config, tie, tam, tth, tpe, ref_codes = prepared
    speech_tokenizer = m.speech_tokenizer
    eos_id = config.codec_eos_token_id
    if ref_codes is not None and CLONE_REF_CTX > 0:
        ref_codes = ref_codes[-CLONE_REF_CTX:]
    t0 = time.perf_counter()
    max_frames = int(gen_kwargs["max_new_tokens"])
    sil = _SilenceGuard(stats.get("est", 0))
    with torch.inference_mode():
        frames = _gen_frames_nosync(talker, tie, tam, tth, tpe, config, model.predictor_graph,
                                    model.talker_graph, stats=stats, **gen_kwargs)
        try:
            all_codes: list = []
            prev_gen_len = 0
            spf = None
            idx = 0
            done = False
            pulled = 0
            while not done:
                target = schedule[min(idx, len(schedule) - 1)]
                pend = []
                while len(pend) < target:
                    if cancel.is_set():
                        stats["cancelled"] = True
                        stats["stop"] = "cancel"
                        return
                    try:
                        pend.append(next(frames))
                        pulled += 1
                    except StopIteration:
                        done = True
                        # the generator ran its full budget (no EOS seen) -> frame cap
                        stats.setdefault("stop", "max_frames" if pulled >= max_frames else "eos")
                        break
                _touch(stats)
                if not pend:
                    break
                blk = torch.stack(pend)
                firsts = blk[:, 0].tolist()  # the one host sync per chunk
                if eos_id in firsts:
                    blk = blk[:firsts.index(eos_id)]
                    done = True
                    stats["stop"] = "eos"
                if blk.shape[0] == 0:
                    break
                if idx == 0:
                    stats["prefill_ms"] = round((time.perf_counter() - t0) * 1000, 1)  # prefill + first chunk gen
                idx += 1
                n_new = blk.shape[0]
                all_codes.append(blk)
                all_flat = torch.cat(all_codes, dim=0)
                n_total = all_flat.shape[0]
                if spf is None:
                    codes_in = all_flat if ref_codes is None else torch.cat([ref_codes.to(all_flat.device), all_flat], 0)
                    audio, _sr = _decode_np(speech_tokenizer, codes_in)
                    if ref_codes is not None:
                        audio = audio[int(ref_codes.shape[0] / max(codes_in.shape[0], 1) * len(audio)):]
                    new_audio = audio[prev_gen_len:]
                    prev_gen_len = len(audio)
                    if n_total >= max(CONTEXT_FRAMES, target):
                        spf = len(audio) / n_total
                else:
                    ctx_start = max(0, n_total - n_new - CONTEXT_FRAMES)
                    window = all_flat[ctx_start:]
                    n_ctx = window.shape[0] - n_new
                    audio, _sr = _decode_np(speech_tokenizer, window)
                    new_audio = audio[int(round(n_ctx * spf)):] if n_ctx > 0 else audio
                if "ttfa_ms" not in stats:
                    stats["ttfa_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                stats["frames"] = n_total
                stats["samples"] = stats.get("samples", 0) + len(new_audio)
                if not done and sil.feed(new_audio, n_total):
                    stats["stop"] = "trailing_silence"
                    done = True
                yield new_audio
        finally:
            frames.close()


def _stream_audio(model, prepared, gen_kwargs, schedule, cancel: threading.Event, stats: dict):
    """Generate codec frames (upstream fast_generate_streaming, 1 frame per yield) and
    decode them to audio following `schedule`. Yields float32 numpy chunks."""
    if SYNC_LIGHT:
        yield from _stream_audio_sl(model, prepared, gen_kwargs, schedule, cancel, stats)
        return
    import torch
    from faster_qwen3_tts.streaming import fast_generate_streaming

    m, talker, config, tie, tam, tth, tpe, ref_codes = prepared
    speech_tokenizer = m.speech_tokenizer
    if ref_codes is not None and CLONE_REF_CTX > 0:
        ref_codes = ref_codes[-CLONE_REF_CTX:]

    all_codes: list = []
    pending = 0
    prev_gen_len = 0
    spf = None  # samples per frame, calibrated in phase 1
    idx = 0
    max_frames = int(gen_kwargs["max_new_tokens"])
    sil = _SilenceGuard(stats.get("est", 0))
    t0 = time.perf_counter()
    with torch.inference_mode():
        if True:
            gen = fast_generate_streaming(
                talker=talker, talker_input_embeds=tie, attention_mask=tam,
                trailing_text_hiddens=tth, tts_pad_embed=tpe, config=config,
                predictor_graph=model.predictor_graph, talker_graph=model.talker_graph,
                chunk_size=1, **gen_kwargs,
            )
        try:
            finished = False
            while not finished:
                try:
                    codec, timing = next(gen)
                    all_codes.append(codec)
                    pending += codec.shape[0]
                    if timing.get("chunk_index") == 0:
                        stats["prefill_ms"] = round(timing.get("prefill_ms", 0.0), 1)
                    finished = bool(timing.get("is_final"))
                except StopIteration:
                    finished = True
                if cancel.is_set():
                    stats["cancelled"] = True
                    stats["stop"] = "cancel"
                    return
                _touch(stats)
                target = schedule[min(idx, len(schedule) - 1)]
                if pending == 0 or (pending < target and not finished):
                    continue
                n_new = pending
                pending = 0
                idx += 1
                all_flat = torch.cat(all_codes, dim=0)
                n_total = all_flat.shape[0]
                if spf is None:
                    # phase 1: accumulated decode (optionally with reference-tail context)
                    codes_in = all_flat if ref_codes is None else torch.cat([ref_codes.to(all_flat.device), all_flat], 0)
                    audio, _sr = _decode_np(speech_tokenizer, codes_in)
                    if ref_codes is not None:
                        cut = int(ref_codes.shape[0] / max(codes_in.shape[0], 1) * len(audio))
                        audio = audio[cut:]
                    new_audio = audio[prev_gen_len:]
                    prev_gen_len = len(audio)
                    if n_total >= max(CONTEXT_FRAMES, target):
                        spf = len(audio) / n_total
                else:
                    ctx_start = max(0, n_total - n_new - CONTEXT_FRAMES)
                    window = all_flat[ctx_start:]
                    n_ctx = window.shape[0] - n_new
                    audio, _sr = _decode_np(speech_tokenizer, window)
                    new_audio = audio[int(round(n_ctx * spf)):] if n_ctx > 0 else audio
                if "ttfa_ms" not in stats:
                    stats["ttfa_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                stats["frames"] = n_total
                stats["samples"] = stats.get("samples", 0) + len(new_audio)
                if finished:
                    stats.setdefault("stop", "max_frames" if n_total >= max_frames else "eos")
                elif sil.feed(new_audio, n_total):
                    stats["stop"] = "trailing_silence"
                    finished = True
                yield new_audio
                if finished:
                    break
        finally:
            gen.close()


def _prepare_design(req: SpeechRequest, language: str):
    instruct = _design_text(req) or f"Speak naturally as voice '{req.voice}'."
    if design_model.model.model.tts_model_type != "voice_design":
        raise HTTPException(500, "Loaded design model does not support voice design")
    design_model.model._validate_languages([language])

    def prepare(m=None):
        out = (m or design_model)._prepare_generation_custom(
            text=req.input, language=language, speaker=None, instruct=instruct,
            non_streaming_mode=True if req.non_streaming_mode is None else bool(req.non_streaming_mode),
        )
        return (*out, None)

    # VoiceDesign sampling: upstream defaults (unchanged from v1; request values ignored)
    # max_new_tokens: min(client value, server runaway cap)
    gen_kwargs = dict(max_new_tokens=_frame_cap(req.input, req.max_new_tokens)[0], min_new_tokens=2,
                      temperature=0.9, top_k=50, top_p=1.0, do_sample=True, repetition_penalty=1.05)
    return design_model, prepare, gen_kwargs, {}


def _prepare_clone(req: SpeechRequest, language: str):
    ref = req.ref_audio
    ref_text = req.ref_text or ""
    if not ref:
        lib = VOICES_DIR / f"{req.voice}.wav"
        if lib.is_file():
            ref = f"/voices/{req.voice}.wav"
            txt = VOICES_DIR / f"{req.voice}.txt"
            if not ref_text and txt.is_file():
                ref_text = txt.read_text(encoding="utf-8", errors="replace").strip()
    if not ref:
        raise HTTPException(404, f"voice_clone: no ref_audio and no library voice '{req.voice}' in {VOICES_DIR}")
    path, cleanup = _resolve_ref_audio(ref)
    if not ref_text:
        sibling = Path(path).with_suffix(".txt")
        if sibling.is_file():
            ref_text = sibling.read_text(encoding="utf-8", errors="replace").strip()
    env = os.environ
    temp = req.temperature if req.temperature is not None else float(env.get("QWEN_TTS_CLONE_TEMPERATURE", "0.5"))
    top_k = req.top_k if req.top_k is not None else int(env.get("QWEN_TTS_CLONE_TOP_K", "20"))
    top_p = req.top_p if req.top_p is not None else float(env.get("QWEN_TTS_CLONE_TOP_P", "0.9"))
    if req.do_sample is None:
        do_sample = env.get("QWEN_TTS_CLONE_DO_SAMPLE", "1").lower() not in ("0", "false", "no", "off")
    else:
        do_sample = bool(req.do_sample)
    if req.non_streaming_mode is not None:
        non_stream = bool(req.non_streaming_mode)
    else:
        # NOTE: non_streaming_mode only controls how the TEXT is fed to the model
        # (all in the prefill vs one token per step); audio streams either way.
        forced = env.get("QWEN_TTS_CLONE_NON_STREAMING_MODE", "").strip().lower()
        if forced in ("1", "true", "yes", "on"):
            non_stream = True
        elif forced in ("0", "false", "no", "off"):
            non_stream = False
        else:  # v1 behaviour
            fmt = (req.response_format or "wav").lower()
            non_stream = (not req.stream) or fmt in ("wav", "mp3", "opus", "flac")
    xvec_only = bool(req.xvec_only) if req.xvec_only is not None else False
    append_silence = bool(req.append_silence) if req.append_silence is not None else True
    logger.info("voice_clone path=%s temp=%s top_k=%s top_p=%s do_sample=%s non_stream=%s xvec_only=%s chars=%s",
                path, temp, top_k, top_p, do_sample, non_stream, xvec_only, len(req.input or ""))

    def prepare(m=None):
        return (m or clone_model)._prepare_generation(
            text=req.input, language=language, ref_audio=path, ref_text=ref_text or "",
            xvec_only=xvec_only, non_streaming_mode=non_stream, append_silence=append_silence,
            voice_clone_prompt=None, instruct=None,
        )

    gen_kwargs = dict(max_new_tokens=_frame_cap(req.input, req.max_new_tokens)[0], min_new_tokens=2,
                      temperature=temp, top_k=top_k, top_p=top_p, do_sample=do_sample, repetition_penalty=1.05)
    return clone_model, prepare, gen_kwargs, {"cleanup": cleanup}


def _touch(stats: dict):
    stats["last_progress"] = time.time()


def _frame_cap(text: Optional[str], client_max: Optional[int], default: int = 2048) -> tuple[int, Optional[int]]:
    """Return (effective max_new_tokens, server cap or None); server cap = ceil(PER_CHAR * est + BASE)
    with est = _spoken_len(text) (v2.2+; v2.1 used raw characters; v2.3 adds +3/break, base 35)."""
    client = int(client_max) if client_max else default
    if MAX_FRAMES_PER_CHAR <= 0:
        return client, None
    server = int(math.ceil(MAX_FRAMES_PER_CHAR * _spoken_len(text) + MAX_FRAMES_BASE))
    return max(1, min(client, server)), server


class _SilenceGuard:
    """Counts consecutive near-silent audio (80 ms windows at 24 kHz); may stop only once
    frames >= SILENCE_ARM_FPC * estimated spoken chars (i.e. after the text should have been spoken)."""

    WIN = 1920

    def __init__(self, est_chars: int, sample_rate: int = 24000):
        self.enabled = TRAILING_SILENCE_S > 0
        self.need = int(TRAILING_SILENCE_S * sample_rate)
        self.arm_frames = SILENCE_ARM_FPC * est_chars
        self.run = 0

    def feed(self, audio: np.ndarray, n_frames: int) -> bool:
        """Feed newly emitted audio; True -> stop generation now."""
        if not self.enabled or audio is None or len(audio) == 0:
            return False
        a = np.asarray(audio, dtype=np.float32)
        for i in range(0, len(a), self.WIN):
            w = a[i:i + self.WIN]
            if float(np.sqrt(np.mean(w * w))) < SILENCE_RMS:
                self.run += len(w)
            else:
                self.run = 0
        return n_frames >= self.arm_frames and self.run >= self.need


async def _run_stream(req_id: int, mode: str, prio: int, make_iter, stats: dict,
                      cancel: threading.Event) -> AsyncGenerator[np.ndarray, None]:
    """Run make_iter() in a worker thread under the scheduling lock; relay chunks."""
    q: queue.Queue = queue.Queue()
    _DONE = object()
    lock = _lock_for(mode)

    def producer():
        t_q = time.perf_counter()
        slot = None
        try:
            slot = lock.acquire(prio, cancel)
            stats["queue_ms"] = round((time.perf_counter() - t_q) * 1000, 1)
            if slot is None:
                stats["cancelled"] = True
                return
            stats["started"] = time.time()
            stats["slot"] = slot
            _touch(stats)
            with _state_lock:
                _active[req_id] = stats
            models = MODELS.get(mode) or [None]
            m = models[slot] if (LOCK_MODE == "per-model" and slot < len(models)) else models[0]
            streams = STREAMS.get(mode) or []
            st = streams[slot] if (LOCK_MODE == "per-model" and slot < len(streams)) else None
            import contextlib
            ctx = contextlib.nullcontext()
            if st is not None:
                import torch
                ctx = torch.cuda.stream(st)
            with ctx:
                it = make_iter(m)
                try:
                    for chunk in it:
                        q.put(chunk)
                        if cancel.is_set():
                            stats["cancelled"] = True
                            break
                finally:
                    it.close()
        except Exception as exc:  # noqa: BLE001
            q.put(exc)
            # 5090 port: a CUDA error is sticky (every later request fails while /health still says ok).
            # Exit so systemd restarts the service (seen once under WSL2: "CUDA error: unknown error" hit
            # this server and the ASR server at the same moment).
            if EXIT_ON_CUDA_ERROR and ("CUDA error" in str(exc) or type(exc).__name__ == "AcceleratorError"):
                logger.critical("CUDA error in request %s (%s); exiting in 1 s for a clean restart", req_id, exc)
                threading.Timer(1.0, lambda: os._exit(70)).start()
        finally:
            with _state_lock:
                _active.pop(req_id, None)
            if slot is not None:
                lock.release(slot)
            q.put(_DONE)

    threading.Thread(target=producer, daemon=True, name=f"tts-{req_id}").start()
    loop = asyncio.get_running_loop()
    while True:
        item = await loop.run_in_executor(None, q.get)
        if item is _DONE:
            break
        if isinstance(item, Exception):
            raise item
        yield item


# --------------------------------------------------------------------------- endpoints
@app.get("/health")
async def health():
    now = time.time()
    with _state_lock:
        active = list(_active.values())
    wedged = any(now - s.get("last_progress", now) > 45 for s in active)
    return {
        "status": "ok" if READY and not wedged else ("wedged" if wedged else "starting"),
        "ready": READY,
        "backend": "faster-qwen3-tts",
        "streaming": True,
        "chunk_size": CHUNK_SIZE,
        "chunk_schedule": CHUNK_SCHEDULE,
        "sample_rate": SAMPLE_RATE,
        "design_loaded": design_model is not None,
        "clone_loaded": clone_model is not None,
        "custom_loaded": custom_model is not None,
        "voices_dir": str(VOICES_DIR),
        "voice_count": len(_list_voice_library()),
        "busy": len(active),
        "queued": _global_lock.queued() + sum(l.queued() for l in _model_locks.values()),
        "wedged": wedged,
        "lock_mode": LOCK_MODE,
        "runaway_guard": {"version": "2.3", "cap_basis": "estimated_spoken_chars+3/break",
                          "max_frames_per_char": MAX_FRAMES_PER_CHAR, "max_frames_base": MAX_FRAMES_BASE,
                          "trailing_silence_s": TRAILING_SILENCE_S, "silence_arm_frames_per_char": SILENCE_ARM_FPC,
                          "caps_fired": _guard_counts["cap"],
                          "silence_stops": _guard_counts["silence"]},
    }


@app.get("/v1/models")
async def models():
    data = []
    if design_model is not None:
        data.append({"id": "qwen3-tts", "object": "model", "owned_by": "aeon"})
    if clone_model is not None:
        data.append({"id": "qwen3-tts-clone", "object": "model", "owned_by": "aeon"})
    if custom_model is not None:
        data.append({"id": "qwen3-tts-custom", "object": "model", "owned_by": "aeon"})
    return {"object": "list", "data": data}


@app.get("/v1/audio/voices")
async def voices():
    return {"object": "list", "data": _list_voice_library()}


@app.post("/v1/audio/speech")
async def create_speech(req: SpeechRequest, request: Request):
    if not req.input.strip():
        raise HTTPException(400, "'input' text is empty")
    if not READY:
        raise HTTPException(503, "TTS warming up")
    fmt = req.response_format.lower()
    if fmt not in ("wav", "pcm", "flac"):
        raise HTTPException(400, "Use response_format 'wav', 'pcm' (streaming) or 'flac' (buffered)")

    mode = _resolve_mode(req)
    language = (req.language or LANGUAGE_DEFAULT).strip() or LANGUAGE_DEFAULT
    extra: dict = {}
    if mode == "voice_design":
        if design_model is None:
            raise HTTPException(503, "VoiceDesign model not loaded")
        model, prepare, gen_kwargs, extra = _prepare_design(req, language)
    elif mode == "voice_clone":
        if clone_model is None:
            raise HTTPException(503, "Base/clone model not loaded")
        model, prepare, gen_kwargs, extra = _prepare_clone(req, language)
    else:
        if custom_model is None:
            raise HTTPException(503, "CustomVoice model not loaded")
        model = custom_model
        prepare = None
        gen_kwargs = {}

    cleanup = extra.get("cleanup")
    req_id = next(_req_ids)
    live = bool(req.stream) or len(req.input) <= LIVE_MAX_CHARS
    prio = 0 if live else 1
    cancel = threading.Event()
    est_chars = _spoken_len(req.input)
    stats: dict = {"id": req_id, "mode": mode, "voice": req.voice, "chars": len(req.input), "est": est_chars,
                   "prio": prio}
    eff_max, server_cap = _frame_cap(req.input, req.max_new_tokens)
    client_max = int(req.max_new_tokens) if req.max_new_tokens else None
    t_req = time.perf_counter()

    def make_iter(m=None):
        if mode == "custom_voice":
            it = custom_model.generate_custom_voice_streaming(
                text=req.input, speaker=(req.voice or "ryan").lower(), language=language,
                instruct=_design_text(req) or None, chunk_size=CHUNK_SCHEDULE[-1],
                max_new_tokens=eff_max)
            for chunk, _sr, _t in it:
                if cancel.is_set():
                    stats["cancelled"] = True
                    break
                _touch(stats)
                stats["samples"] = stats.get("samples", 0) + len(chunk)
                stats.setdefault("ttfa_ms", round((time.perf_counter() - t_req) * 1000, 1))
                yield chunk
            return
        mm = m or model
        prepared = prepare(mm)
        yield from _stream_audio(mm, prepared, gen_kwargs, CHUNK_SCHEDULE, cancel, stats)

    def finish():
        wall = time.perf_counter() - t_req
        audio_s = stats.get("samples", 0) / SAMPLE_RATE
        stop = stats.get("stop", "cancel" if stats.get("cancelled") else "eos")
        logger.info("done id=%s mode=%s voice=%s chars=%s prio=%s queue_ms=%s prefill_ms=%s ttfa_ms=%s "
                    "frames=%s audio_s=%.2f wall_s=%.2f rtf=%.2f cancelled=%s max_frames=%s stop=%s est=%s",
                    req_id, mode, req.voice, len(req.input), prio, stats.get("queue_ms"),
                    stats.get("prefill_ms"), stats.get("ttfa_ms"), stats.get("frames"), audio_s, wall,
                    (audio_s / wall) if wall > 0 else 0, stats.get("cancelled", False), eff_max, stop, est_chars)
        if stop == "max_frames":
            by_server = server_cap is not None and (client_max is None or server_cap < client_max)
            if by_server:
                _guard_counts["cap"] += 1
            logger.warning("runaway cap fired id=%s mode=%s voice=%s chars=%s est=%s frames=%s audio_s=%.2f cap=%s "
                           "(server=%s client=%s; limit set by %s)", req_id, mode, req.voice, len(req.input), est_chars,
                           stats.get("frames"), audio_s, eff_max, server_cap, client_max,
                           "server" if by_server else "client")
        elif stop == "trailing_silence":
            _guard_counts["silence"] += 1
            logger.warning("trailing-silence stop id=%s mode=%s voice=%s chars=%s est=%s frames=%s audio_s=%.2f "
                           "(>= %.2fs near-silent, armed at %.1f frames)", req_id, mode, req.voice, len(req.input),
                           est_chars, stats.get("frames"), audio_s, TRAILING_SILENCE_S, SILENCE_ARM_FPC * est_chars)
        if cleanup and os.path.isfile(cleanup):
            try:
                os.unlink(cleanup)
            except OSError:
                pass

    if fmt == "flac":
        import soundfile as sf
        parts = []
        try:
            async for chunk in _run_stream(req_id, mode, prio, make_iter, stats, cancel):
                parts.append(chunk)
        finally:
            cancel.set()
            finish()
        pcm = np.concatenate(parts) if parts else np.zeros(1, dtype=np.float32)
        buf = io.BytesIO()
        sf.write(buf, np.clip(pcm, -1, 1), SAMPLE_RATE, format="FLAC", subtype="PCM_16")
        return Response(content=buf.getvalue(), media_type="audio/flac")

    content_type = "audio/wav" if fmt == "wav" else "audio/pcm"

    async def audio_stream():
        try:
            if fmt == "wav":
                yield _wav_header(SAMPLE_RATE)
            async for chunk in _run_stream(req_id, mode, prio, make_iter, stats, cancel):
                yield _to_pcm16(chunk)
        except Exception:
            logger.exception("TTS stream failed id=%s mode=%s", req_id, mode)
            raise
        finally:
            # runs on normal completion AND on client disconnect (generator closed)
            cancel.set()
            finish()

    return StreamingResponse(audio_stream(), media_type=content_type)


# --------------------------------------------------------------------------- startup
def _compile_model(m, mode: str):
    import torch
    m.predictor_graph._full_loop = torch.compile(m.predictor_graph._full_loop, mode=mode, dynamic=False)
    m.talker_graph._decode_step = torch.compile(m.talker_graph._decode_step, mode=mode, dynamic=False)


def _warmup():
    """Capture graphs (and compile) with one tiny real generation per model, then
    pre-encode every library clone voice so its first use is fast."""
    import torch
    cancel = threading.Event()
    if design_model is not None:
        t = time.perf_counter()
        req = SpeechRequest(model="qwen3-tts", input="Warm up.", instructions="A calm neutral voice.",
                            max_new_tokens=40)
        model, prepare, gk, _ = _prepare_design(req, LANGUAGE_DEFAULT)
        for k, r in enumerate(MODELS.get("voice_design") or [model]):
            st = (STREAMS.get("voice_design") or [None] * (k + 1))[k]
            with (torch.cuda.stream(st) if st is not None else contextlib.nullcontext()):
                for _ in range(2):
                    for _c in _stream_audio(r, prepare(r), gk, CHUNK_SCHEDULE, cancel, {}):
                        pass
        torch.cuda.synchronize()
        logger.info("warmup design done in %.1fs", time.perf_counter() - t)
    if clone_model is not None:
        t = time.perf_counter()
        n = 0
        replicas = MODELS.get("voice_clone") or [clone_model]
        for v in _list_voice_library():
            wav = VOICES_DIR / f"{v['id']}.wav"
            txt = wav.with_suffix(".txt")
            if not txt.is_file():
                continue
            ref_text = txt.read_text(encoding="utf-8", errors="replace").strip()
            try:
                for r in replicas:
                    r._resolve_voice_clone_prompt_from_reference(
                        input_ids=[None], ref_audio=str(wav), ref_text=ref_text, xvec_only=False, append_silence=True)
                n += 1
            except Exception as e:  # noqa: BLE001
                logger.warning("pre-encode voice %s failed: %s", v["id"], e)
        voices = [v["id"] for v in _list_voice_library() if v["has_transcript"]]
        if voices:
            req = SpeechRequest(model="qwen3-tts-clone", mode="voice_clone", input="Warm up.", voice=voices[0],
                                max_new_tokens=40, stream=True, response_format="pcm")
            model, prepare, gk, extra = _prepare_clone(req, LANGUAGE_DEFAULT)
            for k, r in enumerate(replicas):
                st = (STREAMS.get("voice_clone") or [None] * (k + 1))[k]
                with (torch.cuda.stream(st) if st is not None else contextlib.nullcontext()):
                    for _ in range(2):
                        for _c in _stream_audio(r, prepare(r), gk, CHUNK_SCHEDULE, cancel, {}):
                            pass
        torch.cuda.synchronize()
        logger.info("warmup clone done in %.1fs (pre-encoded %d voices x %d replicas)", time.perf_counter() - t, n,
                    len(replicas))
    if custom_model is not None:
        for _c in custom_model.generate_custom_voice_streaming(text="Warm up.", speaker="ryan", language=LANGUAGE_DEFAULT,
                                                               chunk_size=CHUNK_SCHEDULE[-1], max_new_tokens=40):
            pass


def main():
    global design_model, clone_model, custom_model, CHUNK_SIZE, CHUNK_SCHEDULE, SAMPLE_RATE, VOICES_DIR
    global LANGUAGE_DEFAULT, CLONE_REF_CTX, READY, LOCK_MODE, LIVE_MAX_CHARS, SYNC_LIGHT
    global MAX_FRAMES_PER_CHAR, MAX_FRAMES_BASE, TRAILING_SILENCE_S, SILENCE_RMS, SILENCE_ARM_FPC, GRAPH_DECODE_MAX

    env = os.environ
    p = argparse.ArgumentParser(description="AEON faster-qwen3-tts design+clone server v2")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8002)
    p.add_argument("--device", default="cuda")
    p.add_argument("--chunk-size", type=int, default=int(env.get("QWEN_TTS_CHUNK_SIZE", "8")))
    p.add_argument("--chunk-schedule", default=env.get("QWEN_TTS_CHUNK_SCHEDULE", ""),
                   help="comma list of frames per chunk, last repeats (default: --chunk-size)")
    p.add_argument("--voices-dir", default=env.get("QWEN_TTS_VOICES_DIR", "voices"))
    p.add_argument("--language", default=env.get("QWEN_TTS_LANGUAGE", "English"))
    p.add_argument("--design-model", default=env.get("QWEN_TTS_DESIGN_MODEL",
                                                     "models/Qwen3-TTS-12Hz-1.7B-VoiceDesign"))
    p.add_argument("--clone-model", default=env.get("QWEN_TTS_CLONE_MODEL",
                                                    "models/Qwen3-TTS-12Hz-1.7B-Base"))
    p.add_argument("--custom-model", default=env.get("QWEN_TTS_CUSTOM_MODEL",
                                                     "models/Qwen3-TTS-12Hz-0.6B-CustomVoice"))
    p.add_argument("--load-custom", action="store_true", help="Also load CustomVoice fallback")
    p.add_argument("--max-seq-len", type=int, default=int(env.get("QWEN_TTS_MAX_SEQ_LEN", "2048")))
    p.add_argument("--compile", default=env.get("QWEN_TTS_COMPILE", "none"),
                   choices=["none", "default", "max-autotune-no-cudagraphs", "reduce-overhead", "max-autotune"],
                   help="torch.compile mode for talker decode + predictor loop before CUDA-graph capture")
    p.add_argument("--clone-ref-ctx", type=int, default=int(env.get("QWEN_TTS_CLONE_REF_CTX", "25")),
                   help="reference frames used as codec context for early clone chunks (0 = full reference)")
    p.add_argument("--lock", default=env.get("QWEN_TTS_LOCK", "global"), choices=["global", "per-model"])
    p.add_argument("--live-max-chars", type=int, default=int(env.get("QWEN_TTS_LIVE_MAX_CHARS", "300")))
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--max-frames-per-char", type=float, default=float(env.get("QWEN_TTS_MAX_FRAMES_PER_CHAR", "1.6")),
                   help="server cap on codec frames = ceil(this * est_spoken_chars + base), min'd with max_new_tokens (0 = off)")
    p.add_argument("--max-frames-base", type=float, default=float(env.get("QWEN_TTS_MAX_FRAMES_BASE", "35")))
    p.add_argument("--trailing-silence-s", type=float, default=float(env.get("QWEN_TTS_TRAILING_SILENCE_S", "2.0")),
                   help="stop after this much consecutive near-silent audio near the end of the text (0 = off)")
    p.add_argument("--silence-rms", type=float, default=float(env.get("QWEN_TTS_SILENCE_RMS", "0.005")))
    p.add_argument("--silence-arm-fpc", type=float,
                   default=float(env.get("QWEN_TTS_SILENCE_ARM_FRAMES_PER_CHAR", "1.1")))
    p.add_argument("--decode-loop", default=env.get("QWEN_TTS_DECODE_LOOP", "synclight"),
                   choices=["synclight", "upstream"], help="frame generation loop")
    p.add_argument("--design-replicas", type=int, default=int(env.get("QWEN_TTS_DESIGN_REPLICAS", "1")),
                   help="5090 port: VoiceDesign model copies (concurrent design streams; needs --lock per-model)")
    p.add_argument("--clone-replicas", type=int, default=int(env.get("QWEN_TTS_CLONE_REPLICAS", "1")),
                   help="5090 port: Base/clone model copies (concurrent clone streams; needs --lock per-model)")
    p.add_argument("--replica-streams", default=env.get("QWEN_TTS_REPLICA_STREAMS", "auto"),
                   choices=["auto", "on", "off"],
                   help="5090 port: one CUDA stream per replica (auto = on when per-model lock)")
    p.add_argument("--graph-decode-max", type=int, default=int(env.get("QWEN_TTS_GRAPH_DECODE_MAX", "0")),
                   help="5090 port: CUDA-graph the codec decoder for windows of 1..N frames (bit-exact; 0 = off)")
    args = p.parse_args()
    GRAPH_DECODE_MAX = max(0, args.graph_decode_max)

    CHUNK_SIZE = args.chunk_size
    CHUNK_SCHEDULE = [int(x) for x in args.chunk_schedule.split(",") if x.strip()] or [CHUNK_SIZE]
    if any(c < 1 for c in CHUNK_SCHEDULE):
        raise SystemExit("chunk schedule values must be >= 1")
    CHUNK_SIZE = CHUNK_SCHEDULE[-1]
    VOICES_DIR = Path(args.voices_dir)
    LANGUAGE_DEFAULT = args.language
    CLONE_REF_CTX = args.clone_ref_ctx
    LOCK_MODE = args.lock
    LIVE_MAX_CHARS = args.live_max_chars
    SYNC_LIGHT = args.decode_loop == "synclight"
    MAX_FRAMES_PER_CHAR = args.max_frames_per_char
    MAX_FRAMES_BASE = args.max_frames_base
    TRAILING_SILENCE_S = args.trailing_silence_s
    SILENCE_RMS = args.silence_rms
    SILENCE_ARM_FPC = args.silence_arm_fpc
    VOICES_DIR.mkdir(parents=True, exist_ok=True)

    if not Path("/voices").exists():
        try:
            os.symlink(str(VOICES_DIR), "/voices")
        except OSError as e:
            logger.info("no /voices symlink (%s); /voices/<name>.wav refs resolve to %s", e, VOICES_DIR)

    # qwen_tts reads config.rope_theta without a fallback, which fails on the codec's config with current
    # transformers. Patch that line in the installed file BEFORE the package is imported: a patch applied
    # after the import only takes effect on the next start.
    try:
        import importlib.util
        spec = importlib.util.find_spec("qwen_tts")
        compat_file = Path(spec.submodule_search_locations[0]) / "_transformers_compat.py"
        src = compat_file.read_text()
        if 'getattr(config, "rope_theta"' not in src and "config.rope_theta" in src:
            compat_file.write_text(
                src.replace("base = config.rope_theta", 'base = getattr(config, "rope_theta", 10000.0)'))
            logger.info("patched qwen_tts rope_theta getattr")
    except Exception as e:  # noqa: BLE001
        logger.warning("compat patch skipped: %s", e)

    import torch
    from faster_qwen3_tts import FasterQwen3TTS

    def load(path, what):
        if not Path(path).exists():
            logger.warning("%s path missing: %s", what, path)
            return None
        logger.info("Loading %s %s (max_seq_len=%d)", what, path, args.max_seq_len)
        m = FasterQwen3TTS.from_pretrained(path, device=args.device, max_seq_len=args.max_seq_len)
        if args.compile != "none":
            _compile_model(m, args.compile)
        return m

    design_model = load(args.design_model, "VoiceDesign")
    clone_model = load(args.clone_model, "Base/clone")
    if args.load_custom:
        custom_model = load(args.custom_model, "CustomVoice")

    if (args.design_replicas > 1 or args.clone_replicas > 1) and LOCK_MODE != "per-model":
        logger.warning("replicas > 1 need --lock per-model; switching lock mode to per-model")
        LOCK_MODE = "per-model"
    MODELS["voice_design"] = [design_model] if design_model is not None else []
    MODELS["voice_clone"] = [clone_model] if clone_model is not None else []
    for _ in range(1, args.design_replicas if design_model is not None else 1):
        MODELS["voice_design"].append(load(args.design_model, "VoiceDesign replica"))
    for _ in range(1, args.clone_replicas if clone_model is not None else 1):
        MODELS["voice_clone"].append(load(args.clone_model, "Base/clone replica"))
    use_streams = args.replica_streams == "on" or (args.replica_streams == "auto" and LOCK_MODE == "per-model")
    if use_streams:
        for k in ("voice_design", "voice_clone"):
            STREAMS[k] = [torch.cuda.Stream() for _ in MODELS[k]]

    if design_model is None and clone_model is None and custom_model is None:
        raise SystemExit("No TTS models loaded")

    for m in (design_model, clone_model, custom_model):
        if m is not None:
            SAMPLE_RATE = int(getattr(m, "sample_rate", None) or 24000)
            break

    if GRAPH_DECODE_MAX > 0:
        for k, label in (("voice_design", "VoiceDesign"), ("voice_clone", "Base/clone")):
            for i, r in enumerate(MODELS.get(k) or []):
                try:
                    _setup_graph_decoder(r, f"{label}#{i}")
                except Exception as e:  # noqa: BLE001
                    logger.warning("graph decode setup failed for %s#%d (eager decode stays): %s", label, i, e)

    if not args.no_warmup:
        t = time.perf_counter()
        _warmup()
        logger.info("warmup complete in %.1fs (compile=%s)", time.perf_counter() - t, args.compile)
    READY = True

    try:  # 5090 port: report this process's own GPU memory (nvidia-smi shows no per-process figure under WSL2)
        free_b, total_b = torch.cuda.mem_get_info()
        logger.info("gpu memory: torch allocated=%.2f GiB reserved=%.2f GiB peak_reserved=%.2f GiB; device free=%.2f of %.2f GiB",
                    torch.cuda.memory_allocated() / 2**30, torch.cuda.memory_reserved() / 2**30,
                    torch.cuda.max_memory_reserved() / 2**30, free_b / 2**30, total_b / 2**30)
    except Exception as e:  # noqa: BLE001
        logger.warning("gpu memory report failed: %s", e)

    logger.info(
        "Ready faster-qwen3-tts v2.3 on %s:%s loop=%s schedule=%s compile=%s max_seq_len=%s clone_ref_ctx=%s lock=%s "
        "design=%s clone=%s custom=%s voices=%s runaway_guard=(%.2f*est_spoken_chars+%g, silence %.2fs rms<%g after %.2f f/est-char)",
        args.host, args.port, args.decode_loop, CHUNK_SCHEDULE, args.compile, args.max_seq_len, CLONE_REF_CTX, LOCK_MODE,
        design_model is not None, clone_model is not None, custom_model is not None, len(_list_voice_library()),
        MAX_FRAMES_PER_CHAR, MAX_FRAMES_BASE, TRAILING_SILENCE_S, SILENCE_RMS, SILENCE_ARM_FPC,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", timeout_keep_alive=30)


if __name__ == "__main__":
    main()
