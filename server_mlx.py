#!/usr/bin/env python3
"""
Qwen3-TTS streaming server for Apple silicon, on MLX (mlx-audio).

It answers the same API as server.py, the CUDA server: /health, /v1/models, /v1/audio/voices and
/v1/audio/speech, with the same request fields, the same two models (qwen3-tts = described voice,
qwen3-tts-clone = library voice), the same voice library layout and the same runaway guard. A client,
scripts/smoke.py, scripts/bench.py and scripts/voice.py do not need to know which one answers.
/health reports "backend": "mlx-audio".

What differs from server.py:
  * Engine: mlx-audio's Qwen3-TTS model through its public generate() call. No torch, no CUDA, no
    compile step; the server is ready a few seconds after it starts.
  * One chunk size (--chunk-size, in codec frames of 80 ms) in place of a chunk schedule. The MLX
    decoder decodes only the new frames of each chunk, so small chunks cost little.
  * Every MLX call runs in one worker thread. --lock global: one generation at a time, live requests
    first. --lock per-model: a described and a cloned voice generate side by side, chunk by chunk.
  * A cloned voice with a transcript runs with the engine's repetition penalty for cloning (1.5 or
    more). "do_sample": false decodes greedily, all codebooks included.
  * No CustomVoice fallback and no model replicas. Request fields that only steer the CUDA engine
    (speed, non_streaming_mode, append_silence) are accepted and ignored.

The helpers for the request contract and the runaway guard are the ones of server.py v2.3.

Origins. The model is Qwen3-TTS by the Qwen team at Alibaba Cloud (Apache-2.0,
https://github.com/QwenLM/Qwen3-TTS), in the MLX conversions published by mlx-community. The engine is
mlx-audio by Prince Canuma (MIT, https://github.com/Blaizzy/mlx-audio), on Apple's MLX (MIT,
https://github.com/ml-explore/mlx); this file calls it and contains none of its code. _to_pcm16,
_wav_header, the request model and the chunk relay of _run_stream come from server.py, which has them
from the example server of faster-qwen3-tts: portions Copyright (c) 2026 Andres Marafioti, MIT License.
The notice follows this docstring. Every project this file builds on is listed in THIRD_PARTY_NOTICES.md.
"""
# ---------------------------------------------------------------------------
# Portions of this file are adapted, by way of server.py, from faster-qwen3-tts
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
logger = logging.getLogger("aeon-mlx-tts")

app = FastAPI(title="AEON qwen3-tts on MLX (design+clone)")
FRAME_RATE = 12.5            # codec frames per second (80 ms each)
CHUNK_SIZE = 4               # frames per streamed chunk
SAMPLE_RATE = 24000
VOICES_DIR = Path(os.environ.get("QWEN_TTS_VOICES_DIR", "voices"))
LANGUAGE_DEFAULT = "English"
LIVE_MAX_CHARS = 300         # non-streaming requests up to this length count as "live"
LOCK_MODE = "global"
READY = False
LANGUAGES: set[str] = set()
VERSIONS: dict[str, str] = {}

# runaway guard - overridden from the environment in main()
MAX_FRAMES_PER_CHAR = 1.6    # 0 = no server cap (client max_new_tokens only)
MAX_FRAMES_BASE = 35
TRAILING_SILENCE_S = 2.0     # 0 = off
SILENCE_RMS = 0.005          # 80 ms window RMS (float audio) counted as near-silent
SILENCE_ARM_FPC = 1.1        # silence stop only after this many frames per ESTIMATED SPOKEN char
_guard_counts = {"cap": 0, "silence": 0}
# sampling of a described voice: the model's reference values, the same as in server.py
DESIGN_SAMPLING = dict(temperature=0.9, top_k=50, top_p=1.0, repetition_penalty=1.05)

# spoken-length estimate: characters that are read out as several words weigh more
_RE_DIGIT = re.compile(r"[0-9]")
_RE_SYM = re.compile(r"[$%°&@#+=/€£¥]")
_RE_ACRO = re.compile(r"\b[A-Z]{2,}\b")
_RE_HEX = re.compile(r"\b0[xX][0-9a-fA-F]+")
_RE_EMOJI = re.compile("[\U0001F000-\U0001FAFF⌀-⏿☀-➿⬀-⯿]")
_RE_LAUGH = re.compile(r"(?i)\b(?:h[aeiou]){2,}h?\b")
_RE_BREAK = re.compile("[.?!…;:][\"'”’)\\]]*(?=\\s|$)"
                       "|(?:[\U0001F000-\U0001FAFF⌀-⏿☀-➿⬀-⯿][️‍]*)+(?=\\s|$)")


def _spoken_len(text: Optional[str]) -> int:
    """Estimated spoken length in characters: len + 3*digits + 5*symbols + 2*acronym letters
    + 2*hex chars + 3*emoji + 2*laughter chars + 3*sentence/pause breaks."""
    t = text or ""
    return (len(t) + 3 * len(_RE_DIGIT.findall(t)) + 5 * len(_RE_SYM.findall(t))
            + 2 * sum(len(m) for m in _RE_ACRO.findall(t)) + 2 * sum(len(m) for m in _RE_HEX.findall(t))
            + 3 * len(_RE_EMOJI.findall(t)) + 2 * sum(len(m) for m in _RE_LAUGH.findall(t))
            + 3 * len(_RE_BREAK.findall(t)))


def _frame_cap(text: Optional[str], client_max: Optional[int], default: int = 2048) -> tuple[int, Optional[int]]:
    """Return (effective frame limit, server cap or None); server cap = ceil(PER_CHAR * est + BASE)."""
    client = int(client_max) if client_max else default
    if MAX_FRAMES_PER_CHAR <= 0:
        return client, None
    server = int(math.ceil(MAX_FRAMES_PER_CHAR * _spoken_len(text) + MAX_FRAMES_BASE))
    return max(1, min(client, server)), server


class _SilenceGuard:
    """Counts consecutive near-silent audio (80 ms windows at 24 kHz); may stop only once
    frames >= SILENCE_ARM_FPC * estimated spoken chars (after the text should have been spoken)."""

    WIN = 1920

    def __init__(self, est_chars: int, sample_rate: int = 24000):
        self.enabled = TRAILING_SILENCE_S > 0
        self.need = int(TRAILING_SILENCE_S * sample_rate)
        self.arm_frames = SILENCE_ARM_FPC * est_chars
        self.run = 0

    def feed(self, audio: np.ndarray, n_frames: int) -> bool:
        if not self.enabled or audio is None or len(audio) == 0:
            return False
        for i in range(0, len(audio), self.WIN):
            w = audio[i:i + self.WIN]
            if float(np.sqrt(np.mean(w * w))) < SILENCE_RMS:
                self.run += len(w)
            else:
                self.run = 0
        return n_frames >= self.arm_frames and self.run >= self.need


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
        voices.append({"id": wav.stem, "path": f"/voices/{wav.name}",
                       "has_transcript": wav.with_suffix(".txt").is_file()})
    return voices


def _resolve_ref_audio(ref: str) -> tuple[str, Optional[str]]:
    """Return (local_path, temp_path_to_delete_or_None). Accepts /voices/*, an absolute path, a data URL."""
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
        for cand in (VOICES_DIR / Path(ref).name, (VOICES_DIR / Path(ref).stem).with_suffix(".wav")):
            if cand.is_file():
                return str(cand), None
        raise HTTPException(404, f"voice file not found: {ref}")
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
        return "voice_clone" if req.ref_audio else "voice_design"
    if mid.startswith("qwen3-tts-custom") or mid == "custom":
        return "custom_voice"
    return "voice_clone" if req.ref_audio else "voice_design"


def _design_text(req: SpeechRequest) -> str:
    for v in (req.instructions, req.instruct, req.prompt):
        if v and str(v).strip():
            return str(v).strip()
    return ""


def _touch(stats: dict):
    stats["last_progress"] = time.time()


# --------------------------------------------------------------------------- engine
_DONE = object()
_req_ids = itertools.count(1)


class Job:
    def __init__(self, req_id: int, mode: str, prio: int, make_iter, cancel: threading.Event, stats: dict):
        self.id, self.mode, self.prio, self.make_iter = req_id, mode, prio, make_iter
        self.cancel, self.stats = cancel, stats
        self.out: queue.Queue = queue.Queue()
        self.t_submit = time.perf_counter()


class Engine(threading.Thread):
    """Owns the models. Every MLX call (load, warm-up, generation) happens in this thread, so no two
    generations ever touch the GPU from different threads. Jobs wait in a heap ordered by priority
    (0 = live, 1 = batch) and arrival. With --lock global one job runs at a time; with --lock per-model
    one job per model runs and the running jobs take turns, one chunk each."""

    def __init__(self, args):
        super().__init__(daemon=True, name="mlx-engine")
        self.args = args
        self.cv = threading.Condition()
        self.heap: list = []
        self.seq = itertools.count()
        self.active: dict = {}       # slot key -> (job, iterator)
        self.models: dict = {}       # mode -> model
        self.names: dict = {}
        self.ref_cache: dict = {}    # (path, mtime, size) -> reference audio array
        self.ready = threading.Event()
        self.error: Optional[BaseException] = None

    # ---- called from request threads
    def submit(self, job: Job):
        with self.cv:
            heapq.heappush(self.heap, (job.prio, next(self.seq), job))
            self.cv.notify()

    def snapshot(self) -> tuple[list, int]:
        with self.cv:
            return [j.stats for j, _ in self.active.values()], len(self.heap)

    # ---- engine thread
    def run(self):
        try:
            self._load()
            if not self.args.no_warmup:
                self._warmup()
        except BaseException as e:  # noqa: BLE001
            self.error = e
            self.ready.set()
            return
        self.ready.set()
        try:
            while True:
                with self.cv:
                    while not self.heap and not self.active:
                        self.cv.wait()
                    self._admit()
                    keys = list(self.active)
                for key in keys:
                    self._step(key)
        except BaseException as e:  # noqa: BLE001
            # Without this thread no request can ever be served, while /health would go on answering.
            # Fail every request in hand and exit, so the fault is seen and a service manager restarts.
            logger.critical("engine thread died: %r; exiting", e, exc_info=True)
            with self.cv:
                jobs = [j for j, _ in self.active.values()] + [item[2] for item in self.heap]
            for job in jobs:
                job.out.put(RuntimeError("TTS engine stopped"))
                job.out.put(_DONE)
            threading.Timer(1.0, lambda: os._exit(70)).start()

    def _key(self, mode: str) -> str:
        return mode if LOCK_MODE == "per-model" else "gpu"

    def _admit(self):
        """Start waiting jobs, best priority first, while their slot is free. Called with cv held."""
        if any(item[2].cancel.is_set() for item in self.heap):
            keep = []
            for item in self.heap:
                if item[2].cancel.is_set():
                    item[2].stats["cancelled"] = True
                    item[2].out.put(_DONE)
                else:
                    keep.append(item)
            self.heap = keep
            heapq.heapify(self.heap)
        waiting = []
        while self.heap:
            if LOCK_MODE != "per-model" and self.active:
                break
            item = heapq.heappop(self.heap)
            job = item[2]
            if job.cancel.is_set():
                job.stats["cancelled"] = True
                job.out.put(_DONE)
                continue
            key = self._key(job.mode)
            if key in self.active:
                waiting.append(item)
                continue
            job.stats["queue_ms"] = round((time.perf_counter() - job.t_submit) * 1000, 1)
            job.stats["started"] = time.time()
            _touch(job.stats)
            self.active[key] = (job, job.make_iter(self))
        for item in waiting:
            heapq.heappush(self.heap, item)

    def _step(self, key: str):
        job, it = self.active[key]
        done = False
        try:
            if job.cancel.is_set():
                job.stats["cancelled"] = True
                done = True
            else:
                job.out.put(next(it))
        except StopIteration:
            done = True
        except Exception as exc:  # noqa: BLE001
            job.out.put(exc)
            done = True
        if done:
            with contextlib.suppress(Exception):
                it.close()
            with self.cv:
                self.active.pop(key, None)
            job.out.put(_DONE)

    def _load(self):
        import importlib.metadata as md

        import mlx.core as mx
        from mlx_audio.tts.utils import load_model
        self.mx = mx
        for pkg in ("mlx", "mlx-audio"):
            VERSIONS[pkg] = md.version(pkg)
        for mode, path, want in (("voice_design", self.args.design_model, "voice_design"),
                                 ("voice_clone", self.args.clone_model, "base")):
            if not path or not Path(path).exists():
                logger.warning("%s path missing: %s", mode, path)
                continue
            t = time.perf_counter()
            m = load_model(path)
            kind = getattr(m.config, "tts_model_type", "base")
            if kind != want:
                raise SystemExit(f"{path} is a '{kind}' model; {mode} needs a '{want}' model")
            self.models[mode] = m
            self.names[mode] = Path(path).name
            LANGUAGES.update(k.lower() for k in (getattr(m.config.talker_config, "codec_language_id", None) or {}))
            logger.info("loaded %s %s in %.1fs", mode, path, time.perf_counter() - t)
        if not self.models:
            raise SystemExit("No TTS models loaded")

    def _warmup(self):
        """One short take per model (twice: the first one builds the GPU kernels), and the reference
        clip of every library voice with a transcript encoded once, so its first real use is fast."""
        if "voice_design" in self.models:
            t = time.perf_counter()
            for _ in range(2):
                for _c in self.generate("voice_design", "Warm up.", 40, 0, {},
                                        dict(instruct="A calm neutral voice.", lang_code="english", **DESIGN_SAMPLING)):
                    pass
            logger.info("warmup design done in %.1fs", time.perf_counter() - t)
        if "voice_clone" in self.models:
            t = time.perf_counter()
            n = 0
            for v in _list_voice_library():
                if not v["has_transcript"]:
                    continue
                wav = VOICES_DIR / f"{v['id']}.wav"
                ref_text = wav.with_suffix(".txt").read_text(encoding="utf-8", errors="replace").strip()
                try:
                    for _ in range(2 if n == 0 else 1):
                        for _c in self.generate("voice_clone", "Warm up.", 8 if n else 40, 0, {},
                                                dict(ref_path=str(wav), ref_text=ref_text, lang_code="english",
                                                     temperature=0.5, top_k=20, top_p=0.9)):
                            pass
                    n += 1
                except Exception as e:  # noqa: BLE001
                    logger.warning("pre-encode voice %s failed: %s", v["id"], e)
            logger.info("warmup clone done in %.1fs (pre-encoded %d voices)", time.perf_counter() - t, n)

    def _ref_audio(self, path: str):
        """Reference clip as an array at the model's sample rate, read once per file version."""
        from mlx_audio.utils import load_audio
        st = os.stat(path)
        key = (path, st.st_mtime_ns, st.st_size)
        arr = self.ref_cache.get(key)
        if arr is None:
            arr = load_audio(path, sample_rate=SAMPLE_RATE)
            self.mx.eval(arr)
            if len(self.ref_cache) > 256:
                self.ref_cache.clear()
            self.ref_cache[key] = arr
        return arr

    def generate(self, mode: str, text: str, max_frames: int, est: int, stats: dict, kw: dict):
        """Yield float32 audio chunks of one request. Runs in the engine thread only."""
        model = self.models[mode]
        kw = dict(kw)
        ref_path = kw.pop("ref_path", None)
        temp_file = kw.pop("temp_file", None)
        t0 = time.perf_counter()
        sil = _SilenceGuard(est)
        frames = 0
        gen = None
        try:
            if ref_path is not None:
                kw["ref_audio"] = self._ref_audio(ref_path) if temp_file is None else ref_path
                icl = getattr(model, "_icl_cache", None)   # the engine's cache of encoded reference clips
                if isinstance(icl, dict) and len(icl) > 256:
                    icl.clear()
            # The engine has no minimum length: now and then the model ends before its first frame.
            # Such a take is empty, so it is asked for again (server.py sets min_new_tokens=2 instead).
            for attempt in range(3):
                # split_pattern="": the whole text is one take under one frame cap. By default the engine
                # splits a clone without a transcript at line breaks and gives each line its own cap.
                gen = model.generate(text=text, stream=True, streaming_interval=(CHUNK_SIZE + 0.5) / FRAME_RATE,
                                     max_tokens=max_frames, verbose=False, split_pattern="", **kw)
                for r in gen:
                    audio = np.array(r.audio.astype(self.mx.float32)).reshape(-1)
                    frames += int(r.token_count)
                    if "ttfa_ms" not in stats:
                        stats["ttfa_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                    stats["frames"] = frames
                    stats["samples"] = stats.get("samples", 0) + len(audio)
                    _touch(stats)
                    if sil.feed(audio, frames):
                        stats["stop"] = "trailing_silence"
                        yield audio
                        return
                    yield audio
                if frames > 0:
                    break
                stats["empty_takes"] = attempt + 1
            stats.setdefault("stop", "max_frames" if frames >= max_frames else "eos")
        finally:
            if gen is not None:
                gen.close()
            self.mx.clear_cache()


engine: Optional[Engine] = None


async def _run_stream(job: Job) -> AsyncGenerator[np.ndarray, None]:
    """Hand the job to the engine and relay its chunks."""
    engine.submit(job)
    loop = asyncio.get_running_loop()
    while True:
        item = await loop.run_in_executor(None, job.out.get)
        if item is _DONE:
            break
        if isinstance(item, Exception):
            raise item
        yield item


# --------------------------------------------------------------------------- endpoints
@app.get("/health")
async def health():
    now = time.time()
    active, queued = engine.snapshot() if engine else ([], 0)
    wedged = any(now - s.get("last_progress", now) > 45 for s in active)
    return {
        "status": "ok" if READY and not wedged else ("wedged" if wedged else "starting"),
        "ready": READY,
        "backend": "mlx-audio",
        "versions": VERSIONS,
        "streaming": True,
        "chunk_size": CHUNK_SIZE,
        "chunk_schedule": [CHUNK_SIZE],
        "sample_rate": SAMPLE_RATE,
        "design_loaded": bool(engine and "voice_design" in engine.models),
        "clone_loaded": bool(engine and "voice_clone" in engine.models),
        "custom_loaded": False,
        "models": dict(engine.names) if engine else {},
        "voices_dir": str(VOICES_DIR),
        "voice_count": len(_list_voice_library()),
        "busy": len(active),
        "queued": queued,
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
    if engine and "voice_design" in engine.models:
        data.append({"id": "qwen3-tts", "object": "model", "owned_by": "aeon"})
    if engine and "voice_clone" in engine.models:
        data.append({"id": "qwen3-tts-clone", "object": "model", "owned_by": "aeon"})
    return {"object": "list", "data": data}


@app.get("/v1/audio/voices")
async def voices():
    return {"object": "list", "data": _list_voice_library()}


def _clone_kwargs(req: SpeechRequest) -> dict:
    """Reference clip, transcript and sampling for a cloned voice. Raises 4xx before any audio is sent."""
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
    path, temp_file = _resolve_ref_audio(ref)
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
    if not do_sample:
        temp = 0.0  # the engine decodes greedily at temperature 0
    # without a transcript (or with xvec_only) the engine clones from the speaker embedding alone
    use_text = bool(ref_text) and not req.xvec_only
    logger.info("voice_clone path=%s temp=%s top_k=%s top_p=%s transcript=%s chars=%s",
                path, temp, top_k, top_p, use_text, len(req.input or ""))
    return dict(ref_path=path, temp_file=temp_file, ref_text=ref_text if use_text else None,
                temperature=temp, top_k=top_k, top_p=top_p)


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
    language = ((req.language or LANGUAGE_DEFAULT).strip() or LANGUAGE_DEFAULT).lower()
    if language != "auto" and LANGUAGES and language not in LANGUAGES:
        raise HTTPException(400, f"language '{language}' is not supported; use auto or one of {sorted(LANGUAGES)}")
    if mode == "voice_design":
        if "voice_design" not in engine.models:
            raise HTTPException(503, "VoiceDesign model not loaded")
        # VoiceDesign sampling is fixed, as in server.py; request values are ignored
        kw = dict(instruct=_design_text(req) or f"Speak naturally as voice '{req.voice}'.", **DESIGN_SAMPLING)
    elif mode == "voice_clone":
        if "voice_clone" not in engine.models:
            raise HTTPException(503, "Base/clone model not loaded")
        kw = _clone_kwargs(req)
    else:
        raise HTTPException(503, "CustomVoice model not loaded")
    kw["lang_code"] = language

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
    job = Job(req_id, mode, prio, lambda eng: eng.generate(mode, req.input, eff_max, est_chars, stats, kw),
              cancel, stats)

    def finish():
        wall = time.perf_counter() - t_req
        audio_s = stats.get("samples", 0) / SAMPLE_RATE
        stop = stats.get("stop", "cancel" if stats.get("cancelled") else "eos")
        logger.info("done id=%s mode=%s voice=%s chars=%s prio=%s queue_ms=%s ttfa_ms=%s frames=%s audio_s=%.2f "
                    "wall_s=%.2f rtf=%.2f cancelled=%s max_frames=%s stop=%s est=%s",
                    req_id, mode, req.voice, len(req.input), prio, stats.get("queue_ms"), stats.get("ttfa_ms"),
                    stats.get("frames"), audio_s, wall, (audio_s / wall) if wall > 0 else 0,
                    stats.get("cancelled", False), eff_max, stop, est_chars)
        if stop == "max_frames":
            by_server = server_cap is not None and (client_max is None or server_cap < client_max)
            if by_server:
                _guard_counts["cap"] += 1
            logger.warning("runaway cap fired id=%s mode=%s voice=%s chars=%s est=%s frames=%s audio_s=%.2f cap=%s "
                           "(server=%s client=%s; limit set by %s)", req_id, mode, req.voice, len(req.input),
                           est_chars, stats.get("frames"), audio_s, eff_max, server_cap, client_max,
                           "server" if by_server else "client")
        elif stop == "trailing_silence":
            _guard_counts["silence"] += 1
            logger.warning("trailing-silence stop id=%s mode=%s voice=%s chars=%s est=%s frames=%s audio_s=%.2f "
                           "(>= %.2fs near-silent, armed at %.1f frames)", req_id, mode, req.voice, len(req.input),
                           est_chars, stats.get("frames"), audio_s, TRAILING_SILENCE_S, SILENCE_ARM_FPC * est_chars)
        temp_file = kw.get("temp_file")  # a reference clip sent inline with the request
        if temp_file and os.path.isfile(temp_file):
            with contextlib.suppress(OSError):
                os.unlink(temp_file)

    if fmt == "flac":
        import soundfile as sf
        parts = []
        try:
            async for chunk in _run_stream(job):
                parts.append(chunk)
        finally:
            cancel.set()
            finish()
        pcm = np.concatenate(parts) if parts else np.zeros(1, dtype=np.float32)
        buf = io.BytesIO()
        sf.write(buf, np.clip(pcm, -1, 1), SAMPLE_RATE, format="FLAC", subtype="PCM_16")
        return Response(content=buf.getvalue(), media_type="audio/flac")

    async def audio_stream():
        try:
            if fmt == "wav":
                yield _wav_header(SAMPLE_RATE)
            async for chunk in _run_stream(job):
                yield _to_pcm16(chunk)
        except Exception:
            logger.exception("TTS stream failed id=%s mode=%s", req_id, mode)
            raise
        finally:
            # runs on normal completion AND when the client disconnects (barge-in frees the GPU)
            cancel.set()
            finish()

    return StreamingResponse(audio_stream(), media_type="audio/wav" if fmt == "wav" else "audio/pcm")


# --------------------------------------------------------------------------- startup
def main():
    global engine, CHUNK_SIZE, SAMPLE_RATE, VOICES_DIR, LANGUAGE_DEFAULT, READY, LOCK_MODE, LIVE_MAX_CHARS
    global MAX_FRAMES_PER_CHAR, MAX_FRAMES_BASE, TRAILING_SILENCE_S, SILENCE_RMS, SILENCE_ARM_FPC

    env = os.environ
    p = argparse.ArgumentParser(description="Qwen3-TTS design+clone server on MLX (Apple silicon)")
    p.add_argument("--host", default="127.0.0.1", help="bind address; the server has no authentication")
    p.add_argument("--port", type=int, default=8002)
    p.add_argument("--chunk-size", type=int, default=int(env.get("QWEN_TTS_CHUNK_SIZE", "4")),
                   help="codec frames (80 ms each) per streamed chunk")
    p.add_argument("--voices-dir", default=env.get("QWEN_TTS_VOICES_DIR", "voices"))
    p.add_argument("--language", default=env.get("QWEN_TTS_LANGUAGE", "English"))
    p.add_argument("--design-model", default=env.get("QWEN_TTS_DESIGN_MODEL",
                                                     "models/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit"))
    p.add_argument("--clone-model", default=env.get("QWEN_TTS_CLONE_MODEL",
                                                    "models/Qwen3-TTS-12Hz-1.7B-Base-8bit"))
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
    args = p.parse_args()

    if args.chunk_size < 1:
        raise SystemExit("--chunk-size must be >= 1")
    CHUNK_SIZE = args.chunk_size
    VOICES_DIR = Path(args.voices_dir)
    LANGUAGE_DEFAULT = args.language
    LOCK_MODE = args.lock
    LIVE_MAX_CHARS = args.live_max_chars
    MAX_FRAMES_PER_CHAR = args.max_frames_per_char
    MAX_FRAMES_BASE = args.max_frames_base
    TRAILING_SILENCE_S = args.trailing_silence_s
    SILENCE_RMS = args.silence_rms
    SILENCE_ARM_FPC = args.silence_arm_fpc
    VOICES_DIR.mkdir(parents=True, exist_ok=True)

    t = time.perf_counter()
    engine = Engine(args)
    engine.start()
    engine.ready.wait()
    if engine.error is not None:
        if isinstance(engine.error, SystemExit):
            raise engine.error
        raise SystemExit(f"start failed: {engine.error!r}")
    for m in engine.models.values():
        SAMPLE_RATE = int(getattr(m, "sample_rate", None) or 24000)
        break
    READY = True
    mx = engine.mx
    logger.info("memory: active %.2f GiB, peak %.2f GiB", mx.get_active_memory() / 2**30,
                mx.get_peak_memory() / 2**30)
    logger.info("Ready qwen3-tts on MLX (mlx %s, mlx-audio %s) on %s:%s in %.1fs chunk=%s lock=%s design=%s "
                "clone=%s voices=%s runaway_guard=(%.2f*est_spoken_chars+%g, silence %.2fs rms<%g after %.2f f/est-char)",
                VERSIONS.get("mlx"), VERSIONS.get("mlx-audio"), args.host, args.port, time.perf_counter() - t,
                CHUNK_SIZE, LOCK_MODE, engine.names.get("voice_design"), engine.names.get("voice_clone"),
                len(_list_voice_library()), MAX_FRAMES_PER_CHAR, MAX_FRAMES_BASE, TRAILING_SILENCE_S, SILENCE_RMS,
                SILENCE_ARM_FPC)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", timeout_keep_alive=30)


if __name__ == "__main__":
    main()
