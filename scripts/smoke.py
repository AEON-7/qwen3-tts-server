#!/usr/bin/env python3
"""Smoke test for a running server. Standard library only.

    python3 scripts/smoke.py [base-url]        default http://127.0.0.1:8002

Checks /health, /v1/models and /v1/audio/voices, a designed voice as WAV, a designed voice as streamed
PCM (time to first audio and speed against realtime), a cloned voice from the library when there is
one, and two error replies. Exit code 1 when a check fails."""
import json
import sys
import time
import urllib.error
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8002").rstrip("/")
TEXT = "This is a short check of the speech server. It should start speaking almost at once."
DESIGN = "A warm, calm adult voice with clear pronunciation."
failed = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}")
    if not ok:
        failed.append(name)


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=10) as r:
        return json.load(r)


def speech(body, timeout=300):
    """POST /v1/audio/speech. Returns (status, body bytes, seconds to first audio byte, total seconds)."""
    req = urllib.request.Request(BASE + "/v1/audio/speech", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    skip = 44 if body.get("response_format", "wav") == "wav" else 0  # the WAV header is sent before any audio
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            buf, first = b"", None
            while True:
                chunk = r.read1(65536)
                if not chunk:
                    break
                buf += chunk
                if first is None and len(buf) > skip:
                    first = time.perf_counter() - t0
            return r.status, buf, first, time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        return e.code, e.read(), None, time.perf_counter() - t0


def timing(name, body, rate):
    status, buf, first, total = speech(body)
    skip = 44 if body.get("response_format", "wav") == "wav" else 0
    audio_s = max(0, len(buf) - skip) / (2 * rate)
    ok = status == 200 and audio_s > 0.5 and first is not None
    detail = f"HTTP {status}"
    if ok:
        detail = f"first audio {first * 1000:.0f} ms, {audio_s:.1f} s of audio in {total:.1f} s ({audio_s / total:.1f}x realtime)"
    check(name, ok, detail)
    return buf


health = get("/health")
rate = int(health.get("sample_rate", 24000))
check("health", bool(health.get("ready")) and health.get("backend") in ("faster-qwen3-tts", "mlx-audio"),
      f"status={health.get('status')} backend={health.get('backend')} schedule={health.get('chunk_schedule')} "
      f"lock={health.get('lock_mode')} "
      f"voices={health.get('voice_count')}")
models = [m["id"] for m in get("/v1/models")["data"]]
check("models", "qwen3-tts" in models or "qwen3-tts-clone" in models, ", ".join(models))
voices = get("/v1/audio/voices")["data"]
check("voice library", True, f"{len(voices)} voices, {sum(1 for v in voices if v['has_transcript'])} with a transcript")

if "qwen3-tts" in models:
    wav = timing("designed voice, WAV", {"model": "qwen3-tts", "input": TEXT, "instructions": DESIGN,
                                         "response_format": "wav"}, rate)
    check("WAV header", wav[:4] == b"RIFF" and wav[8:12] == b"WAVE")
    timing("designed voice, streamed PCM", {"model": "qwen3-tts", "input": TEXT, "instructions": DESIGN,
                                            "response_format": "pcm", "stream": True}, rate)
if "qwen3-tts-clone" in models:
    library = [v["id"] for v in voices if v["has_transcript"]]
    if library:
        timing("cloned voice, streamed PCM", {"model": "qwen3-tts-clone", "input": TEXT, "voice": library[0],
                                              "response_format": "pcm", "stream": True}, rate)
    else:
        print("skip cloned voice: the voice library has no voice with a transcript")
    status, _, _, _ = speech({"model": "qwen3-tts-clone", "input": TEXT, "voice": "no-such-voice-for-smoke-test"})
    check("unknown voice is refused", status == 404, f"HTTP {status}")
status, _, _, _ = speech({"input": TEXT, "response_format": "mp3"})
check("unsupported format is refused", status == 400, f"HTTP {status}")

print("FAILED: " + ", ".join(failed) if failed else "all checks passed")
sys.exit(1 if failed else 0)
