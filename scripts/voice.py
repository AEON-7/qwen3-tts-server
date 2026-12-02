#!/usr/bin/env python3
"""Hear a voice, and keep one. Standard library only.

    python3 scripts/voice.py list
    python3 scripts/voice.py audition --description "A calm adult narrator with a clear, even voice."
    python3 scripts/voice.py audition --voice narrator
    python3 scripts/voice.py lock narrator --description "A calm adult narrator with a clear, even voice."

    list       the voices in the server's library
    audition   speak one line and save it as a WAV file, with a described voice (--description) or a
               library voice (--voice)
    lock       make a described voice permanent: speak a reference passage once, save it as
               <voices-dir>/<id>.wav with its transcript <id>.txt, then use it as
               {"model": "qwen3-tts-clone", "voice": "<id>"}. The id: lower-case letters, digits, - or _,
               starting with a letter or digit, at most 48 characters.

    --base         server address, before the command (default http://127.0.0.1:8002)
    --text         the line to speak (audition) or the reference passage (lock)
    --out          where audition writes its file (default audition.wav)
    --voices-dir   the server's voices folder as this machine sees it (default ./voices)
    --force        lock: replace an existing voice of the same id

A described voice is made anew for every request, so its sound shifts a little from line to line.
A locked voice speaks from one fixed reference. Run lock on the server's own host, or give
--voices-dir a path that reaches the server's voices folder. The server reads a new voice on first
use; after a restart it is encoded at start, so its first line is as fast as any other.

lock refuses a take whose length does not fit the text (cut off, or run on past the end). It cannot
hear the take: listen to the file before you keep it."""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

AUDITION_TEXT = ("Hello. This is how I sound when I pick up a call, and this is a second sentence, "
                 "so you can hear my pace.")
LOCK_TEXT = ("This is the reference recording for my voice. I speak at an even pace, with clear consonants and "
             "open vowels, so that every sound can be heard. Some sentences rise at the end, do they not? "
             "Others settle, calm and low. I count a few numbers, seven, twelve and forty, I name a few places, "
             "Lisbon, Kyoto and Marrakesh, and then I stop.")


def get(base, path):
    try:
        with urllib.request.urlopen(base + path, timeout=10) as r:
            return json.load(r)
    except (urllib.error.URLError, OSError) as e:
        sys.exit(f"no answer from {base}{path}: {getattr(e, 'reason', e)}. Is the server up and ready? "
                 "(its port opens only after warm-up)")


def fits(text, seconds):
    """Whether a take's length fits its text. Normal speech here runs at 0.06 to 0.076 s per character;
    a take that ran to the server's cap is about 0.13 s per character plus 2.8 s."""
    n = len(text)
    return 0.045 * n <= seconds <= 0.10 * n + 1.0


def speak(base, body):
    """One request as raw PCM. Returns the samples, seconds to the first audio and the sample rate."""
    rate = int(get(base, "/health").get("sample_rate", 24000))
    req = urllib.request.Request(base + "/v1/audio/speech", data=json.dumps(dict(body, response_format="pcm")).encode(),
                                 headers={"Content-Type": "application/json"})
    chunks, first, t0 = [], None, time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            while True:
                chunk = r.read1(65536)
                if not chunk:
                    break
                if first is None:
                    first = time.perf_counter() - t0
                chunks.append(chunk)
    except urllib.error.HTTPError as e:
        sys.exit(f"the server answered {e.code}: {e.read().decode(errors='replace')[:300]}")
    return b"".join(chunks), first or 0.0, rate


def write_wav(path, pcm, rate):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)


def voice_body(args, text):
    if getattr(args, "voice", ""):
        if args.description:
            sys.exit("give --voice or --description, not both")
        return {"model": "qwen3-tts-clone", "voice": args.voice, "input": text}
    if not args.description:
        sys.exit("give --description \"...\" for a described voice" + (" or --voice ID for a library voice"
                                                                      if hasattr(args, "voice") else ""))
    return {"model": "qwen3-tts", "instructions": args.description, "input": text}


def cmd_list(args):
    data = get(args.base, "/v1/audio/voices")["data"]
    if not data:
        print("the library is empty")
    for v in data:
        print(f"{v['id']:<24}{'clip and transcript' if v['has_transcript'] else 'clip only: no transcript (.txt) beside it'}")


def cmd_audition(args):
    pcm, first, rate = speak(args.base, voice_body(args, args.text or AUDITION_TEXT))
    write_wav(args.out, pcm, rate)
    print(f"{args.out}: {len(pcm) / (2 * rate):.1f} s of audio, first audio after {first * 1000:.0f} ms")
    print("play it: pw-play FILE or aplay FILE (Linux), afplay FILE (macOS), start FILE (Windows)")


def cmd_lock(args):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", args.id):
        sys.exit("the id must be lower-case letters, digits, - or _, at most 48 characters")
    folder = Path(args.voices_dir)
    if not folder.is_dir():
        sys.exit(f"no such folder: {folder} (give --voices-dir the server's voices folder)")
    wav, txt = folder / f"{args.id}.wav", folder / f"{args.id}.txt"
    if (wav.exists() or txt.exists()) and not args.force:
        sys.exit(f"{wav} already exists; choose another id or add --force")
    text = " ".join((args.text or LOCK_TEXT).split())
    pcm, _, rate = speak(args.base, voice_body(args, text))
    seconds = len(pcm) / (2 * rate)
    if not fits(text, seconds):
        sys.exit(f"the take is {seconds:.1f} s long for {len(text)} characters, which does not fit the text "
                 "(cut off, or run on); nothing was written. Run it again.")
    if seconds < 8:
        print(f"note: the passage is only {seconds:.1f} s long; our own reference clips are 28 to 42 s")
    write_wav(wav, pcm, rate)
    txt.write_text(text + "\n", encoding="utf-8")
    print(f"wrote {wav} ({seconds:.1f} s) and {txt}")
    print("listen to it before you keep it. The server reads it on first use; restart the server when you can,")
    print("so the voice is encoded at start. Then use:")
    print(json.dumps({"model": "qwen3-tts-clone", "voice": args.id, "input": "..."}))


def main():
    ap = argparse.ArgumentParser(description="Hear a voice, and keep one.")
    ap.add_argument("--base", default="http://127.0.0.1:8002")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    a = sub.add_parser("audition")
    a.add_argument("--description", default="")
    a.add_argument("--voice", default="")
    a.add_argument("--text", default="")
    a.add_argument("--out", default="audition.wav")
    k = sub.add_parser("lock")
    k.add_argument("id")
    k.add_argument("--description", default="")
    k.add_argument("--text", default="")
    k.add_argument("--voices-dir", default="voices")
    k.add_argument("--force", action="store_true")
    args = ap.parse_args()
    args.base = args.base.rstrip("/")
    if args.base.endswith("/v1"):
        args.base = args.base[:-3]
    {"list": cmd_list, "audition": cmd_audition, "lock": cmd_lock}[args.cmd](args)


if __name__ == "__main__":
    main()
