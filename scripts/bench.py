#!/usr/bin/env python3
"""Speed benchmark for a running server. Standard library only.

    python3 scripts/bench.py [base-url] [--runs 10] [--voice ID] [--json FILE]

    base-url   default http://127.0.0.1:8002
    --runs     measured requests per case (default 10); one unmeasured request per case comes first
    --voice    library voice for the clone cases (default: the first one that has a transcript)
    --json     also write every single result to this file

It speaks a short, a medium and a long line with a designed voice and, when the library has a voice
with a transcript, with a cloned voice, each as streamed PCM, and reports per case the median and
the range of

    first audio   time from sending the request to the first audio byte
    speed         seconds of audio produced per second of wall time, from send to the last byte
                  (above 1.0 the server speaks faster than the audio plays)

Then a designed and a cloned voice are requested at the same moment. With QWEN_TTS_LOCK=per-model
they generate side by side; with QWEN_TTS_LOCK=global the second one waits for the first.

Run it on the server's own host, or the network is part of what you measure."""
import argparse
import json
import statistics
import threading
import time
import urllib.request

TEXTS = {
    "short": "Sure, I can do that.",
    "medium": ("The weather looks clear this afternoon, so we could take a walk along the river before dinner "
               "if you like."),
    "long": ("I spent the morning reading about the history of the telescope, and it is remarkable how a few pieces "
             "of polished glass changed what people believed about their place in the universe. Galileo saw moons "
             "circling Jupiter, and suddenly the old picture of everything turning around the earth began to crack. "
             "Curiosity, patience, and good tools can still do that today."),
}
DESIGN = "A warm, calm adult voice with clear pronunciation."


def get(base, path):
    with urllib.request.urlopen(base + path, timeout=10) as r:
        return json.load(r)


def speak(base, body, rate):
    """One streamed request. Returns first-audio seconds, wall seconds and seconds of audio."""
    req = urllib.request.Request(base + "/v1/audio/speech", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    n, first = 0, None
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        while True:
            chunk = r.read1(65536)
            if not chunk:
                break
            if first is None:
                first = time.perf_counter() - t0
            n += len(chunk)
    wall = time.perf_counter() - t0
    audio = n / (2 * rate)
    return {"first_s": first, "wall_s": wall, "audio_s": audio, "speed": audio / wall if wall else 0.0}


def body_for(kind, text, voice):
    body = {"input": text, "response_format": "pcm", "stream": True}
    if kind == "designed":
        body.update(model="qwen3-tts", instructions=DESIGN)
    else:
        body.update(model="qwen3-tts-clone", voice=voice)
    return body


def plausible(text, audio_s):
    """A take far shorter or longer than the text can be is a cut-off or a runaway, not a speed result."""
    words = len(text.split())
    return 0.15 * words + 0.2 <= audio_s <= 0.85 * words + 2.5


def spread(values, scale=1.0, digits=0):
    values = [v * scale for v in values]
    f = "%%.%df" % digits
    return (f + " (" + f + " to " + f + ")") % (statistics.median(values), min(values), max(values))


def main():
    ap = argparse.ArgumentParser(description="Speed benchmark for a running qwen3-tts-server.")
    ap.add_argument("base", nargs="?", default="http://127.0.0.1:8002")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--voice", default="")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    base = args.base.rstrip("/")

    health = get(base, "/health")
    rate = int(health.get("sample_rate", 24000))
    models = [m["id"] for m in get(base, "/v1/models")["data"]]
    voice = args.voice
    if not voice and "qwen3-tts-clone" in models:
        with_text = [v["id"] for v in get(base, "/v1/audio/voices")["data"] if v["has_transcript"]]
        voice = with_text[0] if with_text else ""
    kinds = (["designed"] if "qwen3-tts" in models else []) + (["cloned"] if voice else [])
    print(f"server: schedule={health.get('chunk_schedule')} lock={health.get('lock_mode')} "
          f"sample rate {rate}; {args.runs} runs per case; voices: {', '.join(kinds)}")

    results = {"health": {k: health.get(k) for k in ("chunk_schedule", "lock_mode", "sample_rate")},
               "runs": args.runs, "cases": {}, "together": {}}
    print(f"\n{'case':<18}{'audio s':>9}   {'first audio ms':<22}{'speed x realtime':<22}odd takes")
    for kind in kinds:
        for length, text in TEXTS.items():
            speak(base, body_for(kind, text, voice), rate)  # not measured
            takes = [speak(base, body_for(kind, text, voice), rate) for _ in range(args.runs)]
            good = [t for t in takes if plausible(text, t["audio_s"])] or takes
            results["cases"][f"{kind} {length}"] = takes
            print(f"{kind + ' ' + length:<18}{statistics.median(t['audio_s'] for t in good):>9.1f}   "
                  f"{spread([t['first_s'] for t in good], 1000):<22}"
                  f"{spread([t['speed'] for t in good], 1, 2):<22}{len(takes) - len(good)}")

    if len(kinds) == 2:
        print("\na designed and a cloned voice requested at the same moment (the long line):")
        rounds = []
        for _ in range(max(3, args.runs // 2)):
            out = {}

            def run(kind):
                out[kind] = speak(base, body_for(kind, TEXTS["long"], voice), rate)

            threads = [threading.Thread(target=run, args=(k,)) for k in kinds]
            t0 = time.perf_counter()
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            out["both"] = sum(out[k]["audio_s"] for k in kinds) / (time.perf_counter() - t0)
            rounds.append(out)
        results["together"] = rounds
        for kind in kinds:
            print(f"  {kind:<10} first audio ms {spread([r[kind]['first_s'] for r in rounds], 1000):<22} "
                  f"speed {spread([r[kind]['speed'] for r in rounds], 1, 2)}")
        print(f"  both       seconds of audio per second of wall time: {spread([r['both'] for r in rounds], 1, 2)}")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)
        print(f"\nevery result written to {args.json}")


if __name__ == "__main__":
    main()
