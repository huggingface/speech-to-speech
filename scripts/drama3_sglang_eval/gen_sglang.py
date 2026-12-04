"""Generate the Drama 3 side of the voice-consistency comparison through an SGLang-Omni server.

Mirrors ~/drama3-compare/scripts/gen_drama3.py (plain PyTorch engine) so the two runs differ
only in the serving stack: same voices, references, sentences, takes, sampling
(temperature 1.0, top-p 0.9, top_k 4097) and token budget. No retries, trimming or guards.
SGLang-Omni refuses a request seed for Drama 3, so takes are not seeded.

Writes ROOT/audio/drama3/<voice>/s<i>_t<take>.wav (24 kHz) and ROOT/metrics/drama3_generation.jsonl.
Usage: python gen_sglang.py ROOT [--url http://127.0.0.1:18200] [--voices a,b] [--limit N]
"""

import argparse
import base64
import json
import math
import time
from pathlib import Path

import httpx
import librosa
import numpy as np
import soundfile as sf

TAKES = 2
SAMPLING = {"temperature": 1.0, "top_p": 0.9, "top_k": 4097}


def token_budget(text: str) -> int:
    units = sum(max(1, len(word) / 5) for word in text.split())
    seconds = max(18.0, 10.0 + 1.2 * units)
    return min(1200, math.ceil(seconds * 44100 / 2048))


def one_take(client, url, body):
    started = time.perf_counter()
    first = None
    chunks = []
    done = {}
    with client.stream("POST", f"{url}/v1/audio/speech", json=body) as response:
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.read()[:500]!r}")
        rate = int(response.headers.get("X-Sample-Rate", "44100"))
        for line in response.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            kind = event.get("type")
            if kind == "speech.audio.delta":
                if first is None:
                    first = time.perf_counter() - started
                chunks.append(np.frombuffer(base64.b64decode(event["audio"]), dtype="<i2"))
            elif kind == "speech.audio.done":
                done = event
            elif kind == "error" or "error" in event:
                raise RuntimeError(json.dumps(event)[:500])
    total = time.perf_counter() - started
    pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype="<i2")
    return pcm, rate, first, total, done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--url", default="http://127.0.0.1:18200")
    ap.add_argument("--voices", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-top-k", action="store_true", help="omit top_k (server default)")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    sentences = json.loads((root / "sentences.json").read_text())
    voices = sorted(p.name for p in (root / "refs").iterdir())
    if args.voices:
        voices = [v for v in voices if v in args.voices.split(",")]
    sampling = dict(SAMPLING)
    if args.no_top_k:
        sampling.pop("top_k")
    log_path = root / "metrics" / "drama3_generation.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new = 0
    with httpx.Client(timeout=httpx.Timeout(600.0)) as client:
        for take in range(1, TAKES + 1):
            for voice in voices:
                lang = voice.split("-")[0]
                ref_dir = root / "refs" / voice
                wav_b64 = base64.b64encode((ref_dir / "reference.wav").read_bytes()).decode("ascii")
                reference = {
                    "audio_path": f"data:audio/wav;base64,{wav_b64}",
                    "text": (ref_dir / "reference.txt").read_text(encoding="utf-8").strip(),
                }
                for si, text in enumerate(sentences[lang]):
                    out = root / "audio" / "drama3" / voice / f"s{si}_t{take}.wav"
                    if out.exists():
                        continue
                    out.parent.mkdir(parents=True, exist_ok=True)
                    body = {"input": text, "references": [reference], "max_new_tokens": token_budget(text),
                            "stream": True, "stream_format": "sse", "response_format": "pcm", **sampling}
                    rec = {"voice": voice, "sentence": si, "take": take, "max_new_tokens": body["max_new_tokens"]}
                    try:
                        pcm, rate, first, total, done = one_take(client, args.url, body)
                    except Exception as exc:  # recorded, not retried
                        rec["error"] = repr(exc)[:600]
                        with log_path.open("a") as f:
                            f.write(json.dumps(rec) + "\n")
                        print(json.dumps(rec), flush=True)
                        continue
                    audio = pcm.astype(np.float32) / 32768.0
                    audio24 = librosa.resample(audio, orig_sr=rate, target_sr=24000) if audio.size else audio
                    sf.write(out, np.clip(audio24, -1, 1), 24000, subtype="PCM_16")
                    dur = audio.size / rate
                    usage = done.get("usage") or {}
                    rec.update(finish_reason=done.get("finish_reason"), frames=usage.get("output_tokens"),
                               first_audio_s=round(first or 0, 3), total_s=round(total, 3),
                               audio_s=round(dur, 3), rtf=round(total / dur, 3) if dur else None,
                               sample_rate=rate)
                    with log_path.open("a") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(json.dumps(rec), flush=True)
                    new += 1
                    if args.limit and new >= args.limit:
                        return


if __name__ == "__main__":
    main()
