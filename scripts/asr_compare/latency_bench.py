"""Latency by audio length and under concurrency, following the 2026-11-03 STT calibration:
buckets of 0.25, 1, 2, 5, 10 and 30 s (speech crops and silence), sequential after warm-up,
then closed-loop concurrency on a 10 s clip. Speech is one long real recording, cropped.

    python latency_bench.py nemotron|cohere-vllm --source LONG.wav --out OUT.json [--url ...]
    python latency_bench.py cohere-hf --source LONG.wav --out OUT.json   (sequential only)
"""

import argparse
import concurrent.futures
import io
import json
import statistics
import time

import numpy as np
import run_asr
import soundfile as sf

BUCKETS = (0.25, 1, 2, 5, 10, 30)


def wav_bytes(audio: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, audio, 16000, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def summary(values: list[float]) -> dict:
    values = sorted(values)
    return {
        "n": len(values),
        "p50_ms": round(1000 * statistics.median(values), 1),
        "p95_ms": round(1000 * values[min(len(values) - 1, int(0.95 * len(values)))], 1),
        "mean_ms": round(1000 * statistics.fmean(values), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=["nemotron", "cohere-hf", "cohere-vllm"])
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="CohereLabs/cohere-transcribe-2.0")
    parser.add_argument("--served-name", default="cohere")
    parser.add_argument("--transcript-mode", default="verbatim")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--concurrency", type=int, nargs="*", default=[1, 4, 8, 16, 32])
    args = parser.parse_args()
    transcribe = {
        "nemotron": run_asr.nemotron_backend,
        "cohere-hf": run_asr.cohere_hf_backend,
        "cohere-vllm": run_asr.cohere_vllm_backend,
    }[args.backend](args)
    speech, sr = sf.read(args.source, dtype="float32")
    assert sr == 16000 and speech.ndim == 1
    while len(speech) < 40 * 16000:
        speech = np.concatenate([speech, speech])
    rng = np.random.default_rng(144)

    def crop(seconds: float) -> bytes:
        start = int(rng.integers(0, len(speech) - int(seconds * 16000)))
        return wav_bytes(speech[start : start + int(seconds * 16000)])

    for seconds in (1, 5, 10, 30, 2, 0.25, 1, 5):  # warm-up, excluded
        transcribe(crop(seconds), "en")
    report: dict = {"backend": args.backend, "sequential": {}, "silence": {}, "concurrency": {}}
    for seconds in BUCKETS:
        times = [transcribe(crop(seconds), "en")["latency_s"] for _ in range(args.repeats)]
        report["sequential"][str(seconds)] = summary(times)
        silent = wav_bytes(np.zeros(int(seconds * 16000), dtype=np.float32))
        report["silence"][str(seconds)] = summary([transcribe(silent, "en")["latency_s"] for _ in range(5)])
        print(seconds, report["sequential"][str(seconds)], flush=True)
    if args.backend != "cohere-hf":
        for level in args.concurrency:
            for seconds in (2, 10):
                clips = [crop(seconds) for _ in range(max(40, level * 6))]
                started = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(level) as pool:
                    times = [r["latency_s"] for r in pool.map(lambda clip: transcribe(clip, "en"), clips)]
                wall = time.perf_counter() - started
                report["concurrency"][f"c{level}_{seconds}s"] = {
                    **summary(times),
                    "req_per_s": round(len(clips) / wall, 2),
                    "audio_s_per_s": round(len(clips) * seconds / wall, 1),
                }
                print(level, seconds, report["concurrency"][f"c{level}_{seconds}s"], flush=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
