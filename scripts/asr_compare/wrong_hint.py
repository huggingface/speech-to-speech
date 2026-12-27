"""What each model does when the given language is not the spoken one.

Every ordered pair of spoken and given language, on Common Voice clips. Reports the error
rate against the true transcript and the language of the output text.

    python wrong_hint.py cohere|nemotron --root testset --manifest testset/auto_manifest.jsonl --cache CACHE --out OUT.json
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import auto_sessions
import score

LANGS = ("en", "de", "fr", "es", "it", "pt", "zh", "ja", "ko")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=["cohere", "nemotron"])
    parser.add_argument("--root", required=True)
    parser.add_argument("--manifest", nargs="+", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--cohere-url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--nemotron-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--clips", type=int, default=30, help="per spoken language, half short and half long")
    parser.add_argument("--out", required=True)
    parser.add_argument("--loop-guard", action="store_true")
    args = parser.parse_args()
    rows = [json.loads(line) for m in args.manifest for line in Path(m).read_text().splitlines() if line.strip()]
    rng = random.Random(8726)
    transcribe, detect = auto_sessions.Transcriber(args), auto_sessions.load_detector()
    report: dict = {"backend": args.backend, "pairs": {}}
    totals = {"right": defaultdict(list), "wrong": defaultdict(list)}
    outcome: dict[str, Counter] = {"short": Counter(), "long": Counter()}
    for spoken in LANGS:
        clips = []
        for bucket in ("cv_short", "cv_long"):
            pool = [r for r in rows if r["lang"] == spoken and r["subset"] == bucket]
            clips += [(bucket[3:], r) for r in rng.sample(pool, min(args.clips // 2, len(pool)))]
        for given in LANGS:
            pairs = [(row["ref"], transcribe(args.backend, row, given)) for _, row in clips]
            rate = score.error_rate(pairs, spoken)
            report["pairs"][f"{spoken}>{given}"] = None if rate is None else round(rate, 1)
            totals["right" if given == spoken else "wrong"][spoken].append(rate)
            if given == spoken:
                continue
            for (length, _), (_, text) in zip(clips, pairs):
                seen = detect(text)
                if not score.normalize(text, spoken):
                    outcome[length]["empty"] += 1
                elif seen == spoken:
                    outcome[length]["spoken language"] += 1
                elif seen == given:
                    outcome[length]["given language"] += 1
                elif seen is None:
                    outcome[length]["too short to tell"] += 1
                else:
                    outcome[length]["another language"] += 1
        print(spoken, {k: v for k, v in report["pairs"].items() if k.startswith(spoken)}, flush=True)
    report["by_spoken"] = {
        lang: {
            "right_hint": round(totals["right"][lang][0], 1),
            "wrong_hint_mean": round(sum(totals["wrong"][lang]) / len(totals["wrong"][lang]), 1),
        }
        for lang in LANGS
    }
    report["output_language_with_wrong_hint"] = {k: dict(v) for k, v in outcome.items()}
    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report["by_spoken"]))
    print(json.dumps(report["output_language_with_wrong_hint"]))


if __name__ == "__main__":
    main()
