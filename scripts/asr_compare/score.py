"""Score run_asr.py outputs: WER (CER for ja/ko/zh), non-speech clips that produced words,
one-word retention, product-name recall and latency. Prints Markdown; no transcripts.

    python score.py RESULTS_DIR [--drop-filler-only]
"""

import argparse
import json
import re
import statistics
import unicodedata
from pathlib import Path

import jiwer

CER_LANGS = {"ja", "ko", "zh"}
NONSPEECH = {"nonspeech", "silence"}
ARABIC_MARKS = re.compile(r"[ً-ْـ]")


def normalize(text: str, lang: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = ARABIC_MARKS.sub("", text)
    # "don't" and "dont", "cat's" and "cats" are the same words; references vary in which they use.
    text = re.sub(r"(?<=\w)['\u2019](?=\w)", "", text)
    text = "".join(" " if unicodedata.category(ch)[0] in "PS" else ch for ch in text)
    text = re.sub(r"\s+", " ", text).strip()
    if lang in CER_LANGS:
        return text.replace(" ", "")
    # Spoken forms the two models write differently; applied to references and hypotheses alike.
    return re.sub(r"\bokay\b", "ok", text)


def error_rate(pairs: list[tuple[str, str]], lang: str) -> float | None:
    refs = [normalize(r, lang) for r, _ in pairs]
    hyps = [normalize(h, lang) for _, h in pairs]
    kept = [(r, h) for r, h in zip(refs, hyps) if r]
    if not kept:
        return None
    refs, hyps = zip(*kept)
    fn = jiwer.cer if lang in CER_LANGS else jiwer.wer
    return 100 * fn(list(refs), list(hyps))


def pct(n: int, d: int) -> str:
    return f"{n}/{d} ({100 * n / d:.0f}%)" if d else "-"


def quantile(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results")
    parser.add_argument(
        "--drop-filler-only", action="store_true", help="apply production STT_DROP_FILLER_ONLY to Nemotron"
    )
    args = parser.parse_args()
    runs = {}
    for path in sorted(Path(args.results).glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            if args.drop_filler_only and row.get("filler_only"):
                row["text"] = ""
        runs[path.stem] = rows
    names = list(runs)
    print("| Metric | " + " | ".join(names) + " |")
    print("|---|" + "---:|" * len(names))

    def line(label: str, fn) -> None:
        print(f"| {label} | " + " | ".join(fn(runs[n]) for n in names) + " |")

    subsets = sorted({row["subset"] for rows in runs.values() for row in rows})
    for subset in subsets:
        if subset in NONSPEECH:

            def words(rows, subset=subset):
                sel = [r for r in rows if r["subset"] == subset]
                return pct(sum(bool(normalize(r["text"], "en")) for r in sel), len(sel))

            line(f"{subset}: clips with any words", words)
            continue
        langs = sorted({row["lang"] for rows in runs.values() for row in rows if row["subset"] == subset})
        for lang in langs:

            def rate(rows, subset=subset, lang=lang):
                sel = [(r["ref"], r["text"]) for r in rows if r["subset"] == subset and r["lang"] == lang]
                value = error_rate(sel, lang)
                return "-" if value is None else f"{value:.1f} (n={len(sel)})"

            line(f"{subset} {lang}: {'CER' if lang in CER_LANGS else 'WER'} %", rate)

        def exact(rows, subset=subset):
            sel = [r for r in rows if r["subset"] == subset]
            return pct(sum(normalize(r["ref"], r["lang"]) == normalize(r["text"], r["lang"]) for r in sel), len(sel))

        def empty(rows, subset=subset):
            sel = [r for r in rows if r["subset"] == subset]
            return pct(sum(not normalize(r["text"], r["lang"]) for r in sel), len(sel))

        line(f"{subset}: exact after normalization", exact)
        line(f"{subset}: empty transcript for real speech", empty)
        if subset.startswith("names"):

            def recall(rows, subset=subset):
                hits = total = 0
                for r in rows:
                    if r["subset"] != subset:
                        continue
                    hyp = normalize(r["text"], "en")
                    for name in r.get("names", []):
                        total += 1
                        hits += normalize(name, "en") in hyp
                return pct(hits, total)

            line(f"{subset}: product names written correctly", recall)

    def latency(rows):
        values = [r["latency_s"] for r in rows if r.get("latency_s")]
        return f"{1000 * statistics.median(values):.0f} / {1000 * quantile(values, 0.95):.0f}" if values else "-"

    line("latency ms P50 / P95, all clips", latency)
    line("errors or truncated", lambda rows: pct(sum(r.get("finish") != "stop" for r in rows), len(rows)))


if __name__ == "__main__":
    main()
