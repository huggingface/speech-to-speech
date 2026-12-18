"""Simulate "auto" sessions: no language from the client, mostly short turns.

Arms (each replays the same seeded sessions; transcripts are cached per clip and language):
  cohere-auto        no language on any turn
  cohere-en          always "en" (a fixed fallback)
  cohere-oracle      the true language (what a client selector gives)
  cohere-lock-K      start in auto; the pipeline's text language detector reads each auto
                     transcript; after K agreeing confident turns the language is locked and
                     passed as the hint for the rest of the session (one request per turn)
  cohere-seeden-N    start with "en" as the hint; every turn is also transcribed in auto and the
                     hint moves after N consecutive confident turns of another language
  cohere-track-K-N   as lock-K, but every turn is also transcribed in auto and the lock moves
                     after N consecutive confident turns of another language (two requests)
  nemotron-auto      production today
  nemotron-oracle    production with a selected language

    python auto_sessions.py --root testset --manifest ... --cache cache.jsonl \
        --cohere-url http://127.0.0.1:8001/v1 --arms cohere-auto cohere-lock-1 ...
"""

import argparse
import importlib.util
import json
import random
import types
from collections import defaultdict
from pathlib import Path

import run_asr
import score

COHERE_LANGS = ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")
TURNS = 12
# Far above any speech rate (about 20 characters per second); only repetition loops exceed it.
LOOP_CHARS_PER_SECOND = 40
MIX = (("short", 0.6), ("medium", 0.25), ("long", 0.15))


def load_detector():
    path = run_asr.REPO_SRC / "pipeline" / "language_detection.py"
    spec = importlib.util.spec_from_file_location("language_detection", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    detector = module.warm_language_detector(COHERE_LANGS)
    return lambda text: module.detect_language_from_text(
        text, detector, minimum_confidence_gap=0.1, allow_short_cjk=True
    )


def build_sessions(rows: list[dict], per_language: int, switching: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    pools: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["subset"].startswith("cv_"):
            pools[row["lang"]][row["subset"][3:]].append(row)
        elif row["subset"] == "ami_short":
            pools["en-ami"]["short"].append(row)
            pools["en-ami"]["medium"].append(row)
        elif row["subset"] == "ami_long":
            pools["en-ami"]["long"].append(row)

    def turns(pool: str, count: int) -> list[dict]:
        buckets = rng.choices([b for b, _ in MIX], weights=[w for _, w in MIX], k=count)
        return [rng.choice(pools[pool][bucket]) for bucket in buckets]

    sessions = []
    for pool in sorted(pools):
        for index in range(per_language):
            sessions.append({"id": f"{pool}-{index}", "kind": pool, "turns": turns(pool, TURNS)})
    languages = [p for p in sorted(pools) if p in COHERE_LANGS]
    for index in range(switching):
        first, second = rng.sample(languages, 2)
        sessions.append(
            {"id": f"switch-{index}", "kind": "switch", "turns": turns(first, TURNS // 2) + turns(second, TURNS // 2)}
        )
    return sessions


class Transcriber:
    """Cached transcription of (backend, clip, language)."""

    def __init__(self, args):
        self.args, self.root, self.path = args, Path(args.root), Path(args.cache)
        self.cache: dict[tuple[str, str, str], str] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                item = json.loads(line)
                self.cache[(item["backend"], item["id"], item["lang"])] = item["text"]
        self.backends: dict[str, object] = {}
        self.requests = 0
        self.guarded: set[tuple[str, str, str]] = set()

    def __call__(self, backend: str, row: dict, language: str | None) -> str:
        key = (backend, row["id"], language or "auto")
        if key not in self.cache:
            if backend not in self.backends:
                namespace = types.SimpleNamespace(
                    url=self.args.cohere_url if backend == "cohere" else self.args.nemotron_url, served_name="cohere"
                )
                factory = run_asr.cohere_vllm_backend if backend == "cohere" else run_asr.nemotron_backend
                self.backends[backend] = factory(namespace)
            wav = (self.root / row["path"]).read_bytes()
            try:
                result = self.backends[backend](wav, language)
                text = "" if result.get("filler_only") else result["text"]
            except Exception:
                text = ""  # an unsupported language code is rejected by the server
            self.cache[key] = text
            self.requests += 1
            with self.path.open("a") as f:
                f.write(
                    json.dumps({"backend": backend, "id": row["id"], "lang": key[2], "text": text}, ensure_ascii=False)
                    + "\n"
                )
        text = self.cache[key]
        if self.args.loop_guard and len(text) > LOOP_CHARS_PER_SECOND * self.duration(row):
            self.guarded.add(key)
            return ""  # a runaway repetition; production would discard the turn
        return text

    def duration(self, row: dict) -> float:
        if "duration" not in row:
            import soundfile as sf

            row["duration"] = sf.info(str(self.root / row["path"])).duration
        return row["duration"]


def run_arm(arm: str, session: dict, transcribe: Transcriber, detect) -> list[tuple[dict, str, str | None]]:
    """Returns (turn, transcript, language used) for every turn."""
    out = []
    if arm in {"cohere-auto", "nemotron-auto"}:
        return [(t, transcribe(arm.split("-")[0], t, None), None) for t in session["turns"]]
    if arm == "cohere-en":
        return [(t, transcribe("cohere", t, "en"), "en") for t in session["turns"]]
    if arm in {"cohere-oracle", "nemotron-oracle"}:
        return [(t, transcribe(arm.split("-")[0], t, t["lang"]), t["lang"]) for t in session["turns"]]
    parts = arm.split("-")
    if parts[1] == "seeden":
        # Start on "en" instead of auto; an auto transcript of every turn can still move the lock.
        track, lock_after, switch_after, lock = True, 1, int(parts[2]), "en"
    else:
        track, lock_after = parts[1] == "track", int(parts[2])
        switch_after = int(parts[3]) if track else None
        lock = None
    candidate, streak = None, 0
    for turn in session["turns"]:
        auto_text = transcribe("cohere", turn, None) if (lock is None or track) else None
        text = auto_text if lock is None else transcribe("cohere", turn, lock)
        out.append((turn, text, lock))
        if auto_text is None:
            continue
        seen = detect(auto_text)
        if seen is None or seen == lock:
            candidate, streak = (None, 0) if seen == lock else (candidate, streak)
            continue
        candidate, streak = (seen, streak + 1) if seen == candidate else (seen, 1)
        if streak >= (lock_after if lock is None else switch_after):
            lock, candidate, streak = seen, None, 0
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--manifest", nargs="+", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--cohere-url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--nemotron-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--sessions-per-language", type=int, default=60)
    parser.add_argument("--switching-sessions", type=int, default=150)
    parser.add_argument("--seed", type=int, default=8725)
    parser.add_argument("--out")
    parser.add_argument("--loop-guard", action="store_true", help="treat implausibly long transcripts as failed turns")
    args = parser.parse_args()
    rows = [json.loads(line) for m in args.manifest for line in Path(m).read_text().splitlines() if line.strip()]
    sessions = build_sessions(rows, args.sessions_per_language, args.switching_sessions, args.seed)
    transcribe, detect = Transcriber(args), load_detector()
    kinds = sorted({s["kind"] for s in sessions})
    report: dict = {"sessions": len(sessions), "turns_per_session": TURNS, "arms": {}}
    for arm in args.arms:
        pairs: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
        wrong: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for session in sessions:
            for index, (turn, text, used) in enumerate(run_arm(arm, session, transcribe, detect)):
                lang = turn["lang"]
                for group in (
                    session["kind"],
                    "short-turns" if turn["subset"] in {"cv_short", "ami_short"} else "longer-turns",
                    "first-3-turns" if index < 3 else "later-turns",
                ):
                    pairs[(group, lang)].append((turn["ref"], text))
                wrong[session["kind"]][1] += 1
                wrong[session["kind"]][0] += used is not None and used != lang
        result = {}
        for group in [*kinds, "short-turns", "longer-turns", "first-3-turns", "later-turns"]:
            # Mean over languages of the per-language rate, so CER and WER languages are not pooled.
            rates = [score.error_rate(v, lang) for (g, lang), v in pairs.items() if g == group]
            rates = [r for r in rates if r is not None]
            result[group] = round(sum(rates) / len(rates), 1) if rates else None
        result["wrong_hint_turns_pct"] = {k: round(100 * a / b, 1) for k, (a, b) in wrong.items()}
        report["arms"][arm] = result
        print(arm, json.dumps(result), "requests so far", transcribe.requests, flush=True)
    by_kind: dict[str, int] = defaultdict(int)
    for backend, _, lang in transcribe.guarded:
        by_kind[f"{backend} {'auto' if lang == 'auto' else 'hinted'}"] += 1
    report["loop_guard_discarded_clips"] = dict(by_kind)
    print("loop guard discarded", dict(by_kind))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))
    groups = [*kinds, "short-turns", "longer-turns", "first-3-turns", "later-turns"]
    print("| Arm | " + " | ".join(groups) + " |")
    print("|---|" + "---:|" * len(groups))
    for arm, result in report["arms"].items():
        print(f"| {arm} | " + " | ".join("-" if result[g] is None else str(result[g]) for g in groups) + " |")


if __name__ == "__main__":
    main()
