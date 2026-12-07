"""Add public clips to the comparison set: real short conversational speech, read multilingual
speech, one-word replies, non-speech sounds, silence and noise, plus noisy copies of the
constructed clips. Streams from the Hub and keeps only the first clips that match.

    python build_public_set.py OUT_DIR
"""

import io
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset

SR = 16000
out = Path(sys.argv[1])
rows: list[dict] = []
rng = np.random.default_rng(0)


def to_16k(audio: dict) -> np.ndarray:
    data, sr = sf.read(io.BytesIO(audio["bytes"]) if audio.get("bytes") else audio["path"], dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SR:
        import librosa

        data = librosa.resample(data, orig_sr=sr, target_sr=SR)
    return data


def save(subset: str, lang: str, index: int, audio: np.ndarray, ref: str, **extra) -> None:
    clip_id = f"{subset}-{lang}-{index:03d}"
    (out / subset).mkdir(parents=True, exist_ok=True)
    sf.write(out / subset / f"{clip_id}.wav", audio, SR, subtype="PCM_16")
    rows.append({"id": clip_id, "subset": subset, "lang": lang, "ref": ref, "path": f"{subset}/{clip_id}.wav", **extra})


def stream(repo: str, *args, **kwargs):
    ds = load_dataset(repo, *args, streaming=True, **kwargs)
    column = "audio" if "audio" in ds.features else next(k for k, v in ds.features.items() if isinstance(v, Audio))
    return ds.cast_column(column, Audio(decode=False)), column


def section(name: str, fn) -> None:
    before = len(rows)
    try:
        fn()
    except Exception as exc:  # keep the other sections when one source is unavailable
        print(f"FAILED {name}: {exc!r}", flush=True)
    print(name, len(rows) - before, flush=True)


def ami_short() -> None:
    ds, col = stream("hf-audio/open-asr-leaderboard", "ami", split="test")
    short = long = 0
    for row in ds:
        text = (row.get("text") or row.get("norm_text") or "").strip()
        audio = to_16k(row[col])
        dur, words = len(audio) / SR, len(text.split())
        if 0.4 <= dur < 3.0 and 1 <= words <= 8 and short < 300:
            save("ami_short", "en", short, audio, text)
            short += 1
        elif 3.0 <= dur < 15.0 and long < 150:
            save("ami_long", "en", long, audio, text)
            long += 1
        if short >= 300 and long >= 150:
            break


FLEURS = {
    "en": "en_us",
    "es": "es_419",
    "fr": "fr_fr",
    "de": "de_de",
    "it": "it_it",
    "pt": "pt_br",
    "nl": "nl_nl",
    "pl": "pl_pl",
    "ja": "ja_jp",
    "ko": "ko_kr",
    "zh": "cmn_hans_cn",
    "ar": "ar_eg",
    "el": "el_gr",
    "vi": "vi_vn",
    "ru": "ru_ru",
    "hi": "hi_in",
    "tr": "tr_tr",
    "sv": "sv_se",
    "uk": "uk_ua",
    "cs": "cs_cz",
}


def fleurs() -> None:
    for lang, config in FLEURS.items():
        try:
            ds, col = stream("google/fleurs", config, split="test", revision="refs/convert/parquet")
            for i, row in enumerate(ds.take(30)):
                save("fleurs", lang, i, to_16k(row[col]), row.get("raw_transcription") or row["transcription"])
        except Exception as exc:
            print(f"FAILED fleurs {lang}: {exc!r}", flush=True)


def speech_commands() -> None:
    ds, col = stream("google/speech_commands", "v0.02", split="test", revision="refs/convert/parquet")
    names = ds.features["label"].names
    wanted = {"yes", "no", "stop", "go", "up", "down", "left", "right", "on", "off"}
    counts: dict[str, int] = {}
    for row in ds.shuffle(seed=0, buffer_size=2000):
        word = names[row["label"]]
        if word in wanted and counts.get(word, 0) < 20:
            save("one_word", "en", sum(counts.values()), to_16k(row[col]), word)
            counts[word] = counts.get(word, 0) + 1
        if sum(counts.values()) >= 200:
            break


def esc50() -> None:
    ds, col = stream("ashraq/esc50", split="train")
    human_voice = {"laughing", "crying_baby"}  # kept, but labelled, because they are vocal
    for i, row in enumerate(ds.take(120)):
        save(
            "nonspeech", "none", i, to_16k(row[col]), "", category=row["category"], vocal=row["category"] in human_voice
        )


def synthetic_nonspeech() -> None:
    i = 0
    for dur in (0.25, 0.5, 1, 2, 5, 10, 30):
        save("silence", "none", i, np.zeros(int(dur * SR), dtype=np.float32), "", category=f"digital_silence_{dur}s")
        i += 1
        for level in (0.001, 0.01, 0.05):
            noise = rng.standard_normal(int(dur * SR)).astype(np.float32) * level
            save("silence", "none", i, noise, "", category=f"white_noise_{level}_{dur}s")
            i += 1


def noisy_copies() -> None:
    """Constructed clips again at 5 dB SNR in pink-ish noise: the Oct 2026 clean/noisy pairing."""
    path = out / "say_manifest.jsonl"
    if not path.exists():
        return
    index = 0
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["subset"] not in {"command", "names"} and not (row["subset"] == "short_reply" and row["lang"] == "en"):
            continue
        audio, _ = sf.read(out / row["path"], dtype="float32")
        white = rng.standard_normal(len(audio) + 1)
        pink = np.cumsum(white)[1:] - np.linspace(0, 1, len(audio)) * np.sum(white)
        pink = (0.5 * pink / (np.abs(pink).max() + 1e-9) + 0.5 * white[1:] / np.abs(white).max()).astype(np.float32)
        gain = np.sqrt(np.mean(audio**2) / (np.mean(pink**2) * 10 ** (5 / 10)))
        mixed = np.clip(audio + gain * pink, -1, 1)
        save(row["subset"] + "_noisy", row["lang"], index, mixed, row["ref"], names=row.get("names", []))
        index += 1


out.mkdir(parents=True, exist_ok=True)
only = set(sys.argv[2:])
for name, fn in [
    ("synthetic_nonspeech", synthetic_nonspeech),
    ("noisy_copies", noisy_copies),
    ("ami", ami_short),
    ("speech_commands", speech_commands),
    ("esc50", esc50),
    ("fleurs", fleurs),
]:
    if not only or name in only:
        section(name, fn)
    with (out / f"public_manifest{'_' + '_'.join(sorted(only)) if only else ''}.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
print("total", len(rows))
