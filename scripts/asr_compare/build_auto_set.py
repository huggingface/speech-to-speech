"""Real short and long clips per language for the auto-language test: Common Voice 17 test
(`fixie-ai/common_voice_17_0`), first clips that fit each length bucket.

    python build_auto_set.py OUT_DIR
"""

import io
import json
import sys
from pathlib import Path

import librosa
import soundfile as sf
from datasets import Audio, load_dataset

SR = 16000
CV17 = "hf://datasets/fixie-ai/common_voice_17_0@refs%2Fconvert%2Fparquet/{config}/{split}/0000.parquet"
ZH = (
    "hf://datasets/keeve101/common-voice-21.0-2025-03-14-zh-CN-split@refs%2Fconvert%2Fparquet/default/test/0000.parquet"
)
SOURCES = {
    lang: [CV17.format(config=lang, split="test")] for lang in ("en", "de", "fr", "es", "it", "pt", "ja", "ru", "nl")
}
# The Korean test split is small, and the Common Voice 17 mirror has no Mandarin.
SOURCES["ko"] = [CV17.format(config="ko", split=split) for split in ("test", "validation", "train")]
SOURCES["zh"] = [ZH]
BUCKETS = {"short": (0.5, 2.5, 120), "medium": (2.5, 4.0, 80), "long": (4.0, 10.0, 60)}
out = Path(sys.argv[1])
rows = []
only = set(sys.argv[2:])
for lang, urls in SOURCES.items():
    if only and lang not in only:
        continue
    counts = dict.fromkeys(BUCKETS, 0)
    try:
        ds = load_dataset("parquet", data_files=urls, split="train", streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False))
        for row in ds:
            audio, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            audio, _ = librosa.effects.trim(audio, top_db=35)  # Common Voice clips carry long silences
            if sr != SR:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
            duration = len(audio) / SR
            for bucket, (low, high, limit) in BUCKETS.items():
                if low <= duration < high and counts[bucket] < limit:
                    clip_id = f"cv-{lang}-{bucket}-{counts[bucket]:03d}"
                    (out / "cv").mkdir(parents=True, exist_ok=True)
                    sf.write(out / "cv" / f"{clip_id}.wav", audio, SR, subtype="PCM_16")
                    rows.append(
                        {
                            "id": clip_id,
                            "subset": f"cv_{bucket}",
                            "lang": lang,
                            "ref": row["sentence"],
                            "path": f"cv/{clip_id}.wav",
                            "duration": round(duration, 2),
                        }
                    )
                    counts[bucket] += 1
            if all(counts[b] >= BUCKETS[b][2] for b in BUCKETS):
                break
    except Exception as exc:
        print(f"FAILED {lang}: {exc!r}", flush=True)
    print(lang, counts, flush=True)
    with (out / ("auto_manifest_" + "_".join(sorted(only)) + ".jsonl" if only else "auto_manifest.jsonl")).open(
        "w"
    ) as f:
        for item in rows:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
print("total", len(rows))
