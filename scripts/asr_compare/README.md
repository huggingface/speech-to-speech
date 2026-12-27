# Cohere Transcribe 2.0 against the deployed Nemotron ASR

Investigation for the hosted voice service, run on 2026-12-07 on a DGX Spark (GB10, aarch64).
Nothing here changes the pipeline. `results/` holds aggregate scores and latency only.

## What was compared

| | Nemotron (deployed) | Cohere Transcribe 2.0 |
|---|---|---|
| Checkpoint | `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4` | `CohereLabs/cohere-transcribe-2.0` (vLLM layout: `-vllm`) |
| Serving | vLLM `/v1/chat/completions`, production flags from s2s-endpoint `images/nemotron-transcribe/serve.sh` | vLLM image `vllm/vllm-openai:cohere-asr-v2`, model card flags, `/v1/audio/transcriptions`; also transformers `main` in process |
| Request | production prompt and cleanup, imported from `STT/nemotron_transcribe.py`; 384 tokens | `language` field, verbatim mode |
| Weights in memory | 20.6 GiB | 4.0 GiB |
| Languages | 40 | 14 |
| License | OpenMDW 1.1 | Apache 2.0 |

Differences from production for Nemotron: latest checkpoint revision rather than the pinned
`539e1d1`, the arm64 image `vllm/vllm-openai:qwen4-arm64-cu132` rather than the pinned x86 build,
memory fraction 0.35, no timing middleware.

## Clips (1,537)

| Subset | Clips | Source |
|---|---:|---|
| `short_reply` | 171 | macOS `say`, replies of 0.4 to 3 s in 16 languages |
| `command`, `names` | 32 + 32 | macOS `say`, four English voices; `names` carry product names |
| `*_noisy` | 104 | the English constructed clips at 5 dB SNR |
| `ami_short`, `ami_long` | 300 + 150 | AMI test turns of 2.6 to 3 s and 3 to 15 s (`hf-audio/open-asr-leaderboard`) |
| `nonspeech` | 120 | ESC-50 (`ashraq/esc50`) |
| `silence` | 28 | digital silence and white noise, 0.25 to 30 s |
| `fleurs` | 600 | FLEURS test, 30 per language, 20 languages |
| `cv_*` (auto tests only) | 2,727 | Common Voice test, 11 languages, three length buckets |

"hint" passes the clip's language, as the client's language selector does. "auto" passes none.
WER is word-level after lowercasing, removing punctuation and joining apostrophes ("don't" and
"dont" count as the same word); CER for ja, ko and zh.
Nemotron columns apply production's `STT_DROP_FILLER_ONLY`.

## Results

| Check | Cohere auto | Cohere hint | Nemotron auto | Nemotron hint |
|---|---:|---:|---:|---:|
| AMI turns under 3 s, WER | 35.3 | 12.5 | 15.3 | 15.5 |
| AMI turns 3 to 15 s, WER | 7.7 | 7.7 | 9.1 | 9.3 |
| Commands, clean / noisy, WER | 2.2 / 2.7 | 2.2 / 2.7 | 4.0 / 8.0 | 4.0 / 8.0 |
| English short replies, clean / noisy, WER | 5.3 / 2.6 | 5.3 / 2.6 | 9.2 / 9.2 | 7.9 / 5.3 |
| Product names correct, clean / noisy, of 44 | 19 / 17 | 19 / 17 | 16 / 12 | 19 / 12 |
| ESC-50 clips giving words, of 120 | 3 | 4 | 53 | 75 |
| Silence and noise clips giving words, of 28 | 1 | 2 | 11 | 14 |
| FLEURS, 14 languages both support, mean | 3.3 | 3.3 | 8.1 | 7.9 |
| FLEURS, cs hi ru sv tr uk, mean | 102 | rejected | 9.7 | 9.7 |

Per-language rows are in `results/scores.md`. Cohere on vLLM gives the same accuracy as in
transformers, except auto mode on short AMI turns (42.9).

Latency on the Spark, one request at a time, P50 / P95 ms:

| Audio | Nemotron vLLM | Cohere vLLM | Cohere transformers |
|---:|---:|---:|---:|
| 0.25 s | 271 / 404 | 44 / 50 | 53 / 67 |
| 1 s | 277 / 349 | 48 / 53 | 62 / 73 |
| 2 s | 282 / 418 | 57 / 69 | 81 / 107 |
| 5 s | 418 / 553 | 89 / 103 | 136 / 176 |
| 10 s | 531 / 825 | 129 / 161 | 219 / 271 |
| 30 s | 1101 / 1432 | 300 / 349 | 528 / 641 |

Closed loop, 2 s clips, P50 ms and requests per second:

| Concurrency | Nemotron | Cohere vLLM |
|---:|---:|---:|
| 4 | 557, 7.0/s | 93, 37/s |
| 16 | 814, 17/s | 125, 126/s |
| 32 | 1345, 23/s | 194, 160/s |

The Spark runs Nemotron 1.5 to 2.1 times slower than the 2026-11-03 calibration on the production
RTX PRO 6000 (P95 229 ms at 0.25 s, 452 ms at 10 s). Cohere was not measured on that GPU.

## Runaway repetitions (read this before the session tables)

Cohere sometimes repeats one word until the token limit. With the transcripts cached for the
tests below (a clip counts when its text is longer than 40 characters per second of audio):

| Condition | Cohere | Nemotron |
|---|---:|---:|
| Supported language, right hint | 0 of 2,708 | 0 of 2,708 |
| Supported language, auto | 1 of 2,698 | 0 of 2,698 |
| Supported language, wrong hint | 20 of 4,904 | 0 of 2,160 |
| Russian speech, auto | 12 of 239 | 0 of 239 |

The one auto case is an AMI turn of 2.6 to 3 s whose transcript is one word 384 times. Sessions
sample clips with replacement, so that single clip produced the whole gap between "auto" and
"true language" on the AMI sessions in the unguarded tables, and the apparent gain from locking.
With a guard that discards such transcripts (`--loop-guard`), the same sessions give:

| Sessions | Nemotron auto | Cohere auto | Cohere `en` always | Cohere seeden-2 | Cohere true language |
|---|---:|---:|---:|---:|---:|
| English, AMI | 11.4 | 9.6 | 9.8 | 9.8 | 9.8 |
| English, Common Voice | 11.8 | 8.6 | 8.5 | 8.5 | 8.5 |
| German | 3.6 | 2.2 | 6.5 | 3.2 | 2.4 |
| French | 7.8 | 6.4 | 8.3 | 6.6 | 6.4 |
| Spanish | 6.8 | 4.1 | 4.8 | 4.3 | 4.2 |
| Italian | 7.3 | 3.6 | 4.2 | 3.5 | 3.1 |
| Portuguese | 9.5 | 4.6 | 8.0 | 5.7 | 4.6 |
| Dutch | 9.0 | 4.9 | 16.3 | 6.3 | 4.2 |
| Korean | 9.9 | 4.6 | 12.0 | 5.7 | 4.4 |
| Japanese | 20.2 | 14.7 | 46.8 | 22.0 | 14.4 |
| Chinese | 33.3 | 25.7 | 65.1 | 31.9 | 25.7 |
| Russian | 8.1 | 110.8 | 125.3 | 119.8 | 100.0 |
| Language changes halfway | 12.5 | 8.5 | 19.2 | 14.7 | 8.1 |

The AMI turns called "short" are all 2.6 to 3.0 s (the leaderboard copy of AMI has nothing
shorter); 31 of the 300 have one reference word. English clips under 2.5 s come only from
Common Voice (0.6 to 2.5 s, median 1.9 s) and the synthetic replies.

## Sessions without a selected language

72% of production sessions on 2026-12-04 to 07 ran in auto (4,614 sessions, 176k turns, from the
pipeline endpoint logs). `auto_sessions.py` replays seeded 12-turn sessions, 60% of turns under
2.5 s, built from Common Voice test clips (`fixie-ai/common_voice_17_0`; Mandarin from
`keeve101/common-voice-21.0-2025-03-14-zh-CN-split`) and, for English, AMI turns. 60 sessions per
language plus 150 that change language halfway. WER, or CER for ja, ko and zh.

| Sessions | Nemotron auto | Nemotron true language | Cohere auto | Cohere true language | Cohere lock-2 | Cohere track-2-2 |
|---|---:|---:|---:|---:|---:|---:|
| English, AMI | 11.4 | 11.0 | 32.9 | 9.8 | 17.5 | 17.5 |
| English, Common Voice | 11.8 | 12.2 | 8.6 | 8.5 | 8.5 | 8.5 |
| German | 3.6 | 3.9 | 2.2 | 2.4 | 2.3 | 2.3 |
| French | 7.8 | 7.7 | 6.4 | 6.4 | 6.4 | 6.4 |
| Spanish | 6.8 | 6.0 | 4.1 | 4.2 | 4.2 | 4.2 |
| Italian | 7.3 | 7.5 | 3.6 | 3.1 | 3.6 | 3.3 |
| Portuguese | 9.5 | 8.2 | 4.6 | 4.6 | 4.8 | 4.8 |
| Dutch | 9.0 | 6.6 | 4.9 | 4.2 | 4.2 | 4.2 |
| Korean | 9.9 | 8.4 | 4.6 | 4.4 | 4.5 | 4.5 |
| Japanese | 20.2 | 17.9 | 14.7 | 14.4 | 14.6 | 14.6 |
| Chinese | 33.3 | 30.4 | 25.7 | 25.7 | 25.7 | 25.7 |
| Russian | 8.1 | 7.3 | 116.3 | rejected | 113.8 | 114.0 |
| Language changes halfway | 12.5 | 11.8 | 8.5 | 8.1 | 25.7 | 16.2 |

- `lock-K`: auto until the pipeline's text language detector (`pipeline/language_detection.py`,
  limited to Cohere's 14 languages, confidence gap 0.1) agrees on K consecutive confident turns,
  then that language is the hint for the rest of the session. One request per turn.
- `track-K-N`: the same, plus an auto transcript of every turn so the lock can move after N
  consecutive confident turns of another language. Two requests per turn.
- With lock-2 the first hinted turn is the third one (median) in every language. On the AMI
  sessions the turns before the lock score about 40 and the turns after it about 10.
- Locking after one turn put 20% of Japanese turns on a wrong hint; two turns, 2.5%.

## English first, then follow the speaker

`cohere-seeden-N` starts every session with `en` as the hint instead of auto, also transcribes each
turn in auto, and moves the hint after N consecutive confident turns of another language. Same
sessions as above, replayed from the cached transcripts.

| Sessions | Nemotron auto | Cohere `en` always | Cohere seeden-2 | Cohere seeden-3 | Cohere true language |
|---|---:|---:|---:|---:|---:|
| English, AMI | 11.4 | 9.8 | 9.8 | 9.8 | 9.8 |
| English, Common Voice | 11.8 | 8.5 | 8.5 | 8.5 | 8.5 |
| German | 3.6 | 6.5 | 3.2 | 3.9 | 2.4 |
| French | 7.8 | 8.3 | 6.6 | 6.8 | 6.4 |
| Spanish | 6.8 | 4.8 | 4.3 | 4.4 | 4.2 |
| Italian | 7.3 | 4.2 | 3.5 | 3.5 | 3.1 |
| Portuguese | 9.5 | 8.0 | 5.7 | 6.0 | 4.6 |
| Dutch | 9.0 | 16.3 | 6.3 | 7.4 | 4.2 |
| Korean | 9.9 | 12.0 | 5.7 | 6.8 | 4.4 |
| Japanese | 20.2 | 122.5 | 27.3 | 32.6 | 14.4 |
| Chinese | 33.3 | 67.4 | 31.9 | 37.9 | 25.7 |
| Russian | 8.1 | 126.0 | 120.3 | 124.5 | 100.0 |
| Language changes halfway | 12.5 | 26.3 | 18.3 | 22.0 | 8.1 |

## A given language that is not the spoken one

`wrong_hint.py`: 30 Common Voice clips per spoken language, half under 2.5 s and half 4 to 10 s,
every ordered pair among en, de, fr, es, it, pt, zh, ja, ko. Full matrices are in
`results/wrong-hint-*.json`.

| Spoken | Cohere right hint | Cohere `en` given | Cohere wrong hints, mean | Nemotron right hint | Nemotron `en` given | Nemotron wrong hints, mean |
|---|---:|---:|---:|---:|---:|---:|
| English | 10.7 | 10.7 | 13.9 | 13.0 | 13.0 | 15.5 |
| German | 3.4 | 2.9 | 25.4 | 4.8 | 4.3 | 4.5 |
| French | 4.4 | 5.2 | 21.0 | 4.4 | 5.2 | 5.2 |
| Spanish | 3.4 | 3.4 | 28.6 | 6.4 | 5.1 | 6.3 |
| Italian | 3.4 | 3.4 | 19.8 | 4.7 | 6.0 | 6.0 |
| Portuguese | 5.4 | 4.3 | 31.0 | 14.7 | 17.4 | 15.3 |
| Chinese | 11.1 | 45.2 | 63.1 | 15.9 | 23.8 | 20.5 |
| Japanese | 10.3 | 29.1 | 85.5 | 15.1 | 18.0 | 15.2 |
| Korean | 3.5 | 11.2 | 26.9 | 9.4 | 16.9 | 14.1 |

Language of the output text under a wrong hint, % of clips (short / long):

| Output | Cohere | Nemotron |
|---|---:|---:|
| spoken language | 59 / 88 | 69 / 95 |
| given language | 14 / 7 | 4 / 1 |
| another language | 5 / 1 | 5 / 1 |
| too short to tell | 22 / 4 | 22 / 3 |
| empty | 1 / 1 | 0 / 0 |

The English row is high for reasons that are not the models: 30 clips and about 215 reference
words, one clip labelled English that is Turkish speech (13 reference words, all counted wrong for
both models), and two names. Over all 251 English Common Voice clips, 13 fail for both models at
50% WER or more; without them Cohere scores 5.7 and Nemotron 9.5 (9.1 and 13.0 with them).

## Limits

- No production audio and no robot recordings: the October and November fixture audio was not
  available, so far-field speech and motor noise are untested.
- The constructed clips are synthetic voices, and per-language short-reply counts are 5 to 16.
- Common Voice has mislabelled and unintelligible clips, which raise every Common Voice number.
- AMI references are normalized transcripts; absolute WER is higher than leaderboard figures.
- In production the VAD drops most non-speech before ASR.

## Commands

On a Mac, then copy `OUT` to the Spark as `testset/`:

    python scripts/asr_compare/make_say_clips.py OUT

On the Spark, in the work directory (scripts under `spark/` wrap these and wait on each other):

    uv run --no-project --python 3.12 --with 'datasets>=3,<4' --with soundfile --with librosa --with numpy \
      python build_public_set.py testset            # AMI, ESC-50, silence, noisy copies
    ... python build_public_set.py testset fleurs   # FLEURS
    ./setup_cohere_env.sh                           # torch cu130 + transformers main
    ./run_cohere_hf.sh                              # Cohere in process: auto, hint, latency
    ./run_nemotron.sh                               # docker vLLM with production flags, then the same
    ./run_fleurs.sh                                 # FLEURS for both, and run_cohere_vllm.sh
    python score.py results --drop-filler-only
