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
| `ami_short`, `ami_long` | 300 + 150 | AMI test turns under 3 s and 3 to 15 s (`hf-audio/open-asr-leaderboard`) |
| `nonspeech` | 120 | ESC-50 (`ashraq/esc50`) |
| `silence` | 28 | digital silence and white noise, 0.25 to 30 s |
| `fleurs` | 600 | FLEURS test, 30 per language, 20 languages |

"hint" passes the clip's language, as the client's language selector does. "auto" passes none.
WER is word-level after lowercasing and removing punctuation; CER for ja, ko and zh.
Nemotron columns apply production's `STT_DROP_FILLER_ONLY`.

## Results

| Check | Cohere auto | Cohere hint | Nemotron auto | Nemotron hint |
|---|---:|---:|---:|---:|
| AMI turns under 3 s, WER | 33.9 | 12.3 | 15.3 | 15.3 |
| AMI turns 3 to 15 s, WER | 7.6 | 7.6 | 8.9 | 9.1 |
| Commands, clean / noisy, WER | 2.2 / 2.6 | 2.2 / 2.6 | 3.9 / 7.9 | 3.9 / 7.9 |
| English short replies, clean / noisy, WER | 5.3 / 2.6 | 5.3 / 2.6 | 9.2 / 9.2 | 7.9 / 5.3 |
| Product names correct, clean / noisy, of 44 | 19 / 17 | 19 / 17 | 16 / 12 | 19 / 12 |
| ESC-50 clips giving words, of 120 | 3 | 4 | 53 | 75 |
| Silence and noise clips giving words, of 28 | 1 | 2 | 11 | 14 |
| FLEURS, 14 languages both support, mean | 3.2 | 3.2 | 8.0 | 7.8 |
| FLEURS, cs hi ru sv tr uk, mean | 102 | rejected | 10.2 | 10.1 |

Per-language rows are in `results/scores.md`. Cohere on vLLM gives the same accuracy as in
transformers, except auto mode on short AMI turns (41.0).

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

## Limits

- No production audio and no robot recordings: the October and November fixture audio was not
  available, so far-field speech and motor noise are untested.
- The constructed clips are synthetic voices, and per-language short-reply counts are 5 to 16.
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
