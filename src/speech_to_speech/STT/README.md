# STT Summary

This document summarizes the Speech-to-Text (STT) implementations in the `STT/` folder, including language support, language abbreviations, and usage in `s2s_pipeline.py`.

The default recognizer is Parakeet TDT, through MLX Audio on Apple Silicon and nano-parakeet elsewhere. To try another one, change only `--stt`; the other stages keep their local defaults:

```bash
speech-to-speech local --stt whisper --language auto --stt_device cuda
```

`--stt openai`, `openai-realtime`, and `vllm-realtime` send audio to a separate server or provider; see the [STT endpoint guide](../../../docs/openai-compatible-stt.md).

## Available STT Modes (`--stt`)

- `whisper` → `STT/whisper_stt_handler.py`
- `whisper-mlx` → `STT/lightning_whisper_mlx_handler.py`
- `mlx-audio-whisper` → `STT/mlx_audio_whisper_handler.py`
- `faster-whisper` → `STT/faster_whisper_handler.py`
- `parakeet-tdt` → `STT/parakeet_tdt_handler.py`
- `parakeet-unified` → `STT/nemo_asr_handler.py`
- `nemotron-streaming` → `STT/nemo_asr_handler.py`
- `orukeet` → `STT/nemo_asr_handler.py`
- `paraformer` → `STT/paraformer_handler.py`
- `qwen3-asr` → `STT/qwen3_asr_handler.py`
- `hailo-whisper` → `STT/hailo_whisper_handler.py`
- `openai` → `STT/openai_compatible_handler.py`

## Language Support by Handler

### 1) Whisper (`--stt whisper`)

- Handler: `WhisperSTTHandler`
- Language input flag: `--language` (from shared Whisper args)
- Supports fixed language (e.g. `en`) or `auto`
- Internal supported language list:
  - `en`, `fr`, `es`, `zh`, `ja`, `ko`, `hi`, `de`, `pt`, `pl`, `it`, `nl`
- Behavior:
  - Detects language from token output
  - If detected language is outside the supported list, it falls back to the previous language

### 2) Lightning Whisper MLX (`--stt whisper-mlx`)

- Handler: `LightningWhisperSTTHandler`
- Uses same shared `--language` argument as Whisper
- Internal supported language list:
  - `en`, `fr`, `es`, `zh`, `ja`, `ko`, `hi`, `de`, `pt`, `pl`, `it`, `nl`
- Behavior:
  - If `--language auto`, model auto-detects each utterance
  - If detected language is unsupported, falls back to last supported language

### 3) MLX Audio Whisper (`--stt mlx-audio-whisper`)

- Handler: `MLXAudioWhisperSTTHandler`
- Model flag: `--mlx_audio_whisper_model_name`
- Language still comes from shared `--language` flag (wired in pipeline)
- Internal supported language list:
  - `en`, `fr`, `es`, `zh`, `ja`, `ko`, `hi`, `de`, `pt`, `pl`, `it`, `nl`
- Behavior:
  - Uses fixed language unless `--language auto`
  - Falls back to last known supported language when needed

### 4) Faster-Whisper (`--stt faster-whisper`)

- Handler: `FasterWhisperSTTHandler`
- Language flag: `--faster_whisper_stt_gen_language`
- Default language: `en`
- Note:
  - This handler passes generation kwargs directly to `faster_whisper.WhisperModel.transcribe(...)`
  - Effective language coverage depends on selected Faster-Whisper/OpenAI Whisper model

### 5) Parakeet TDT (`--stt parakeet-tdt`)

- Handler: `ParakeetTDTSTTHandler`
- Language option: `--parakeet_tdt_language` (accepted for compatibility; ignored by the decoder)
- Both decoders choose the transcription language automatically. The reported language is inferred from
  the resulting text when possible; otherwise it is unknown.
- Declared supported language list (25 European languages):
  - `en`, `de`, `fr`, `es`, `it`, `pt`, `nl`, `pl`, `ru`, `uk`, `cs`, `sk`, `hu`, `ro`, `bg`, `hr`, `sl`, `sr`, `da`, `no`, `sv`, `fi`, `et`, `lv`, `lt`
- Backend behavior:
  - On macOS/MPS: MLX (`mlx-community/parakeet-tdt-0.6b-v3`)
  - On CUDA/CPU: nano-parakeet (`nvidia/parakeet-tdt-0.6b-v3`)

### 6) Paraformer (`--stt paraformer`)

- Handler: `ParaformerSTTHandler`
- Model flag: `--paraformer_stt_model_name`
- Default model: `paraformer-zh`
- No dedicated language flag in current args class
- Practical support:
  - Depends on selected FunASR model checkpoint
  - Default setup is Chinese-oriented (`zh`)

### 7) Qwen3-ASR (`--stt qwen3-asr`)

- Handler: `Qwen3ASRSTTHandler`
- Model flag: `--qwen3_asr_model_name` (default `Qwen/Qwen3-ASR-0.6B-hf`; `Qwen/Qwen3-ASR-1.7B-hf` is more accurate)
- Revision flag: `--qwen3_asr_revision` (Hub branch, tag, or commit). Pin a full commit hash to load the same processor and weights in repeat runs.
- Language flag: `--qwen3_asr_language` (ISO code or name, default `auto`)
- Context flag: `--qwen3_asr_prompt` (optional hotwords or domain context)
- The default checkpoint supports 30 languages. Fine-tunes may support a subset.
  - `ar`, `yue`, `zh`, `cs`, `da`, `nl`, `en`, `fil`, `fi`, `fr`, `de`, `el`, `hi`, `hu`, `id`, `it`, `ja`, `ko`, `mk`, `ms`, `fa`, `pl`, `pt`, `ro`, `ru`, `es`, `sv`, `th`, `tr`, `vi`
- Behavior:
  - With `auto`, the model identifies the language of each final turn and reports it with the `-auto` suffix
  - Progressive (partial) windows are short and fool the language ID, so they reuse the language of the last final turn
  - A forced language is passed on every request and reported as is
- The required Transformers version supports the prompt and explicit language forcing on all platforms.

### 8) Whisper on Hailo (`--stt hailo-whisper`)

- Handler: `HailoWhisperSTTHandler`
- Runs a Whisper HEF on a Hailo-10H NPU through the HailoRT bindings (`hailo_platform`)
- Model flag: `--hailo_whisper_model_name` (`tiny`, `base`, `small`, `medium`; default `small`)
- HEFs: the HailoRT 5.5.0 builds, downloaded on first use into
  `~/.cache/speech-to-speech/hailo/v5.5.0/` (override the cache root with `HAILO_HEF_CACHE`).
  They should match the installed HailoRT release; on another release, pass a matching
  build with `--hailo_whisper_hef_path`
- HEF flag: `--hailo_whisper_hef_path` (optional explicit path)
- Language flag: shared `--language` (default `en`)
- Task flag: `--hailo_whisper_task` (`transcribe` or `translate`)
- Other flags: `--hailo_whisper_repetition_penalty`, `--hailo_whisper_timeout_ms`,
  `--hailo_whisper_download_timeout_s`
- Supported languages: Whisper's own set, as listed for Faster-Whisper above
- Behavior:
  - Final turns only. Progressive windows are dropped: the NPU runs one turn at a time,
    so transcribing partial windows would queue work ahead of the final transcription
  - A forced language is passed to the model and reported as is
  - With `--language auto` the model detects the language itself, but the Hailo
    `Speech2Text` API exposes no detected language, so no code is forwarded to the LLM
    and TTS. Pin a language when you rely on the LLM language prompt or per-turn TTS voices
  - The model's audio window is 10 s; the runtime splits longer turns into sequential
    windows, so a long utterance costs proportionally more

Install and model files:

- HailoRT is not on PyPI. Install the `hailort` wheel from your HailoRT release into this
  environment, or create the virtualenv with `--system-site-packages`
- Without `--hailo_whisper_hef_path`, the published HEF is downloaded once from the
  [Hailo Model Zoo GenAI](https://github.com/hailo-ai/hailo_model_zoo_genai/blob/main/docs/MODELS.rst)
  into `~/.cache/speech-to-speech/hailo` (override with `HAILO_HEF_CACHE`) and reused
- `--num_pipelines N` creates N `Speech2Text` instances on one device; they share a single
  `VDevice` group but still serialize on the hardware

### 9) OpenAI-compatible endpoint (`--stt openai`)

- Handler: `OpenAICompatibleSTTHandler`
- Endpoint: `POST /v1/audio/transcriptions`
- Upload: mono PCM16 WAV at 16 kHz
- Supports JSON (`{"text": "..."}`) and plain-text responses
- Keeps one active progressive request and the latest pending window per pipeline;
  final requests proceed independently, with cancellation and session-safe delivery
- Bounds pending finals to eight per pipeline; overflow produces a typed failure
  without uploading audio, and accepted finals retain their order
- Endpoint capacity and provider quotas remain the inference service/proxy's responsibility
- See [`docs/openai-compatible-stt.md`](../../../docs/openai-compatible-stt.md)

### 9) Parakeet Unified (`--stt parakeet-unified`)

- Handler: `NemoASRSTTHandler`
- Install: `pip install "speech-to-speech[nemo]"`
- Model flag: `--parakeet_unified_model_name`
- Default model: `nvidia/parakeet-unified-en-0.6b`
- Language flag: `--parakeet_unified_language` (default `en`)
- Device flag: `--parakeet_unified_device` (default `auto`)
- The pipeline transcribes each VAD utterance with NeMo `ASRModel.transcribe` (offline API)

### 10) Nemotron Streaming (`--stt nemotron-streaming`)

- Handler: `NemoASRSTTHandler`
- Install: `pip install "speech-to-speech[nemo]"`
- Model flag: `--nemotron_streaming_model_name`
- Default model: `nvidia/nemotron-speech-streaming-en-0.6b`
- Override: `nvidia/nemotron-3.5-asr-streaming-0.6b` for multilingual
- Override: [`mehdi-hf/nemotron-asr-streaming-farsi`](https://huggingface.co/mehdi-hf/nemotron-asr-streaming-farsi) for Persian, with NeMo Speech 3.0 or newer and Python 3.11 or newer
- Language flag: `--nemotron_streaming_language` (default `en`). Fallback if the model does not emit a tag. The English-only checkpoint always reports this value. Nemotron 3.5 detects language per utterance (`target_lang=auto`), strips `<xx-XX>` from the text, and reports the detected code on the final transcription.
- Device flag: `--nemotron_streaming_device` (default `auto`)
- The English and multilingual checkpoints use NeMo `ASRModel.transcribe`. The Persian checkpoint uses cache-aware inference with the trained `fa-IR` prompt and always reports `fa`.

### 11) Orukeet (`--stt orukeet`)

- Handler: `NemoASRSTTHandler`
- Install: `pip install "speech-to-speech[nemo]"`
- Model flag: `--orukeet_model_name`
- Default model: `oruk/orukeet`
- Checkpoint flags: `--orukeet_checkpoint_filename` (default `orukeet-v0.1.0.nemo`), `--orukeet_checkpoint_revision`
- Language flag: `--orukeet_language` (default `auto`). Fallback until text language detection returns a code, then the last detected code.
- Device flag: `--orukeet_device` (default `auto`)
- The pipeline downloads the NeMo file, loads it with `ASRModel.restore_from`, and transcribes each VAD utterance with `ASRModel.transcribe` (offline API)

## Language Abbreviations (ISO-style codes seen in STT handlers)

| Code | Language |
|---|---|
| `en` | English |
| `fr` | French |
| `es` | Spanish |
| `zh` | Chinese |
| `ja` | Japanese |
| `ko` | Korean |
| `hi` | Hindi |
| `de` | German |
| `pt` | Portuguese |
| `pl` | Polish |
| `it` | Italian |
| `nl` | Dutch |
| `ru` | Russian |
| `uk` | Ukrainian |
| `cs` | Czech |
| `sk` | Slovak |
| `hu` | Hungarian |
| `ro` | Romanian |
| `bg` | Bulgarian |
| `hr` | Croatian |
| `sl` | Slovenian |
| `sr` | Serbian |
| `da` | Danish |
| `no` | Norwegian |
| `sv` | Swedish |
| `fi` | Finnish |
| `et` | Estonian |
| `lv` | Latvian |
| `lt` | Lithuanian |
| `auto` | Per-utterance automatic language detection |

## Usage Examples

### Whisper (Transformers)

```bash
speech-to-speech serve --stt whisper --language en
speech-to-speech serve --stt whisper --language auto
```

### Whisper MLX (LightningWhisperMLX)

```bash
speech-to-speech serve --stt whisper-mlx --language auto --device mps
```

### MLX Audio Whisper

```bash
speech-to-speech serve --stt mlx-audio-whisper \
  --mlx_audio_whisper_model_name mlx-community/whisper-large-v3-turbo \
  --language auto
```

### Faster-Whisper

```bash
speech-to-speech serve --stt faster-whisper \
  --faster_whisper_stt_model_name large-v3 \
  --faster_whisper_stt_gen_language en
```

### Parakeet TDT

```bash
speech-to-speech serve --stt parakeet-tdt --parakeet_tdt_device auto
```

With live transcription (MLX or CUDA/nano-parakeet backend):

```bash
speech-to-speech serve --stt parakeet-tdt \
  --enable_live_transcription \
  --live_transcription_update_interval 0.25
```

### Whisper on Hailo

```bash
speech-to-speech serve --stt hailo-whisper
speech-to-speech serve --stt hailo-whisper --hailo_whisper_model_name base --language fr
speech-to-speech serve --stt hailo-whisper \
  --hailo_whisper_hef_path /opt/hailo/Whisper-Small.hef \
  --hailo_whisper_task translate
```

### Paraformer

```bash
speech-to-speech serve --stt paraformer --paraformer_stt_model_name paraformer-zh
```

### Qwen3-ASR

```bash
speech-to-speech serve --stt qwen3-asr
speech-to-speech serve --stt qwen3-asr --qwen3_asr_language fr
speech-to-speech serve --stt qwen3-asr \
  --qwen3_asr_model_name Qwen/Qwen3-ASR-1.7B-hf \
  --qwen3_asr_prompt "Vocabulary: Quilter, apostle."
speech-to-speech serve --stt qwen3-asr \
  --qwen3_asr_model_name Qwen/Qwen3-ASR-1.7B-hf \
  --qwen3_asr_revision <commit-hash>
```

### Parakeet Unified

```bash
pip install "speech-to-speech[nemo]"
speech-to-speech serve --stt parakeet-unified
```

The pipeline transcribes VAD utterances with NeMo `ASRModel.transcribe` (offline API).

### Nemotron Streaming

```bash
pip install "speech-to-speech[nemo]"
speech-to-speech serve --stt nemotron-streaming
# Mixed-language sessions with the multilingual checkpoint:
speech-to-speech serve --stt nemotron-streaming \
  --nemotron_streaming_model_name nvidia/nemotron-3.5-asr-streaming-0.6b
# Persian speech:
speech-to-speech serve --stt nemotron-streaming \
  --nemotron_streaming_model_name mehdi-hf/nemotron-asr-streaming-farsi
```

The English-only checkpoint reports `--nemotron_streaming_language` on every
final transcription. Nemotron 3.5 detects the language of each utterance,
strips the `<xx-XX>` tag from the text, and reports that code for
`--enable_lang_prompt` and language-sensitive TTS.

The Persian checkpoint requires `pip install "nemo_toolkit[asr]>=3.0"` and
Python 3.11 or newer. It downloads the `.nemo` checkpoint and uses the trained
`fa-IR` prompt with 1.12 seconds of look-ahead. Each VAD window starts with fresh
encoder and decoder caches; the last chunk flushes the remaining output.
Progressive VAD windows produce partial transcripts, and final windows report
language code `fa`, regardless of `--nemotron_streaming_language`. These windows
are processed independently rather than sharing caches across VAD events.
Ordinary NeMo `transcribe()` is unsuitable for this checkpoint because its
dataloader can randomly select an untrained language prompt.

To run the real-checkpoint integration test from a source checkout, use a
Persian recording of at least one second:

```bash
FARSI_ASR_TEST_AUDIO=/path/to/persian.wav \
  python -m pytest tests/test_nemotron_farsi_integration.py -q
```

The test checks repeated final decoding, partial output, turn metadata, silence,
and session language reset. Set `FARSI_ASR_TEST_DEVICE=cuda` to test on a GPU,
`FARSI_ASR_TEST_MODEL=/path/to/model.nemo` to use a local checkpoint, or
`FARSI_ASR_TEST_EXPECTED_TEXT` to assert an exact transcript.

### Orukeet

```bash
pip install "speech-to-speech[nemo]"
speech-to-speech serve --stt orukeet
```

The pipeline downloads `orukeet-v0.1.0.nemo` from `oruk/orukeet`, loads it with
`ASRModel.restore_from`, and transcribes VAD utterances with NeMo
`ASRModel.transcribe` (offline API). Language codes come from text detection
on each final transcription.

## Speaker activity alongside STT

For setup and streaming speaker labels in live conversations, see the
[speaker-aware conversation guide](../../../examples/streaming-diarization/README.md).
In the conversation pipeline, VAD sends speech chunks to a background diarization
worker while STT handles the finalized audio. Long idle silence is not processed.
Enable `--diarization` in `serve` or `local` to carry speaker metadata
through STT into the LLM's conversation history. Mixed-speaker utterances are
explicitly marked as ambiguous; live word-level attribution is not inferred.
