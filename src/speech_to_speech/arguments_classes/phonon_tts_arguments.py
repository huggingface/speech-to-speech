from dataclasses import dataclass

from speech_to_speech.arguments_classes._fields import option


@dataclass
class PhononTTSHandlerArguments:
    phonon_tts_model_name: str | None = option(
        "gradium/phonon-31m-en",
        "Phonon checkpoint directory, config.json path, or Hugging Face repo ID. Defaults to gradium/phonon-31m-en (public, Apache-2.0).",
    )
    phonon_tts_revision: str | None = option(None, "Hugging Face checkpoint revision (branch, tag, or commit).")
    phonon_tts_voice: str | None = option(
        None, "Voice name from the checkpoint. Omit to use the checkpoint's default voice."
    )
    phonon_tts_language: str = option(
        "en", "Fixed text normalization language: en, fr, de, es, pt, or none. This does not select a model."
    )
    phonon_tts_quant: str = option(
        "q8", "Phonon weight format. Default q8 loads model.q8.gguf; the checkpoint must supply the selected format."
    )
    phonon_tts_blocksize: int = option(512, "Number of 16 kHz PCM16 samples in each output block. Default 512.")
    phonon_tts_num_threads: int = option(
        4, "Positive CPU thread count for Phonon's process-wide native pool, set before model load. Default 4."
    )
    phonon_tts_max_trailing_silence_ms: int | None = option(
        None,
        "Opt-in target for each Phonon utterance's quiet tail in milliseconds (minimum 40); at most one second is removed per utterance. Keeps speech and internal pauses; omit to preserve native audio. Try 120 for sentence-streamed speech.",
    )
