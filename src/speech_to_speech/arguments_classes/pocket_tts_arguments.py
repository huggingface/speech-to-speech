from dataclasses import dataclass

from speech_to_speech.arguments_classes._fields import option


@dataclass
class PocketTTSHandlerArguments:
    pocket_tts_device: str = option(
        "cpu",
        "The device type on which the Pocket TTS model will run. Options: 'auto' (first available of CUDA, NPU, XPU, MPS, CPU), 'cuda', 'npu', 'xpu', 'mps', or 'cpu'. Default is 'cpu'.",
    )
    pocket_tts_voice: str = option(
        "jean",
        "Voice to use for Pocket TTS. Can be a preset name ('alba', 'marius', 'javert', 'jean', 'fantine', 'cosette', 'eponine', 'azelma'), a local audio file path, or a HuggingFace path like 'hf://kyutai/tts-voices/...'. Default is 'jean'.",
    )
    pocket_tts_sample_rate: int = option(
        16000,
        "Output sample rate in Hz for Pocket TTS. Pocket TTS uses 24kHz internally but will be resampled to this rate to match the audio output. Default is 16000 to match the pipeline's audio streamer.",
    )
    pocket_tts_blocksize: int = option(
        512, "Size of audio blocks to yield for streaming in Pocket TTS. Default is 512."
    )
    pocket_tts_max_tokens: int = option(
        50, "Maximum number of tokens to generate per sentence in Pocket TTS. Default is 50."
    )
    pocket_tts_language: str = option("english", "PocketTTS language/model configuration to load.")
    pocket_tts_model_name: str | None = option(
        None,
        "Optional Farsi model selection. Use 'mehdi-hf/pocket-tts-farsi-v2' for Persian with automatic phoneme conversion. Overrides pocket_tts_language.",
    )
    pocket_tts_temperature: float | None = option(
        None, "Sampling temperature. Uses the model config default when unset, 0.3 for Farsi v2."
    )
    pocket_tts_eos_threshold: float | None = option(
        None, "End-of-speech threshold. Defaults to -2 for Farsi v2 and the Pocket TTS default for other models."
    )
