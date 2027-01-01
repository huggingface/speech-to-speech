from dataclasses import dataclass

from speech_to_speech.arguments_classes._fields import option


@dataclass
class GatedVADArguments:
    """Optional local audio filtering and main-speaker verification settings."""

    denoiser_library_path: str | None = option(
        None, "Path to the Hush native library. Defaults to the bundled assets/lib library."
    )
    denoiser_model_path: str | None = option(
        None, "Path to a Hush ONNX bundle or a directory containing one."
    )
    denoiser_strength: float = option(0.85, "Hush suppression strength from 0 (gentle) to 1 (maximum).")
    speaker_model_path: str | None = option(None, "Path to the WeSpeaker ResNet34-LM ONNX model.")
    enrollment_wav_path: str | None = option(None, "Optional clean 16 kHz mono enrollment WAV for speaker verification.")
    speaker_threshold: float = option(0.65, "Minimum cosine similarity for accepting the enrolled speaker.")
    auto_lock_first_speaker: bool = option(True, "Enroll the first sufficiently long utterance for this session.")
    speaker_min_enroll_seconds: float = option(1.0, "Minimum utterance duration for dynamic speaker enrollment.")
    enable_visual_gate: bool = option(False, "Enable the no-op visual engagement hook for a future pose sidecar.")
