from dataclasses import dataclass, field

from speech_to_speech.arguments_classes._fields import option


@dataclass
class VADHandlerArguments:
    vad: str = field(
        default="silero",
        metadata={
            "choices": ("silero", "firered"),
            "help": "Voice activity detector. Default is silero. firered requires the optional "
            "fireredvad extra and --vad_firered_model_dir pointing at Stream-VAD weights.",
        },
    )
    vad_firered_model_dir: str | None = option(
        None, "Directory of FireRed Stream-VAD weights (contains cmvn.ark). Required when --vad firered."
    )
    vad_firered_use_gpu: bool = option(False, "Run FireRedVAD on GPU. Default is False.")
    thresh: float = option(
        0.6,
        "The threshold value for voice activity detection (VAD). Values typically range from 0 to 1, with higher values requiring higher confidence in speech detection.",
    )
    sample_rate: int = option(
        16000, "The sample rate of the audio in Hertz. Default is 16000 Hz, which is a common setting for voice audio."
    )
    min_silence_ms: int = option(
        64,
        "Minimum length of silence intervals to be used for segmenting speech. Measured in milliseconds. Default is 64 ms.",
    )
    min_speech_ms: int = option(
        384,
        "Minimum length of speech segments to be considered valid speech. Measured in milliseconds. Default is 384 ms.",
    )
    barge_in_ms: int = option(
        0,
        "min_speech_ms to use while the assistant is speaking (including buffered playback) to interrupt it. "
        "When min_confident_speech_ms is set, this replaces the ordinary-speech term; use barge_in_min_confident_speech_ms "
        "to raise the confident-speech term during playback. 0 keeps min_speech_ms. Default is 0.",
    )
    min_speech_continuation_ms: int = option(
        192,
        "Hysteresis threshold (ms of active speech) for accepting speech that continues a reopenable turn (soft-ended, uncommitted, within the reopen window). Set to 0 to disable the split and use min_speech_ms. Clamped to [100, min_speech_ms]. New turns require min_speech_ms, and barge-ins use barge_in_ms when set. Default and recommended: 192 with min_speech_ms 384.",
    )
    confident_thresh: float = option(
        0.9,
        "Speech probability at or above which a chunk counts as confident speech. Only used when "
        "min_confident_speech_ms is set. Silero only.",
    )
    min_confident_speech_ms: int = option(
        0,
        "When greater than 0, a new turn opens on a score instead of on min_speech_ms alone: "
        "confident speech divided by this value, plus the remaining active speech divided by "
        "min_speech_ms, must reach 1. Lets a short, clearly spoken reply open a turn while "
        "min_speech_ms is raised against low-confidence noise. Default 0 keeps the plain rule.",
    )
    idle_after_s: float = option(
        0.0,
        "When greater than 0, new turns that start more than this many seconds after the last "
        "accepted speech or finished assistant response use idle_min_speech_ms and "
        "idle_min_confident_speech_ms instead. Requires min_confident_speech_ms.",
    )
    idle_min_speech_ms: int = option(
        0, "min_speech_ms to use for a new turn after idle_after_s. 0 keeps min_speech_ms."
    )
    idle_min_confident_speech_ms: int = option(
        0, "min_confident_speech_ms to use for a new turn after idle_after_s. 0 keeps min_confident_speech_ms."
    )
    max_speech_ms: float = option(
        float("inf"),
        "Maximum length of one speech segment, in ms. A longer segment is discarded (logged at INFO), not split. Default is infinite (no limit).",
    )
    speech_pad_ms: int = option(
        500,
        "Amount of audio retained before VAD triggers and prepended to detected speech segments. Once speech is detected, audio continues to be kept until VAD declares the segment done. Measured in milliseconds. Default is 500 ms.",
    )
    audio_enhancement: bool = option(
        False, "improves sound quality by applying techniques like noise reduction and equalization. Default is False."
    )
    enable_realtime_transcription: bool = option(
        False, "Enable progressive audio release for live transcription during speech. Default is False."
    )
    realtime_processing_pause: float = option(
        0.5, "Interval (in seconds) for releasing progressive audio chunks during speech. Default is 0.5s."
    )
    speculative_reopen_ms: int = option(
        800,
        "Output grace (ms) from turn finalization when Smart Turn reports complete, is disabled, "
        "or fails. The first assistant text waits until this grace expires before it can be sent to TTS. "
        "Default is 800 ms.",
    )
    unanswered_reopen_ms: int = option(
        7000,
        "Streamed-audio time limit (ms) for reopening an uncommitted, soft-ended turn when speech resumes. "
        "The effective limit is at least --speculative_reopen_ms and, with Smart Turn enabled, at least "
        "--smart_turn_max_wait_ms. It can extend beyond the output grace. Default is 7000 ms.",
    )
    short_segment_merge_ms: int = option(
        0,
        "When greater than 0, adjacent VAD segments below min_speech_ms are held and stitched for this many milliseconds before being discarded. Fragments shorter than 100 ms of active speech are never held. Useful with very low min_silence_ms values.",
    )
    smart_turn: bool = option(
        True,
        "Use the selected turn classifier after VAD finalizes a Realtime turn to choose how long assistant output remains speculative. Enabled by default; pass --no_smart_turn to disable it.",
    )
    smart_turn_model_path: str | None = option(
        None,
        "Local checkpoint directory (required for Jev) or Smart Turn ONNX file (defaults to the v3.2 CPU download).",
    )
    smart_turn_threshold: float = option(
        0.5,
        "Smart Turn completion probability threshold. Higher values wait more readily on ambiguous pauses. Default is 0.5.",
    )
    smart_turn_max_wait_ms: int = option(
        2000,
        "Output grace (ms) from turn finalization when Smart Turn reports incomplete. "
        "The first assistant text waits until this grace expires before it can be sent to TTS. "
        "Default is 2000 ms.",
    )
    smart_turn_incomplete_delay_ms: int = option(
        600,
        "Extra delay (ms) before processing final speech input when Smart Turn reports incomplete. "
        "It starts with the output grace and is capped by --smart_turn_max_wait_ms. "
        "Default is 600 ms.",
    )
    smart_turn_cpu_count: int = option(
        1, "Number of CPU threads ONNX Runtime may use for each Smart Turn inference. Default is 1."
    )
    barge_in_min_confident_speech_ms: int = option(
        0,
        "min_confident_speech_ms to use while the assistant is speaking (including buffered playback). "
        "Requires min_confident_speech_ms > 0. 0 keeps min_confident_speech_ms. Default is 0.",
    )
    smart_turn_backend: str = field(
        default="smart-turn",
        metadata={
            "choices": ("smart-turn", "jev"),
            "help": "Turn completion classifier. Use Smart Turn v3.2 (default) or a local Qwen-Audio-Jev Tiny checkpoint.",
        },
    )
