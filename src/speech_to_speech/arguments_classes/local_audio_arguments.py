from dataclasses import dataclass, field
from typing import Optional

from speech_to_speech.arguments_classes._fields import option


@dataclass
class LocalAudioArguments:
    verbose: bool = option(False, "Show backend transcripts, routine logs, tool details, and Realtime events.")
    local_audio_tool_module: Optional[str] = field(
        default=None,
        metadata={
            "help": "Importable module defining TOOLS and async execute_tool(name, arguments).",
            "aliases": ["--tool-module"],
        },
    )
    local_audio_input_device: Optional[int] = option(
        None, "Optional sounddevice input device index used by the local command."
    )
    local_audio_output_device: Optional[int] = option(
        None, "Optional sounddevice output device index used by the local command."
    )
    local_audio_chunk_size: int = option(
        1024, "Microphone and speaker callback block size in samples. Default is 1024."
    )
    local_audio_playback_buffer_ms: Optional[float] = field(
        default=None,
        metadata={
            "help": (
                "Audio to buffer before local playback starts, in milliseconds. "
                "Defaults to 196 for OpenAI-compatible TTS and 0 otherwise."
            ),
            "aliases": ["--playback-buffer-ms"],
        },
    )
    local_audio_block_mic_during_playback: bool = option(
        False, "Pause local microphone capture while audio is playing. Disabled by default so barge-in works."
    )
    local_audio_vad_threshold: Optional[float] = option(
        None, "Session VAD threshold from 0 to 1 sent by the local client. Defaults to the server's --thresh."
    )
    local_audio_interrupt_response: bool = option(
        True,
        "Let user speech cancel the active response and clear queued local playback. When false, the "
        "microphone stays open and speech is still transcribed. Default is true.",
    )
    local_audio_echo_cancellation: bool = field(
        default=False,
        metadata={
            "help": (
                "Remove speaker playback from the local microphone so voice barge-in works on speakers. "
                "Not needed with headphones or a headset."
            ),
            "aliases": ["--echo-cancellation"],
        },
    )
    local_audio_print_json: bool = option(
        False, "Print raw Realtime events received by the packaged local audio client."
    )
