from dataclasses import dataclass
from typing import Literal, Optional

from speech_to_speech.arguments_classes._fields import option


@dataclass
class OmniVoiceTTSHandlerArguments:
    omnivoice_model_name: str = option(
        "k2-fsa/OmniVoice", "OmniVoice Hugging Face model ID or local path. Default is 'k2-fsa/OmniVoice'."
    )
    omnivoice_device: str = option(
        "auto",
        "Device passed to OmniVoice: 'auto', 'cuda', 'cuda:0', 'npu', 'xpu', 'mps', or 'cpu'. Default is 'auto'.",
    )
    omnivoice_dtype: Literal["float16", "bfloat16", "float32"] = option(
        "float16", "Torch dtype for OmniVoice inference: 'float16', 'bfloat16', or 'float32'. Default is 'float16'."
    )
    omnivoice_ref_audio: Optional[str] = option(
        None, "Reference audio path for voice cloning. Requires --omnivoice_ref_text."
    )
    omnivoice_ref_text: Optional[str] = option(None, "Transcript of --omnivoice_ref_audio for voice cloning.")
    omnivoice_voice_clone_prompt: Optional[str] = option(
        None, "Saved OmniVoice VoiceClonePrompt path. Replaces --omnivoice_ref_audio and --omnivoice_ref_text."
    )
    omnivoice_ref_voices_dir: Optional[str] = option(
        None,
        "Directory of per-language references named <language>.wav with a matching <language>.txt "
        "transcript (e.g. fr.wav + fr.txt). Each utterance clones the reference for its language (exact code, "
        "then base language) and falls back to the default voice.",
    )
    omnivoice_instruct: Optional[str] = option(
        None, "Voice-design instruction. Leave unset for auto voice or voice cloning."
    )
    omnivoice_language: Optional[str] = option(
        None, "Optional target language name or code. When unset, the per-utterance pipeline language is used."
    )
    omnivoice_num_steps: int = option(32, "Number of OmniVoice diffusion decoding steps. Default is 32.")
    omnivoice_speed: float = option(1.0, "Speaking-speed factor (>1 faster, <1 slower). Default is 1.0.")
    omnivoice_blocksize: int = option(512, "Audio output block size in 16 kHz samples. Default is 512.")
