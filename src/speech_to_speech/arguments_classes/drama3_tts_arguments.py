from dataclasses import dataclass
from typing import Optional

from speech_to_speech.arguments_classes._fields import option


@dataclass
class Drama3TTSHandlerArguments:
    drama3_base_url: str = option(
        "http://localhost:8000/v1", "SGLang Omni server URL, including /v1, serving Fish Audio Drama-3."
    )
    drama3_api_key: Optional[str] = option(None, "Optional bearer token. Defaults to DRAMA3_API_KEY.")
    drama3_model: str = option("fishaudio/drama-3", "Drama-3 model identifier served by SGLang Omni.")
    drama3_ref_audio: Optional[str] = option(
        None, "Local reference audio file for voice cloning. Requires --drama3_ref_text."
    )
    drama3_ref_text: Optional[str] = option(None, "Transcript of --drama3_ref_audio.")
    drama3_timeout: float = option(300.0, "Total timeout in seconds for each speech request, including startup warmup.")
    drama3_blocksize: int = option(512, "Pipeline output chunk size in 16 kHz samples.")
    drama3_gen_temperature: float = option(1.0, "Drama-3 sampling temperature.")
    drama3_gen_top_p: float = option(0.9, "Drama-3 nucleus sampling probability.")
    drama3_gen_top_k: int = option(
        4097, "Sampling candidate count. The default retains every semantic code, matching the official Space."
    )
