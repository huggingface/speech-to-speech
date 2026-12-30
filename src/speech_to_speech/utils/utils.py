from __future__ import annotations

import base64
import io
import uuid
import wave
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from openai.types.realtime.realtime_response_create_params import RealtimeResponseCreateParams


def audio_to_wav_base64(audio: np.ndarray, sample_rate: int) -> str:
    """Encode a mono 16-bit WAV payload without touching the filesystem."""
    audio_array = np.asarray(audio)
    if audio_array.ndim > 1:
        audio_array = np.mean(audio_array, axis=1)
    if np.issubdtype(audio_array.dtype, np.floating):
        pcm = (np.clip(audio_array, -1.0, 1.0) * 32767.0).astype("<i2")
    else:
        pcm = np.clip(audio_array, -32768, 32767).astype("<i2")

    with io.BytesIO() as wav_io:
        with wave.open(wav_io, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(pcm.tobytes())
        return base64.b64encode(wav_io.getvalue()).decode("ascii")


def response_wants_audio(response: RealtimeResponseCreateParams | None) -> bool:
    """Whether a response should produce audio (and audio events) vs. text only.

    Mirrors the OpenAI realtime semantics for ``output_modalities``: an absent
    value (``None``) or an empty list, or an explicit ``"audio"`` entry means
    audio; a non-empty list without ``"audio"`` (e.g. ``["text"]``) means text
    only.
    """
    if response is None:
        return True
    mods = response.output_modalities
    return not mods or "audio" in mods


def is_out_of_band(response: RealtimeResponseCreateParams | None) -> bool:
    """Whether a response is *out-of-band* (``conversation="none"``).

    Out-of-band responses are generated against a temporary context and are
    never threaded into the default conversation: their ``input`` (if any)
    seeds a throwaway chat, their assistant output is not committed back, and
    their ``conversation_id`` is reported as ``null``. Any other ``conversation``
    value (``"auto"``, ``None``, or an arbitrary id) is treated as in-band.
    """
    return response is not None and response.conversation == "none"


def next_power_of_2(x: int) -> int:
    return 1 if x == 0 else 2 ** (x - 1).bit_length()


def is_npu_available() -> bool:
    """Whether an Ascend NPU is available through a ``torch_npu`` build.

    ``torch.npu`` only exists once ``torch_npu`` has been imported, so the import
    is attempted lazily here and stays invisible to CUDA/MPS/CPU-only installs.
    """
    import torch

    if not hasattr(torch, "npu"):
        try:
            import torch_npu  # noqa: F401
        except ImportError:
            return False
    npu = getattr(torch, "npu", None)
    return npu is not None and bool(npu.is_available())


# Device types a plain PyTorch model can run on, in ``auto`` preference order.
TORCH_DEVICES = ("cuda", "npu", "xpu", "mps", "cpu")


def _is_device_available(device_type: str) -> bool:
    # torch is imported here rather than at module level: this module is also
    # used by lightweight paths (CLI, Realtime API, LLM helpers) that never
    # touch a device, and importing torch costs seconds.
    import torch

    if device_type == "cuda":
        return torch.cuda.is_available()
    if device_type == "npu":
        return is_npu_available()
    if device_type == "xpu":
        return hasattr(torch, "xpu") and torch.xpu.is_available()
    if device_type == "mps":
        return torch.backends.mps.is_available()
    return device_type == "cpu"


def validate_device(device: str, supported: Sequence[str], component: str) -> None:
    """Raise unless ``device`` is ``auto`` or one of the ``supported`` device types (``cuda:1`` counts as ``cuda``)."""
    if device != "auto" and device.split(":", 1)[0] not in supported:
        raise ValueError(f"{component} supports device 'auto' or one of: {', '.join(supported)}; got {device!r}.")


def resolve_device(device: str, supported: Sequence[str], component: str) -> str:
    """Turn ``auto`` into the first available of ``supported``; keep an explicit choice if its type is available."""
    validate_device(device, supported, component)
    if device != "auto":
        if _is_device_available(device.split(":", 1)[0]):
            return device
        available = [device_type for device_type in supported if _is_device_available(device_type)]
        hint = f"use 'auto' or one of: {', '.join(available)}" if available else "none of its supported devices is"
        raise ValueError(f"{component}: device {device!r} is not available on this machine; {hint}.")
    for device_type in supported:
        if _is_device_available(device_type):
            return device_type
    raise ValueError(f"{component} found none of its supported devices available: {', '.join(supported)}.")


def _generate_id(prefix: str) -> str:
    suffix = uuid.uuid4().hex
    if prefix == "call":
        # LiveKit Realtime clients shorten call IDs longer than 32 characters.
        suffix = suffix[:27]
    return f"{prefix}_{suffix}"


def int2float(sound: np.ndarray) -> np.ndarray:
    """
    Taken from https://github.com/snakers4/silero-vad
    """

    abs_max = np.abs(sound).max(initial=0)
    sound = sound.astype("float32")
    if abs_max > 0:
        sound *= 1 / 32768
    sound = sound.squeeze()  # depends on the use case
    return sound
