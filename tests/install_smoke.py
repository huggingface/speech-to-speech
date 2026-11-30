from __future__ import annotations

import importlib
import importlib.metadata as metadata
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path


def _require_modules(modules: list[str]) -> None:
    missing = [module for module in modules if importlib.util.find_spec(module) is None]
    if missing:
        raise RuntimeError(f"Missing expected install-time modules: {', '.join(missing)}")


def _run_installed_cli_help() -> None:
    retired = {"--recv_host", "--send_host", "--ws_host", "--ws_port"}
    for command, expected, forbidden in (
        ([], ("serve", "talk", "local"), retired),
        (["serve"], ("--host", "--port", "--stt", "--llm_backend", "--tts"), retired),
        (["talk"], ("--url",), {"--host", "--port", "--base-url", "--websocket-base-url"}),
        (["local"], ("--local_audio_input_device",), set()),
    ):
        output = subprocess.check_output(
            ["speech-to-speech", *command, "--help"], env={**os.environ, "OPENAI_API_KEY": ""}, text=True
        )
        flags = set(re.findall(r"(?<!\S)--[\w-]+", output))
        assert not flags.intersection(forbidden), f"{command} help exposes {flags & forbidden}"
        for token in expected:
            assert token in output, f"{command} help missing {token}"


def _validate_installed_defaults() -> None:
    import speech_to_speech
    from speech_to_speech.s2s_pipeline import parse_arguments

    args = parse_arguments(["--qwen3_tts_ref_audio="])
    assert args.llm_backend.config["model_name"] == (
        "mlx-community/Qwen3.5-4B-4bit" if sys.platform == "darwin" else "Qwen/Qwen3.5-4B"
    )
    assert "api_key" not in args.llm_backend.config
    assert args.tts_backend.config["ref_audio"] == ""
    assert args.tts_backend.config["speaker"] == "Aiden"
    assert args.tts_backend.config["model_name"] == "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
    assert (Path(speech_to_speech.__file__).parent / "TTS" / "ref_audio.wav").is_file()


def _validate_runtime_dependency_imports() -> None:
    from speech_to_speech.api.openai_realtime.audio_client import RealtimeAudioClient
    from speech_to_speech.api.openai_realtime.server import RealtimeServer

    assert RealtimeAudioClient is not None and RealtimeServer is not None
    for module in (
        "speech_to_speech.LLM.language_model",
        "speech_to_speech.STT.parakeet_tdt_handler",
        "speech_to_speech.TTS.qwen3_tts_handler",
        "speech_to_speech.VAD.vad_handler",
        "uvicorn.protocols.websockets.websockets_impl",
        "transformers.models.nemotron3_diarization.modeling_nemotron3_diarization",
    ):
        importlib.import_module(module)
    if sys.platform == "darwin":
        importlib.import_module("mlx_audio.tts.models.qwen3_tts")
    else:
        importlib.import_module("faster_qwen3_tts")
    if os.environ.get("SPEECH_TO_SPEECH_SMOKE_EXTRA") == "omnivoice":
        omnivoice = importlib.import_module("omnivoice")
        assert omnivoice.OmniVoice is not None
        assert omnivoice.VoiceClonePrompt is not None


def _validate_darwin_dependency_pins() -> None:
    expected_versions = {
        "miniaudio": "1.61",
        "mlx": "0.32.3",
        "mlx-audio": "0.4.7",
        "mlx-lm": "0.31.3",
        "mlx-metal": "0.32.3",
        "sounddevice": "0.5.3",
        "transformers": "5.18.0",
    }
    mismatches = []
    for package_name, expected_version in expected_versions.items():
        actual_version = metadata.version(package_name)
        if actual_version != expected_version:
            mismatches.append(f"{package_name}=={actual_version} (expected {expected_version})")

    numpy_version = metadata.version("numpy")
    numpy_version_parts = tuple(int(part) for part in numpy_version.split(".")[:3])
    if numpy_version_parts >= (2, 4, 4):
        mismatches.append(f"numpy=={numpy_version} (expected <2.4.4 on macOS)")

    if mismatches:
        raise RuntimeError("Unexpected macOS dependency versions: " + ", ".join(mismatches))


def main() -> None:
    required_modules = [
        "fastapi",
        "huggingface_hub",
        "librosa",
        "lingua",
        "onnxruntime",
        "openai",
        "PIL",
        "scipy",
        "sounddevice",
        "torch",
        "torchaudio",
        "transformers",
        "uvicorn",
        "websockets",
    ]
    if sys.platform == "darwin":
        required_modules.extend(["miniaudio", "mlx", "mlx_audio", "mlx_lm", "soundfile"])
    else:
        required_modules.extend(["faster_qwen3_tts", "nano_parakeet"])
    if os.environ.get("SPEECH_TO_SPEECH_SMOKE_EXTRA") == "omnivoice":
        required_modules.append("omnivoice")

    _require_modules(required_modules)
    if sys.platform == "darwin":
        _validate_darwin_dependency_pins()
    _run_installed_cli_help()
    _validate_installed_defaults()
    _validate_runtime_dependency_imports()
    print("speech-to-speech installed package smoke test passed")


if __name__ == "__main__":
    main()
