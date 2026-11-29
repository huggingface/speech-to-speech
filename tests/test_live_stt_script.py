"""Tests for the live speech-to-text script's argument handling.

``scripts/live_stt.py`` composes three argument sources -- its own options, the VAD
options and the selected STT backend's options -- the way the main CLI does. The parse
step is what broke first in development (the parser returns a variable number of objects
depending on how many non-dataclass arguments it carries), so it is pinned here.

The script is not an installed module, so it is loaded from its path. No audio device,
model or accelerator is touched: only parsing is exercised.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "live_stt.py"


@pytest.fixture(scope="module")
def live_stt():
    spec = importlib.util.spec_from_file_location("live_stt_script", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["live_stt_script"] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop("live_stt_script", None)


def test_output_is_accepted_positionally(live_stt):
    """The one argument every run needs reads better without a flag."""
    script_args, _, _, _ = live_stt.parse_arguments(["out.txt"])

    assert script_args.output == "out.txt"


def test_output_is_also_accepted_as_a_flag(live_stt):
    script_args, _, _, _ = live_stt.parse_arguments(["--output", "out.txt"])

    assert script_args.output == "out.txt"


def test_a_missing_output_is_rejected(live_stt):
    with pytest.raises(SystemExit):
        live_stt.parse_arguments(["--stt", "hailo-whisper"])


def test_the_selected_backend_decides_which_options_parse(live_stt):
    """Backend-specific flags must reach that backend's config, as in the main CLI."""
    _, _, stt_config, spec = live_stt.parse_arguments(
        ["out.txt", "--stt", "hailo-whisper", "--hailo_whisper_model_name", "base"]
    )

    assert spec.name == "hailo-whisper"
    assert stt_config.hailo_whisper_model_name == "base"


def test_another_backend_is_selectable(live_stt):
    _, _, stt_config, spec = live_stt.parse_arguments(["out.txt", "--stt", "faster-whisper"])

    assert spec.name == "faster-whisper"
    assert stt_config.faster_whisper_stt_model_name == "tiny.en"


def test_vad_options_parse_alongside_the_backend(live_stt):
    _, vad_args, _, _ = live_stt.parse_arguments(["out.txt", "--no_smart_turn", "--speech_pad_ms", "250"])

    assert vad_args.smart_turn is False
    assert vad_args.speech_pad_ms == 250


def test_script_defaults(live_stt):
    script_args, _, _, spec = live_stt.parse_arguments(["out.txt"])

    assert spec.name == "hailo-whisper"
    assert script_args.timestamps is False
    assert script_args.input_device is None
