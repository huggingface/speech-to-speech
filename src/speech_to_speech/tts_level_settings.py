"""Shared limits for the optional speech leveler, without importing the audio runtime."""

DEFAULT_ATTACK_MS = 100.0
DEFAULT_RELEASE_MS = 100.0
DEFAULT_MAX_GAIN_DB = 9.0

TTS_LEVEL_RANGES = {
    "tts_level_target_db": (-50, -1, "dBFS"),
    "tts_level_max_gain_db": (0, 9, "dB"),
    "tts_level_attack_ms": (1, 10_000, "ms"),
    "tts_level_release_ms": (1, 10_000, "ms"),
}


def level_error(name: str, value: float | None) -> str | None:
    if name == "tts_level_target_db" and value is None:
        return None
    low, high, unit = TTS_LEVEL_RANGES[name]
    if isinstance(value, bool) or value is None or not low <= value <= high:
        return f"{name} must be between {low} and {high} {unit}."
    return None
