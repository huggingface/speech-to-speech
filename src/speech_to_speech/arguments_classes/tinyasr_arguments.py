from dataclasses import dataclass

from speech_to_speech.arguments_classes._fields import option


@dataclass
class TinyASRSTTHandlerArguments:
    """Configuration for the bundled TinyASR native decoder."""

    tinyasr_lib_path: str | None = option(None, "Path to libtinyasr.so or libtinyasr.dylib.")
    tinyasr_model_path: str | None = option(None, "Path to one decompressed TinyASR .tzf language pack.")
    tinyasr_vad_path: str | None = option(None, "Path to the Silero ONNX bytes required by TinyASR model loading.")
    tinyasr_language: str = option("en", "One language code present in the selected TinyASR language pack.")
    tinyasr_beam_size: int = option(2, "TinyASR full-context beam width; 1 is fastest.")
    tinyasr_num_threads: int = option(1, "Native TinyASR worker threads per concurrent decoder.")
    tinyasr_max_concurrent_decodes: int = option(4, "Maximum concurrent TinyASR decodes across pipeline slots.")
