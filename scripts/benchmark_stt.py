"""
STT Benchmarking Script

This script benchmarks different Speech-to-Text (STT) handlers to compare their performance.
Measures: inference time, warmup time, memory usage, and transcription quality.

Usage:
    python benchmark_stt.py --audio_file path/to/audio.wav --iterations 10
    python benchmark_stt.py --audio_file path/to/audio.wav --handlers whisper mlx-audio-whisper
"""

import argparse
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import soundfile as sf

from speech_to_speech.pipeline.messages import Transcription, TranscriptionFailure, VADAudio

if __package__:
    from .benchmark_common import BenchmarkMeasurements, benchmark_backend, metric_summary, print_report, save_results
else:
    from benchmark_common import BenchmarkMeasurements, benchmark_backend, metric_summary, print_report, save_results


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


PRESETS = {
    "whisper": {"model_name": "distil-whisper/distil-large-v3", "device": "cuda", "torch_dtype": "float16"},
    "whisper-mlx": {"model_name": "large-v3", "device": "mps"},
    "mlx-audio-whisper": {"model_name": "mlx-community/whisper-large-v3-turbo"},
    "faster-whisper": {"model_name": "large-v3", "device": "auto", "compute_type": "float16"},
    "parakeet-tdt": {"device": "mps", "enable_live_transcription": False},
    "parakeet-tdt-progressive": {
        "device": "mps",
        "enable_live_transcription": True,
        "live_transcription_update_interval": 0.25,
    },
}


class BenchmarkResult(BenchmarkMeasurements):
    """Stores benchmark results for a single STT handler."""

    def __init__(self, handler_name: str):
        super().__init__(handler_name)
        self.time_to_first_token: list[float] = []
        self.transcriptions: list[str] = []

    def add_inference(self, time_taken: float, transcription: Any, ttft: Optional[float] = None):
        self.inference_times.append(time_taken)
        self.transcriptions.append(transcription)
        if ttft is not None:
            self.time_to_first_token.append(ttft)

    def get_stats(self) -> Dict[str, Any]:
        stats = super().get_stats()
        if self.inference_times:
            stats["sample_transcription"] = self.transcriptions[0] if self.transcriptions else None
            stats.update(metric_summary("time_to_first_token", self.time_to_first_token))
        return stats


def load_audio(audio_path: str) -> np.ndarray:
    """Load audio file and return as numpy array."""
    logger.info(f"Loading audio from: {audio_path}")
    audio, sample_rate = sf.read(audio_path)

    # Convert to mono if stereo
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)

    # Resample to 16kHz if needed (most whisper models expect 16kHz)
    if sample_rate != 16000:
        logger.warning(f"Audio sample rate is {sample_rate}Hz, resampling to 16000Hz")
        try:
            import librosa

            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
        except ImportError:
            logger.error("librosa not installed. Please install it with: pip install librosa")
            logger.error("Attempting scipy resampling as fallback...")
            from scipy import signal

            # Calculate resampling ratio
            num_samples = int(len(audio) * 16000 / sample_rate)
            audio = signal.resample(audio, num_samples)

    return audio.astype(np.float32)


def benchmark_handler(
    handler_name: str, audio: np.ndarray, iterations: int, handler_kwargs: Optional[Dict[str, Any]] = None
) -> BenchmarkResult:
    """Benchmark a single STT handler."""
    logger.info(f"Benchmarking {handler_name}...")
    result = BenchmarkResult(handler_name)

    try:
        if handler_name not in PRESETS and handler_name != "moonshine":
            raise ValueError(f"Unknown handler: {handler_name}")
        config = handler_kwargs or PRESETS.get(handler_name, {})
        start_setup = time.perf_counter()
        with benchmark_backend("stt", handler_name, config) as handler:
            result.warmup_time = time.perf_counter() - start_setup

            # Warmup is done in handler setup
            logger.info(f"Handler {handler_name} initialized and warmed up")

            # Additional warmup on the actual audio (excluded from timings)
            for _ in handler.process(VADAudio(audio=audio)):
                pass

            # Run benchmark iterations
            for i in range(iterations):
                logger.info(f"Iteration {i + 1}/{iterations} for {handler_name}")

                start_time = time.perf_counter()

                # Process audio
                transcription = None
                time_to_first_token = None
                first_output = True

                for output in handler.process(VADAudio(audio=audio)):
                    # Measure time to first token
                    if first_output:
                        time_to_first_token = time.perf_counter() - start_time
                        first_output = False

                    if isinstance(output, TranscriptionFailure):
                        raise RuntimeError(output.message)
                    if isinstance(output, Transcription):
                        transcription = output.text
                    elif handler_name == "moonshine":
                        transcription = output[0]

                end_time = time.perf_counter()

                time_taken = end_time - start_time
                result.add_inference(time_taken, transcription, time_to_first_token)

                ttft_str = f", TTFT: {time_to_first_token:.4f}s" if time_to_first_token else ""
                text_preview = str(transcription)[:50] if transcription is not None else "(none)"
                logger.info(f"  Time: {time_taken:.4f}s{ttft_str}, Text: {text_preview}...")

    except Exception as e:
        logger.error(f"Error benchmarking {handler_name}: {e}", exc_info=True)
        result.add_error(str(e))

    return result


def print_details(stats):
    # Print time to first token stats if available
    if "avg_time_to_first_token" in stats:
        print("\n  Time to First Token:")
        print(f"    Avg TTFT:           {stats['avg_time_to_first_token']:.4f}s")
        print(f"    Min TTFT:           {stats['min_time_to_first_token']:.4f}s")
        print(f"    Max TTFT:           {stats['max_time_to_first_token']:.4f}s")
        print(f"    Std TTFT:           {stats['std_time_to_first_token']:.4f}s")

    print(f"\n  Total Iterations:     {stats['total_iterations']}")
    print(f"  Sample Transcription: {stats['sample_transcription']}")


def print_results(results):
    print_report(results, "BENCHMARK RESULTS", print_details)


def main():
    parser = argparse.ArgumentParser(description="Benchmark STT handlers")
    parser.add_argument("--audio_file", type=str, required=True, help="Path to audio file for benchmarking")
    parser.add_argument(
        "--handlers",
        nargs="+",
        default=[
            "whisper",
            "whisper-mlx",
            "mlx-audio-whisper",
            "faster-whisper",
            "parakeet-tdt",
            "parakeet-tdt-progressive",
        ],
        help="List of handlers to benchmark (default: all)",
    )
    parser.add_argument("--iterations", type=int, default=5, help="Number of iterations per handler (default: 5)")
    parser.add_argument(
        "--output",
        type=str,
        default="stt_benchmark_results.json",
        help="Output JSON file for results (default: stt_benchmark_results.json)",
    )

    args = parser.parse_args()

    # Validate audio file exists
    if not Path(args.audio_file).exists():
        logger.error(f"Audio file not found: {args.audio_file}")
        return

    # Load audio
    audio = load_audio(args.audio_file)
    logger.info(f"Audio loaded: {len(audio)} samples, {len(audio) / 16000:.2f}s duration")

    # Run benchmarks
    results = []
    for handler_name in args.handlers:
        result = benchmark_handler(handler_name, audio, args.iterations)
        results.append(result)

    # Print and save results
    print_results(results)
    save_results(results, args.output)

    logger.info("Benchmarking complete!")


if __name__ == "__main__":
    main()
