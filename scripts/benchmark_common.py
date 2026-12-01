"""Construction and reporting shared by the standalone benchmark scripts."""

import json
import logging
import time
from contextlib import contextmanager
from queue import Queue
from threading import Event

import numpy as np

from speech_to_speech.backend_registry import (
    STT_BACKENDS,
    TTS_BACKENDS,
    BackendSelection,
    HandlerContext,
    create_backend_handler,
)
from speech_to_speech.pipeline.cancel_scope import CancelScope
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker


def _make_handler(kind, name, config, stop_event):
    if kind == "stt" and name == "moonshine":
        from archive.STT.moonshine_handler import MoonshineSTTHandler

        return MoonshineSTTHandler(stop_event, queue_in=Queue(), queue_out=Queue())

    registry = STT_BACKENDS if kind == "stt" else TTS_BACKENDS
    aliases = {"pocket_tts": "pocket", "parakeet-tdt-progressive": "parakeet-tdt"}
    selection = BackendSelection(registry[aliases.get(name, name)], config)
    context = HandlerContext(
        stop_event=stop_event,
        queue_in=Queue(),
        queue_out=Queue(),
        text_output_queue=Queue(),
        should_listen=Event(),
        cancel_scope=CancelScope(),
        speculative_turns=SpeculativeTurnTracker(),
        pipeline_index=0,
        sample_rate=16000,
        enable_live_transcription=config.get("enable_live_transcription", False),
        live_transcription_update_interval=config.get("live_transcription_update_interval", 0.5),
    )
    return create_backend_handler(selection, context)


@contextmanager
def benchmark_backend(kind, name, config):
    stop = Event()
    handler = _make_handler(kind, name, config, stop)
    try:
        yield handler
    finally:
        stop.set()
        handler.cleanup()


def metric_summary(name, samples):
    if not samples:
        return {}
    return {
        f"avg_{name}": float(np.mean(samples)),
        f"min_{name}": float(np.min(samples)),
        f"max_{name}": float(np.max(samples)),
        f"std_{name}": float(np.std(samples)),
    }


class BenchmarkMeasurements:
    def __init__(self, handler_name: str):
        self.handler_name = handler_name
        self.warmup_time = 0.0
        self.inference_times: list[float] = []
        self.errors: list[str] = []

    def add_error(self, error: str):
        self.errors.append(error)

    def get_stats(self):
        stats = {"handler": self.handler_name, "errors": self.errors}
        if not self.inference_times:
            return {**stats, "status": "failed"}
        return {
            **stats,
            "warmup_time": self.warmup_time,
            "total_iterations": len(self.inference_times),
            **metric_summary("inference_time", self.inference_times),
        }


def save_results(results, output_file):
    data = {"results": [r.get_stats() for r in results], "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(output_file, "w") as file:
        json.dump(data, file, indent=2)
    logging.info("Results saved to: %s", output_file)


def print_report(results, title, print_details):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    for result in results:
        stats = result.get_stats()
        print(f"\nHandler: {stats['handler']}")
        print("-" * 80)
        if stats.get("status") == "failed":
            print("  Status: FAILED")
            print(f"  Errors: {stats['errors']}")
            continue

        print(f"  Warmup Time:          {stats['warmup_time']:.4f}s")
        print(f"  Avg Inference Time:   {stats['avg_inference_time']:.4f}s")
        print(f"  Min Inference Time:   {stats['min_inference_time']:.4f}s")
        print(f"  Max Inference Time:   {stats['max_inference_time']:.4f}s")
        print(f"  Std Deviation:        {stats['std_inference_time']:.4f}s")
        print_details(stats)
        if stats["errors"]:
            print(f"  Errors: {stats['errors']}")

    print("\n" + "=" * 80)
    print("COMPARISON (Average Inference Time)")
    print("=" * 80)
    successful = sorted((r for r in results if r.inference_times), key=lambda r: np.mean(r.inference_times))
    for result in successful:
        avg = np.mean(result.inference_times)
        speedup = avg / np.mean(successful[0].inference_times)
        print(f"  {result.handler_name:25s}: {avg:.4f}s  ({speedup:.2f}x slower than fastest)")
