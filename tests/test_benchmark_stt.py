import json
from unittest.mock import Mock

import numpy as np
from scripts.benchmark_stt import benchmark_handler, save_results

from speech_to_speech import backend_registry
from speech_to_speech.pipeline.messages import PartialTranscription, Transcription, TranscriptionFailure


def test_benchmark_reports_typed_transcriptions_and_releases_handlers(monkeypatch, tmp_path):
    handler = Mock()
    monkeypatch.setattr(backend_registry, "_load_handler", Mock(return_value=Mock(return_value=handler)))
    audio = np.zeros(160, dtype=np.float32)
    handler.process.return_value = [PartialTranscription(text="hel"), Transcription(text="hello")]
    success = benchmark_handler("whisper", audio, 1)
    handler.process.return_value = [TranscriptionFailure(message="model failed")]
    failure = benchmark_handler("whisper", audio, 1)

    path = tmp_path / "results.json"
    save_results([success, failure], path)
    completed, failed = json.loads(path.read_text())["results"]
    assert completed["sample_transcription"] == "hello"
    assert completed["total_iterations"] == 1
    assert failed == {"handler": "whisper", "errors": ["model failed"], "status": "failed"}
    assert handler.cleanup.call_count == 2
