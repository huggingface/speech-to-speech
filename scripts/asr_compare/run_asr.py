"""Transcribe a manifest with one ASR configuration and record text and per-request latency.

Backends:
  nemotron     vLLM /v1/chat/completions, with the request, prompt and cleanup that production
               uses (imported from speech_to_speech/STT/nemotron_transcribe.py).
  cohere-hf    CohereLabs/cohere-transcribe-2.0 in process with transformers.
  cohere-vllm  /v1/audio/transcriptions on the Cohere vLLM image.

    python run_asr.py nemotron --manifest M.jsonl --root DIR --out OUT.jsonl --lang-mode auto|hint
"""

import argparse
import base64
import concurrent.futures
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

REPO_SRC = Path(__file__).resolve().parents[2] / "src" / "speech_to_speech"
NEMOTRON_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4"


def load_production_nemotron():
    """Import the production prompt and cleanup code without the pipeline's heavy dependencies."""

    def load(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    for package in ("speech_to_speech", "speech_to_speech.STT"):
        sys.modules.setdefault(package, types.ModuleType(package))
    load("speech_to_speech.language_codes", REPO_SRC / "language_codes.py")
    stub = types.ModuleType("speech_to_speech.STT.openai_compatible_handler")
    stub.HttpTranscriptionOperation = type("HttpTranscriptionOperation", (), {})
    stub.HttpTranscriptionResult = type("HttpTranscriptionResult", (), {})
    stub.TranscriptionRequestError = type("TranscriptionRequestError", (Exception,), {})
    sys.modules[stub.__name__] = stub
    return load("speech_to_speech.STT.nemotron_transcribe", REPO_SRC / "STT" / "nemotron_transcribe.py")


def nemotron_backend(args):
    import httpx

    prod = load_production_nemotron()
    client = httpx.Client(timeout=120)

    def transcribe(wav: bytes, language: str | None) -> dict:
        prompt = prod.build_prompt("", (), language)
        url = "data:audio/wav;base64," + base64.b64encode(wav).decode("ascii")
        body = {
            "model": NEMOTRON_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": prompt}, {"type": "audio_url", "audio_url": {"url": url}}],
                }
            ],
            "temperature": 0,
            "seed": 0,
            "stream": False,
            "max_tokens": 384,
            "chat_template_kwargs": {"enable_thinking": False},
            "skip_special_tokens": False,
        }
        started = time.perf_counter()
        response = client.post(args.url.rstrip("/") + "/chat/completions", json=body)
        elapsed = time.perf_counter() - started
        response.raise_for_status()
        choice = response.json()["choices"][0]
        raw = choice["message"]["content"] or ""
        text = prod.clean_transcript(raw)
        return {
            "raw": raw,
            "text": text,
            "latency_s": elapsed,
            "finish": choice.get("finish_reason"),
            "filler_only": bool(text) and prod.is_filler_only(text),
        }

    return transcribe


def cohere_vllm_backend(args):
    import httpx

    client = httpx.Client(timeout=120)

    def transcribe(wav: bytes, language: str | None) -> dict:
        data = {"model": args.served_name}
        if language:
            data["language"] = language
        started = time.perf_counter()
        response = client.post(
            args.url.rstrip("/") + "/audio/transcriptions", data=data, files={"file": ("a.wav", wav, "audio/wav")}
        )
        elapsed = time.perf_counter() - started
        response.raise_for_status()
        text = response.json().get("text", "").strip()
        return {"raw": text, "text": text, "latency_s": elapsed, "finish": "stop", "filler_only": False}

    return transcribe


def cohere_hf_backend(args):
    import io

    import soundfile as sf
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda").eval()

    def transcribe(wav: bytes, language: str | None) -> dict:
        started = time.perf_counter()
        audio, _ = sf.read(io.BytesIO(wav), dtype="float32")
        inputs = processor.apply_transcription_request(audio, language=language, transcript_mode=args.transcript_mode)
        inputs = inputs.to(model.device, dtype=model.dtype)
        with torch.inference_mode():
            outputs = model.generate(**inputs, max_new_tokens=384)
        text = processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=inputs.get("audio_chunk_index"))[0]
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        return {"raw": text, "text": text.strip(), "latency_s": elapsed, "finish": "stop", "filler_only": False}

    silent = io.BytesIO()
    import numpy as np

    sf.write(silent, np.zeros(16000, dtype="float32"), 16000, format="WAV", subtype="PCM_16")
    for _ in range(3):
        transcribe(silent.getvalue(), "en")
    return transcribe


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=["nemotron", "cohere-hf", "cohere-vllm"])
    parser.add_argument("--manifest", required=True, nargs="+")
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="CohereLabs/cohere-transcribe-2.0")
    parser.add_argument("--served-name", default="cohere")
    parser.add_argument("--transcript-mode", default="verbatim")
    parser.add_argument(
        "--lang-mode",
        choices=["auto", "hint"],
        required=True,
        help="hint passes the clip's language, as the client's language selector does",
    )
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--subsets", nargs="*")
    args = parser.parse_args()

    transcribe = {"nemotron": nemotron_backend, "cohere-hf": cohere_hf_backend, "cohere-vllm": cohere_vllm_backend}[
        args.backend
    ](args)
    rows = [
        json.loads(line)
        for manifest in args.manifest
        for line in Path(manifest).read_text().splitlines()
        if line.strip()
    ]
    if args.subsets:
        rows = [row for row in rows if row["subset"] in args.subsets]
    done = set()
    out = Path(args.out)
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text().splitlines()}
    rows = [row for row in rows if row["id"] not in done]

    def work(row: dict) -> dict:
        wav = (Path(args.root) / row["path"]).read_bytes()
        language = row["lang"] if args.lang_mode == "hint" and row["lang"] != "none" else None
        if args.lang_mode == "hint" and row["lang"] == "none":
            language = "en"  # non-speech under an English session
        try:
            result = transcribe(wav, language)
        except Exception as exc:
            result = {
                "raw": "",
                "text": "",
                "latency_s": None,
                "finish": "error",
                "error": repr(exc)[:300],
                "filler_only": False,
            }
        return {**row, **result, "backend": args.backend, "lang_mode": args.lang_mode}

    with out.open("a") as f, concurrent.futures.ThreadPoolExecutor(args.concurrency) as pool:
        for i, result in enumerate(pool.map(work, rows)):
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()
            if i % 100 == 0:
                print(i, len(rows), flush=True)
    print("done", len(rows))


if __name__ == "__main__":
    main()
