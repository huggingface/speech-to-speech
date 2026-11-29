"""Live speech-to-text with no language model and no speech synthesis.

Captures the microphone (or plays an mp3/wav file given with --input), runs it through the
pipeline's own VAD and the STT backend of your choice, prints each completed transcript and
appends it to a text file. Nothing else is loaded, so what you measure is recognition
quality and end-of-turn latency on their own.

The server has no equivalent mode: it rejects transcription-only sessions and creates a
language-model response for every transcript, so this script drives the handlers directly
rather than going through the Realtime API.

Usage:
    python scripts/live_stt.py transcript.txt
    python scripts/live_stt.py transcript.txt --stt hailo-whisper --hailo_whisper_model_name base
    python scripts/live_stt.py transcript.txt --stt parakeet-tdt --parakeet_tdt_device cpu
    python scripts/live_stt.py transcript.txt --input speech.mp3
    python scripts/live_stt.py -i speech.wav    # writes speech.txt next to the input
    python scripts/live_stt.py --list-devices

An input file is fed at real-time speed, exactly as the microphone would deliver it: the
VAD's turn handling assumes each transcript is committed before much more audio arrives,
and feeding faster merges consecutive utterances into one. The session ends by itself once
the file has played and its last utterance is transcribed.

Press Ctrl+C to end the session. With hailo-whisper it takes effect only once the utterance
being transcribed is finished: the Hailo runtime holds the GIL for the whole transcription, so
nothing else in the process runs until it returns, which on medium can be tens of seconds.
Further Ctrl+C presses are ignored, because ending the process mid-transcription leaves the
accelerator hung until it is reset. Every transcript is flushed as it is written, so the file
is complete even if the process is killed.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import signal
import sys
import time
from dataclasses import dataclass, field, fields
from datetime import datetime
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from typing import Any, Optional

from transformers import HfArgumentParser

from speech_to_speech.arguments_classes.vad_arguments import VADHandlerArguments
from speech_to_speech.backend_registry import (
    STT_BACKENDS,
    BackendSelection,
    HandlerContext,
    create_backend_handler,
)
from speech_to_speech.pipeline.cancel_scope import CancelScope
from speech_to_speech.pipeline.messages import (
    PIPELINE_END,
    PartialTranscription,
    Transcription,
    TranscriptionFailure,
)
from speech_to_speech.pipeline.speculative_turns import SpeculativeTurnTracker
from speech_to_speech.VAD.vad_handler import VADHandler

logger = logging.getLogger("live_stt")

SAMPLE_RATE = 16000
# Silero VAD consumes fixed 512-sample frames, which is also what the server feeds it.
VAD_CHUNK_SAMPLES = 512
# Long enough for an in-flight transcription of a long utterance to finish before the
# handler releases the model underneath it.
SHUTDOWN_JOIN_TIMEOUT_S = 30.0
# Silence appended after an input file, so the VAD sees the end of the last utterance
# (and Smart Turn's wait for an incomplete one runs out) before the stream closes.
INPUT_TRAILING_SILENCE_S = 3.0


@dataclass
class LiveSTTArguments:
    output: str = field(
        default="",
        metadata={
            "help": "Text file to append transcripts to. May also be given as the first positional argument. "
            "With --input, defaults to the input path with a .txt extension."
        },
    )
    input: str = field(
        default="",
        metadata={
            "aliases": ["-i"],
            "help": "mp3 or wav file to transcribe instead of the microphone, fed at real-time speed.",
        },
    )
    input_device: Optional[int] = field(
        default=None,
        metadata={"help": "sounddevice input device index. Default is the system default input."},
    )
    timestamps: bool = field(
        default=False,
        metadata={"help": "Prefix each written line with a local ISO-8601 timestamp. Default is False."},
    )
    log_level: str = field(
        default="warning",
        metadata={"help": "Logging level for the pipeline handlers. Default is 'warning'."},
    )


def parse_arguments(argv: list[str]) -> tuple[LiveSTTArguments, VADHandlerArguments, Any, Any]:
    """Parse script, VAD and backend-specific options, mirroring the main CLI's layout."""
    argv = list(argv)
    # Accept the output path positionally, which reads better than --output for the one
    # argument this script always needs.
    if argv and not argv[0].startswith("-"):
        argv = ["--output", argv[0], *argv[1:]]

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--stt", choices=tuple(STT_BACKENDS), default="hailo-whisper")
    stt_name = pre.parse_known_args(argv)[0].stt
    spec = STT_BACKENDS[stt_name]

    parser = HfArgumentParser((LiveSTTArguments, VADHandlerArguments, spec.config_type), prog="live_stt")
    parser.add_argument("--stt", choices=tuple(STT_BACKENDS), default="hailo-whisper", help="STT backend to run.")
    # The parser also carries --stt and may return remaining strings, so the dataclasses
    # are taken by position rather than unpacked against a fixed arity.
    parsed = parser.parse_args_into_dataclasses(args=argv, return_remaining_strings=True)
    script_args, vad_args, stt_config = parsed[0], parsed[1], parsed[2]

    if script_args.input:
        if not Path(script_args.input).is_file():
            parser.error(f"input file not found: {script_args.input}")
        if not script_args.output:
            script_args.output = str(Path(script_args.input).with_suffix(".txt"))
    if not script_args.output:
        parser.error("an output file is required (positionally, or with --output)")
    return script_args, vad_args, stt_config, spec


def build_stt_handler(spec: Any, stt_config: Any, context: HandlerContext) -> Any:
    return create_backend_handler(BackendSelection(spec, spec.normalize(stt_config)), context)


def load_input_audio(path: str) -> bytes:
    """Decode an mp3 or wav file to the 16 kHz mono int16 PCM the microphone delivers."""
    import librosa
    import numpy as np

    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


def feed_input_audio(pcm: bytes, audio_queue: Queue[Any], stop_event: Event) -> None:
    """Queue *pcm* in VAD-sized chunks at real-time speed, then close the stream."""
    pcm += bytes(int(INPUT_TRAILING_SILENCE_S * SAMPLE_RATE) * 2)
    chunk_bytes = VAD_CHUNK_SAMPLES * 2
    chunk_s = VAD_CHUNK_SAMPLES / SAMPLE_RATE
    started = time.perf_counter()
    for index, offset in enumerate(range(0, len(pcm), chunk_bytes)):
        if stop_event.is_set():
            return
        # Pace against the start time rather than sleeping a fixed amount per chunk, so
        # scheduling jitter does not accumulate into drift over a long file.
        delay = started + index * chunk_s - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        audio_queue.put(pcm[offset : offset + chunk_bytes].ljust(chunk_bytes, b"\0"))
    # The VAD forwards this to the STT handler after the last utterance, and the STT
    # handler to the transcript loop, so the session ends once everything is transcribed.
    audio_queue.put(PIPELINE_END)


def _explain_shutdown_wait(_signum: int, _frame: Any) -> None:
    print(
        "Still waiting for the current transcription. Exiting now would leave the accelerator "
        "unusable until it is reset. To force it anyway, press Ctrl+\\.",
        file=sys.stderr,
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--list-devices" in argv:
        import sounddevice as sd

        print(sd.query_devices())
        return 0

    script_args, vad_args, stt_config, spec = parse_arguments(argv)
    logging.basicConfig(
        level=script_args.log_level.upper(), format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    input_pcm = None
    if script_args.input:
        print(f"Decoding {script_args.input}...", flush=True)
        input_pcm = load_input_audio(script_args.input)

    stop_event = Event()
    # Nothing re-arms listening here (that is normally the speech-synthesis stage), so the
    # microphone (or input file) stays open for the whole session.
    should_listen = Event()
    should_listen.set()
    speculative_turns = SpeculativeTurnTracker()

    audio_queue: Queue[Any] = Queue()
    vad_out: Queue[Any] = Queue()
    stt_out: Queue[Any] = Queue()

    vad = VADHandler(
        stop_event,
        queue_in=audio_queue,
        queue_out=vad_out,
        setup_args=(should_listen,),
        setup_kwargs={
            **{config_field.name: getattr(vad_args, config_field.name) for config_field in fields(vad_args)},
            "text_output_queue": None,
            "speculative_turns": speculative_turns,
        },
    )

    print(f"Loading STT backend {spec.name!r}...", flush=True)
    stt = build_stt_handler(
        spec,
        stt_config,
        HandlerContext(
            stop_event=stop_event,
            queue_in=vad_out,
            queue_out=stt_out,
            text_output_queue=Queue(),
            should_listen=should_listen,
            cancel_scope=CancelScope(),
            speculative_turns=speculative_turns,
            pipeline_index=0,
            sample_rate=SAMPLE_RATE,
            enable_live_transcription=False,
            live_transcription_update_interval=0.5,
        ),
    )

    # Every STT backend echoes its own transcript through a module-level rich console.
    # This script prints and writes the transcript itself, so that echo would only show
    # each utterance twice; silencing it leaves one line per utterance.
    backend_console = getattr(sys.modules.get(type(stt).__module__), "console", None)
    if backend_console is not None:
        backend_console.quiet = True

    threads = [Thread(target=handler.run, name=type(handler).__name__, daemon=True) for handler in (vad, stt)]
    for thread in threads:
        thread.start()

    def on_audio(indata: Any, _frames: int, _time: Any, status: Any) -> None:
        if status:
            logger.warning("Microphone status: %s", status)
        audio_queue.put(bytes(indata))

    transcripts = 0
    failures = 0
    started = time.perf_counter()
    # Line-buffered append, so a transcript is on disk the moment it is printed.
    with open(script_args.output, "a", encoding="utf-8", buffering=1) as sink:
        try:
            if input_pcm is not None:
                audio_source: contextlib.AbstractContextManager[Any] = contextlib.nullcontext()
                Thread(
                    target=feed_input_audio,
                    args=(input_pcm, audio_queue, stop_event),
                    name="InputFeeder",
                    daemon=True,
                ).start()
                duration_s = len(input_pcm) / 2 / SAMPLE_RATE
                print(
                    f"Playing {script_args.input} ({duration_s:.1f}s). Writing to {script_args.output}. "
                    "Press Ctrl+C to stop.",
                    flush=True,
                )
            else:
                import sounddevice as sd

                audio_source = sd.RawInputStream(
                    samplerate=SAMPLE_RATE,
                    blocksize=VAD_CHUNK_SAMPLES,
                    dtype="int16",
                    channels=1,
                    device=script_args.input_device,
                    callback=on_audio,
                )
                print(f"Listening. Writing to {script_args.output}. Press Ctrl+C to stop.", flush=True)
            with audio_source:
                while not stop_event.is_set():
                    try:
                        item = stt_out.get(timeout=0.2)
                    except Empty:
                        continue
                    if isinstance(item, bytes) and item == PIPELINE_END:
                        break
                    if isinstance(item, PartialTranscription):
                        continue
                    if isinstance(item, TranscriptionFailure):
                        # Committed like a transcript, or the next utterance would reopen
                        # this turn and be retried together with it, longer each time.
                        speculative_turns.gate(item.turn_id, item.turn_revision, hold_for_grace=False, commit=True)
                        print(f"[{item.message}]", file=sys.stderr, flush=True)
                        failures += 1
                        continue
                    if not isinstance(item, Transcription) or not item.text.strip():
                        continue
                    # A turn normally stays reopenable until an assistant response commits
                    # it, so that resumed speech revises it instead of starting a new turn.
                    # Nothing answers here, so committing on our own is what keeps each
                    # utterance a separate line rather than a re-transcription of everything
                    # said within unanswered_reopen_ms.
                    speculative_turns.gate(item.turn_id, item.turn_revision, hold_for_grace=False, commit=True)
                    text = item.text.strip()
                    line = (
                        f"[{datetime.now().isoformat(timespec='seconds')}] {text}" if script_args.timestamps else text
                    )
                    sink.write(line + "\n")
                    print(text, flush=True)
                    transcripts += 1
        except KeyboardInterrupt:
            print("\nStopping...", flush=True)
        finally:
            # The runtime cannot abort a transcription, and a second Ctrl+C would end the
            # process in the middle of one (the STT thread can pick up a queued utterance
            # before it sees the stop), which leaves the accelerator hung until it is reset.
            # From here on Ctrl+C only explains the wait.
            signal.signal(signal.SIGINT, _explain_shutdown_wait)
            stop_event.set()
            # Unblock both handler threads so each runs its own cleanup instead of being
            # killed mid-flight. Releasing an accelerator while an inference is still
            # running can leave it unresponsive to the next process, so the STT thread is
            # given room to finish the utterance it is on, and a thread that outlives that
            # is reported rather than passed over in silence.
            audio_queue.put(PIPELINE_END)
            vad_out.put(PIPELINE_END)
            for thread in threads:
                thread.join(timeout=SHUTDOWN_JOIN_TIMEOUT_S)
                if thread.is_alive():
                    print(
                        f"WARNING: {thread.name} did not stop within {SHUTDOWN_JOIN_TIMEOUT_S:.0f}s. "
                        "Leaving it to finish; if this process is killed now the accelerator "
                        "may need to be reset before it can be used again.",
                        file=sys.stderr,
                        flush=True,
                    )
                    thread.join()

    elapsed = time.perf_counter() - started
    print(f"Wrote {transcripts} transcript(s) to {script_args.output} in {elapsed:.1f}s.", flush=True)
    if failures:
        print(f"{failures} utterance(s) failed to transcribe and were skipped.", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
