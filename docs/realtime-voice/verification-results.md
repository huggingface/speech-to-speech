# Verification results and remaining acceptance checks

These are the results reported from the baseline work session. The exact
intermittent client WAV and `/tmp/rt-probe/gate.mjs` were not available, so the
results do not prove that the original client failure can no longer occur.

## Completed checks

| Check | Result | Evidence / command |
|---|---|---|
| Multi-turn local reliability suite | 4 passed | `uv run pytest -q tests/test_realtime_multiturn_audio_reliability.py` |
| Transcription notifier suite | 8 passed | `uv run pytest -q tests/test_transcription_notifier.py` |
| Realtime failure/recovery and audio invariance selection | 6 passed, 272 deselected | `uv run pytest -q tests/openai_realtime/test_realtime_service.py -k 'transcription_failure or empty_transcription_failure or 24khz_audio_is_invariant'` |
| Lint on changed Python files | Passed | `ruff check` on the changed implementation and test files |
| Whitespace check | Passed | `git diff --check` |
| Python compilation | Passed | `compileall` on the changed Python package and tests |
| Public WebSocket five-turn probe | 5/5 completed | `uv run python test-flow/probe_realtime_public.py`; each turn matched the expected transcript, completed a response, and emitted reply audio |
| Public capabilities route | HTTP 200 | `/v1/realtime/capabilities` |

The 50-turn local suite includes repeated identical audio, TinyASR raw and
denoised paths, quiet/noisy inputs, alternating independent voices, and empty
transcription failure/recovery behavior. These checks passed, but they use the
available fixtures rather than the missing client recording.

## Still required

1. Obtain the exact WAV that produced the intermittent blank client turn, with
   its original sample rate and chunk boundaries if possible.
2. Replay it through the server while collecting matching VAD, denoiser,
   segmentation, and TinyASR per-turn diagnostics. Compare the first successful
   and first blank turns to locate the stage where audio or text disappears.
3. Run the original five-or-more-turn client reproduction after any diagnosis.
4. On the user's device, verify microphone input, speaker playback, repeated
   turns, and barge-in. This remote workspace cannot perform the physical-device
   check.

Until those checks are complete, treat the server as a working baseline with a
known unresolved intermittent client-reproduction gap, not as proof of perfect
end-to-end behavior.
