# Incident: intermittent blank multi-turn transcripts

## User-visible symptom

In one Realtime session, the first turn could succeed while later committed
utterances sometimes produced no transcript and no assistant reply. The client
report described intermittent failures: the same four-second clip alternated
between success and an empty turn. Quiet speech could also fail to trigger
speech detection.

## Findings and changes in this baseline

- The optional first-speaker gate rejected a different voice after enrollment.
  Disabling that gate removed the observed cross-voice rejection. VAD and the
  other configured filters remained enabled.
- That change did not explain every empty turn. The repeated-clip report still
  had 6 empty transcripts among 20 detected turns, and one quiet utterance was
  not detected. The exact failing client audio/probe was not present in this
  workspace.
- The server path now records per-turn audio/recognizer diagnostics, and a
  configured TinyASR empty result is surfaced as a transcription failure event
  so the client does not silently wait. Tests cover speculative revision
  recovery and subsequent turns.
- Available local fixtures and the public five-turn probe passed. This is
  evidence of the current baseline, not a reproduction of the missing client
  clip.

## Root cause status

The speaker-gate issue was identified and mitigated. The intermittent blank
transcript's upstream cause remains unresolved. Candidate stages include
denoising, VAD, segment boundaries, and TinyASR recognition. The client report
alone cannot distinguish them; compare per-stage traces for the exact same
recording to establish where the successful and failing turns diverge.

## Next diagnostic sequence

1. Preserve the exact failing WAV and original framing metadata.
2. Capture per-turn duration and audio diagnostics at input, post-denoising,
   VAD/segmentation, and recognizer boundaries.
3. Replay successful and failing cases through the same session path, then
   bypass one candidate stage at a time while holding the WAV and chunking
   constant.
4. Keep the explicit failed-turn event and one-retry policy covered by tests;
   do not change another filter until the trace identifies the failing stage.
5. Re-run the original client case and the user's physical-device checks after
   a targeted fix.
