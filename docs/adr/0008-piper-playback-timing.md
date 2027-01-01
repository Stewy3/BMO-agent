# ADR-0008 — Estimate Piper playback timing without changing the audio path

- **Status:** Accepted
- **Date:** 2027-01-01
- **Milestone:** 3B — RMS-driven lip-sync
- **Decision drivers:** Match visible speech onset and closure, preserve playback and follow-up behavior, keep work bounded on the Pi
- **Related ADRs:** [ADR-0001 — State ownership](0001-centralized-state-management.md) · [ADR-0004 — Piper worker](0004-sentence-streamed-tts.md) · [ADR-0007 — Procedural face rendering](0007-procedural-face-rendering.md)
- **Implementation references:** [ff47a80](https://github.com/Stewy3/BMO-agent/commit/ff47a80) · [Speech envelope](../../core/audio_bus.py) · [Runtime reference](../../.cursor/skills/bmo-assistant/architecture.md#rms-lip-sync)

## Context

Part A animated the mouth with a simulated cadence. `SPEAKING` can begin
before Piper generates any PCM, so it is not an audio clock. A typical
4096-byte Piper read holds about 93 ms of mono int16 speech at 22050 Hz.
One amplitude per read would update only about 11 times per second, even
when the face callback runs at 60 Hz. The existing blocking output API
does not tell us exactly when samples become audible on the speaker.

## Decision

Observe the outgoing Piper PCM after any existing output-rate resampling.
Analyze roughly 20 ms RMS windows, without splitting or altering the audio
writes. Use a fixed noise floor and gain with 15 ms attack and 35 ms release.
The estimated playback timeline uses submission time, reported output
latency and submitted sample durations. On output underflow, re-anchor
the estimate. Retain at most 64 windows, not the audio itself.

The existing Tk callback samples the envelope, publishes `mouth_openness`
through `StateManager` and renders from the state snapshot. The speaking
pose uses that value without a second mouth smoother. Each utterance has
its own session: playback completion, errors, Space, shutdown and PNG
fallback clear the envelope and prevent stale updates. Music and sound
effects never feed the envelope. Singing continues to use PNGs.

Advance only the **visual read** of the timeline. Request 186 ms by
default and cap it at both 200 ms and the stream's reported latency.
Unknown latency gives no advance. `BMO_LIP_SYNC_LEAD_MS=0` restores the
unadvanced visual baseline for comparison. The audio stream, write order
and estimated playback timeline are unchanged.

## Alternatives considered

Simulated movement ignores real speech onset and pauses. A single RMS value
per write is simpler but too coarse for the existing renderer. Resizing
audio buffers or replacing blocking playback with a callback-based stream
would change the tested playback path. Phoneme-driven shapes require a
different signal and are outside this decision.

## Consequences

### Positive

The mouth follows Piper speech without another playback path, timer or
worker. The correction is reversible without changing audio or project
configuration.

### Negative

The envelope follows loudness, not phonemes. A fixed visual advance does
not correct clock drift or missed frame deadlines. Bluetooth buffering,
the estimated playback position and the display can each affect alignment.

## Raspberry Pi resource considerations

A full buffer typically yields five RMS windows. In a synthetic Pi
benchmark of the initial envelope using mocked writes, the 95th-percentile
analysis and scheduling cost was about 0.043 ms per chunk at 22050 Hz
and 0.068 ms at 48000 Hz. These are measurements of the observer path,
not playback latency or a hard real-time guarantee.

## System invariants

Keep sample analysis on the Piper worker and widget access on Tk. Do not
hold shared locks across audio I/O. Preserve playback bytes, stream settings,
drain-before-follow-up behavior, deterministic fast routing and existing
`[TIME]` markers. The optional visual override has a default and needs no credentials.

## Validation and evidence

The 135-test suite passed with debug mode both on and off.
[Envelope tests](../../tests/test_audio_bus.py) and
[Piper integration tests](../../tests/test_tts_lip_sync.py) cover timing
bounds, reset, underflow, and unchanged playback bytes and settings.

On the physical touchscreen and Bluetooth speaker, the owner confirmed
that short replies started and stopped mouth motion in sync. Two
diagnostic sessions reported a 185.76 ms applied advance and about 3 ms
from corrected due time to Tk submission on each short test reply.
These are software timestamps, not speaker-to-display measurements.
Longer replies could still appear to drift, and frame stalls were observed.

## Future considerations

If longer-response delay becomes a priority, measure onset and end together
with a physical audio/video recording. Compare that with `[LIP_SYNC]` and
`[FACE_STALL]` before changing the playback estimate or the visual advance.
Do not treat frame stalls as evidence of playback clock drift.

[Decision index](README.md)
