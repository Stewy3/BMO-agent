# ADR-0003 — Listen for follow-ups after spoken replies

- **Status:** Accepted
- **Date:** 2026-12-31
- **Milestone:** 2 — Conversational follow-up; farewell refinement in 2.1
- **Decision drivers:** Natural replies, bounded microphone use, reliable cancellation
- **Related ADRs:** [ADR-0001 — State ownership](0001-centralized-state-management.md) · [ADR-0004 — Playback](0004-sentence-streamed-tts.md) · [ADR-0005 — Memory](0005-conversation-memory.md)
- **Implementation references:** [ea49f47](https://github.com/Stewy3/BMO-agent/commit/ea49f47980f1019b64b164594484062d7f89fe10) · [46dd3bf](https://github.com/Stewy3/BMO-agent/commit/46dd3bf50a6399d990767c43acc6c61c5a8c60df) · [PR #5](https://github.com/Stewy3/BMO-agent/pull/5)

## Context

A clarifying question invites an immediate answer. Requiring another wake word
breaks that exchange, but opening the mic between sentences risks recording
BMO's own voice.

## Decision

After successful, uninterrupted reply playback drains, `_finish_reply` tells
the [turn worker](../../agent.py) whether to open `FOLLOW_UP` on its next
iteration. Music, startup sounds and failed playback do not invite a reply.
`follow_up_timeout_sec` defaults to 6.0; zero disables the window.

The deadline applies to **speech onset**, not completion. Keep one mic stream
and 360 ms of pre-roll. Renew the [speech detector](../../speech_endpoint.py)
after its three-second no-speech deadline without resetting the overall timer.
On speech, hand the stream and detector to normal recording, retaining the
roughly 0.8 s silence cutoff and 30 s capture limit.

Only final follow-up transcripts are checked for exit intent. Milestone 2.1
allows combinations of closings and nicknames, but the whole utterance must
match. A farewell skips acknowledgement, inference, speech and history.
Silence, cancellation or an exit returns to standby. Enter can take over for
push-to-talk.

## Alternatives considered

Wake-only interaction adds friction. Continuous transcription spends compute
on silence. A fixed recording deadline cuts off late replies. Recursive turns
would retain previous call frames and complicate input cleanup.

## Consequences

### Positive

Each accepted reply gets a new turn ID. A speaker starting just before timeout
can finish. Space cancels the current interaction without consuming the next trigger.

### Negative

Nearby speech can trigger an unintended turn. A conservative farewell matcher
can miss unfamiliar wording.

## Raspberry Pi resource considerations

Reuse local Silero and retain only 12 native-rate 30 ms blocks while waiting.
RMS detection remains available if Silero fails. Whisper need not run on silence.

## System invariants

Capture stays on the worker. `FOLLOW_UP` reuses listening artwork through Tk.
The original wake deadline, microphone resampling and fast routing remain intact.

## Validation and evidence

[Follow-up tests](../../tests/test_follow_up.py) cover detector renewal, onset
in the last frame, compound exits, cancellation and disabled windows.
[Endpoint tests](../../tests/test_speech_endpoint.py) protect wake behavior.

## Future considerations

Use `follow_up_open`, `follow_up_speech_detected`, `follow_up_timeout` and
`follow_up_exit` to distinguish missed speech from a completed conversation
before adjusting the timeout.

[Decision index](README.md)
