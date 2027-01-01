# ADR-0001 — Centralize state and apply transitions on the Tk thread

- **Status:** Accepted
- **Date:** 2026-12-31
- **Milestone:** 1 — Core decoupling
- **Decision drivers:** Thread safety, predictable face transitions, compatibility with existing assets
- **Related ADRs:** [ADR-0003 — Follow-up listening](0003-conversational-follow-up.md)
- **Implementation references:** [c62033e](https://github.com/Stewy3/BMO-agent/commit/c62033e959af61677cfa65e2e7a07f85f18e59e6) · [PR #4](https://github.com/Stewy3/BMO-agent/pull/4)

## Context

Workers and keyboard handlers read a state string owned by `BotGUI`. A worker
can request a singing face just before playback ends. If it publishes that
state immediately, other callers can observe a song that Tk should no longer
display.

## Decision

Give each GUI its own [StateManager](../../core/state.py), initially `WARMUP`.
Keep the existing `BotStates` strings. A lock protects reads and the atomic
compare-and-update operation. `set_state` reports whether the string changed.

Workers request transitions through [`BotGUI.set_state`](../../agent.py).
The `master.after` callback first rejects shutdown and obsolete music sessions,
then updates the manager. Only a changed state resets the animation frame.
The same callback can still update status, overlays and controls.

## Alternatives considered

Keeping the string on the GUI ties readers to Tk. A state-machine framework
could enforce allowed transitions, but the migration needed to preserve existing
transitions. A separate event bus would duplicate the scheduling role of Tk.

## Consequences

### Positive

State storage can be tested without a display. A stale song callback cannot
publish a singing state after its session has been replaced.

### Negative

Transition requests are asynchronous. An immediate read may still return the
previous state. The manager does not validate legal sequences or signal that
audio has started.

## Raspberry Pi resource considerations

The lock covers only the state string. Frame loading, rendering, logging and
device I/O stay outside the critical section. No additional polling thread is needed.

## System invariants

Tk retains widget ownership. Workers do not mutate widgets or hold the state
lock while waiting for the UI.

## Validation and evidence

[State and GUI tests](../../tests/test_state_manager.py) check concurrent writers,
deferred callbacks, status-only updates, animation cadence and stale sessions.
[Playback tests](../../tests/test_music_playback.py) exercise cancellation across songs.

## Future considerations

If another renderer needs high-frequency audio data, evaluate its update rate
separately. A logical state change and a playback sample have different lifetimes.

[Decision index](README.md)
