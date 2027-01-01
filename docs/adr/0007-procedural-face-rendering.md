# ADR-0007 — Render procedural expressions on a retained Tk Canvas

- **Status:** Accepted
- **Date:** 2026-12-31
- **Milestone:** 3A — Procedural face rendering
- **Decision drivers:** Expressive motion on the Pi, responsive controls, reversible rollout, independence from audio playback
- **Related ADRs:** [ADR-0001 — State ownership](0001-centralized-state-management.md) · [ADR-0004 — Speech playback](0004-sentence-streamed-tts.md)
- **Implementation references:** [6aad69a](https://github.com/Stewy3/BMO-agent/commit/6aad69a27a9243a193029354fed34b4ae25b571c) · [Face engine](../../ui/face_engine.py) · [Tk integration](../../agent.py)

## Context

The original GUI selected whole PNG frames by operational state. A blink, a
glance and a mouth movement could not vary independently without additional
artwork. We wanted to test expressive motion on the 800 × 480 Pi display
without replacing Tk, changing the conversation loop or coupling this first
rendering change to live audio.

## Decision

Keep one `BotGUI.update_animation` timer on the Tk thread. Each procedural
frame reads the state, expression and normalized mouth openness together via
[`StateManager.face_snapshot()`](../../core/state.py), then releases the lock
before calculating or drawing anything.

`FaceAnimator` uses elapsed time to interpolate an immutable `FacePose`.
`auto` derives the expression from the operational state; an override changes
the face without changing what the assistant is doing. `FaceEngine` updates
existing Canvas items for eyes, highlights, brows, cheeks and mouth.

The Canvas is a child of the background label. It accepts the same tap gesture
and adjusts the face to leave room for the transcript. The camera overlay,
HUD, keyboard bindings and Stop singing control stay with the existing GUI.

`procedural_face` defaults to `true`. Set it to `false` in
[`config.json`](../../config.json) and restart to use PNGs throughout.
Initialization or rendering failure falls back to PNGs for the session.
`SINGING` always uses its sequential PNG frames at 100 ms per frame.

## Alternatives considered

More PNG sequences would multiply the combinations of expressions and movement.
Rebuilding a full image each frame would add allocation and transfer work.
A separate rendering framework would require coordinating another event loop
with Tk. These are design trade-offs, not comparative benchmarks.

## Consequences

### Positive

Animation timing and geometry can be tested without a display. The original
renderer remains available without a code rollback.

### Negative

PNG assets still occupy memory. Speaking uses a simulated cadence gated by
`SPEAKING` and `tts_active`, not measured audio. Synthesis can start before
audible playback, so mouth motion is not lip-sync.

## Raspberry Pi resource considerations

The procedural timer targets 60 Hz. It carries fractional milliseconds across
Tk callbacks and skips missed frames after stalls. The renderer reuses 11 items
and avoids sending unchanged pixel coordinates to Tk. Raising the callback
rate increases scheduling work but does not shorten time-based gestures.

## System invariants

Tk owns all drawing. Workers never draw or hold the state lock during a frame.
Part A does not change microphone capture, resampling, inference, fast routing
or Piper playback. The new flag has a safe default and needs no credentials.

## Validation and evidence

The 95-test suite passed, including [animation and fallback tests](../../tests/test_face_engine.py)
and [state snapshot tests](../../tests/test_state_manager.py). A withdrawn Tk
window on the Pi averaged 60.0 Hz over 240 callback intervals (median 16.32 ms,
95th percentile 17.32 ms). This measured scheduling, not visible frame rate.

On-device testing found the move from 30 to 45 FPS and quicker transitions
helpful. Motion still felt somewhat slow at the 60 FPS target. The renderer
was accepted for now; perceived smoothness remains an open issue.

## Future considerations

Measure visible frame pacing under conversation load and compare it with
gesture duration before increasing the target again. Treat audio-driven mouth
motion as a separate Part B decision; this record does not authorize or
implement RMS tracking.

[Decision index](README.md)
