# ADR-0006 — Validate camera intent and recover from capture failures

- **Status:** Accepted
- **Date:** 2026-12-31
- **Milestone:** 2.1 — Conversational reliability
- **Decision drivers:** Prevent unintended capture, avoid silent failures, bound retries
- **Related ADRs:** [ADR-0002 — Action routing](0002-plugin-based-action-routing.md) · [ADR-0003 — Follow-up](0003-conversational-follow-up.md) · [ADR-0005 — Memory](0005-conversation-memory.md)
- **Implementation references:** [46dd3bf](https://github.com/Stewy3/BMO-agent/commit/46dd3bf50a6399d990767c43acc6c61c5a8c60df) · [PR #5](https://github.com/Stewy3/BMO-agent/pull/5)

## Context

During a Pi test, a conversational follow-up about an imaginary adventure
triggered a model-generated camera request. Speech detection and transcription
had succeeded. No camera was available, so capture failed and BMO silently
returned to wake-word standby. The display made this look like a stalled
follow-up window. A recognized tool name was not evidence of user intent.

## Decision

In [the turn router](../../agent.py), check the original transcript with
`has_camera_intent` before dispatch, never the model's argument. Reinforce
this distinction in the prompt, but enforce it in code.

- A rejected fast camera match falls through to chat. A rejected model request
  (`capture_image`, `look` or `see`) gets one streamed, text-only retry on
  the same turn. Keep the conversation context, replace the tool instructions
  temporarily and never dispatch the retry. A second tool request or an empty
  retry produces a local clarifying question.
- Both approved paths call `handle_camera_request`. On success, pass the
  original question and image to vision once. A vision response cannot trigger
  a second capture.
- If capture fails, speak a local explanation and invite another turn after
  successful playback. Cancellation and shutdown suppress recovery speech.

## Alternatives considered

Prompt guidance alone cannot enforce intent. Disabling the camera entirely
would break explicit requests. Retrying indefinitely would make a single
mistake an unbounded loop.

## Consequences

### Positive

An invented tool argument cannot authorize capture. An unavailable camera
no longer ends an otherwise valid conversation without explanation.

### Negative

Conservative phrase matching can reject unusual but legitimate requests.
Correcting a mistaken model action can add one generation to that turn.

## Raspberry Pi resource considerations

Intent checks run locally. Rejected camera requests do not start camera
hardware or Moondream. The capture-failure message needs Piper but no extra
model call.

## System invariants

Keep fast routing before text inference, capture off the UI thread, and all
spoken recovery on the existing interruptible TTS queue.

## Validation and evidence

[Camera regression tests](../../tests/test_camera_recovery.py) cover aliases,
negation, retry limits, unavailable hardware and vision recursion.
[Streaming tests](../../tests/test_sentence_streaming.py) verify Space during
recovery. Distinguish `tool_intent_rejected` and `tool_retry_start` /
`tool_retry_done` from `camera_failed` and `camera_fallback`: only the latter
path attempted capture.

## Future considerations

New hardware actions need their own intent and failure policies. Do not infer
permission solely from a model-generated action or expand camera matching
without testing both valid and unintended requests.

[Decision index](README.md)
