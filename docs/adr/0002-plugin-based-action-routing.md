# ADR-0002 — Route deterministic actions through an ordered skill registry

- **Status:** Accepted
- **Date:** 2026-12-31
- **Milestone:** 1 — Core decoupling
- **Decision drivers:** Predictable command latency, extensibility, compatibility with model tool calls
- **Related ADRs:** [ADR-0006 — Camera intent and recovery](0006-camera-intent-and-recovery.md)
- **Implementation references:** [c62033e](https://github.com/Stewy3/BMO-agent/commit/c62033e959af61677cfa65e2e7a07f85f18e59e6) · [PR #4](https://github.com/Stewy3/BMO-agent/pull/4)

## Context

Asking for the time should not require text generation. The original regex
router already bypassed Ollama, but there was no shared interface for a skill
that needed different matching logic. Moving device operations into individual
matchers would also split behavior between voice shortcuts and model tools.

## Decision

Keep [`detect_fast_action`](../../fast_actions.py) ahead of text inference on
non-image turns. Lowercase and strip the transcript once. Check the `SKILLS`
tuple in priority order: music, time, camera. The first `can_handle` match
wins, even if its phrase occurs later in the sentence. A miss returns `None`.

[`BaseSkill.execute`](../../skills/base_skill.py) produces an `ActionResult`
request, not a device operation. The `TypedDict` retains the existing `action`
and `value` strings. Approved requests and model tool JSON share the
[agent executor](../../agent.py), timing markers and result handling.

## Alternatives considered

A pattern dictionary alone is sufficient for simple phrases but gives custom
matchers no interface. Routing everything through the model adds inference to
fixed commands. Letting skills own playback would duplicate interruption and
cleanup logic.

## Consequences

### Positive

Matchers can be tested without hardware. Existing actions keep their defaults
and side effects. A successful camera shortcut skips text inference but still
uses the vision model.

### Negative

Registry order is observable behavior. An overly broad match can hide another
skill. A new action still needs executor support; registration alone is insufficient.

## Raspberry Pi resource considerations

The current registry scans a small fixed set of local patterns without loading
another model or discovering plugins at runtime.

## System invariants

Deterministic routing precedes generative inference. Matching has no hardware
side effects, and device work stays off the Tk thread.

## Validation and evidence

[Router tests](../../tests/test_fast_actions.py) cover phrase boundaries, defaults,
misses and competing matches. [Turn tests](../../tests/test_agent_timing.py)
verify that time bypasses Ollama and camera capture hands off to vision once.

## Future considerations

When adding a skill, document its priority and test conflicts with existing
commands. Treat a valid request shape and permission to act as separate questions.

[Decision index](README.md)
