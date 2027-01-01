# ADR-0005 — Keep bounded conversational memory

- **Status:** Accepted
- **Date:** 2026-12-31
- **Milestone:** 2 — Conversational context
- **Decision drivers:** Coherent follow-ups, bounded prompt growth, current personality settings
- **Related ADRs:** [ADR-0003 — Follow-up](0003-conversational-follow-up.md) · [ADR-0004 — Playback](0004-sentence-streamed-tts.md)
- **Implementation references:** [ea49f47](https://github.com/Stewy3/BMO-agent/commit/ea49f47980f1019b64b164594484062d7f89fe10) · [PR #5](https://github.com/Stewy3/BMO-agent/pull/5)

## Context

The model saw the current request, but session history could contain an
assistant's clarifying question without the original user request. A short
answer could lose its meaning. A previously saved system message could also
override a newly configured personality.

## Decision

Keep the existing local `memory.json` message list. On startup, build a fresh
system message from `system_prompt`, `system_prompt_extras` and
`BASE_SYSTEM_PROMPT`, in that order. Load up to ten recent user or assistant
messages. Changing the prompt requires a restart, not a memory wipe.

[`_history()`](../../agent.py) returns the current system message plus the
latest **ten messages**, not ten pairs, across loaded and session history.
Append the current user request once for text inference. Vision receives only
the current text and image.

After successful playback, `_finish_reply(text, reply)` records one pair for
the completed exchange, including spoken fast results. Intermediate tool calls,
retries, canceled replies and exit phrases do not create extra entries. Save
the bounded history on normal exit; an explicit reset writes fresh history.

## Alternatives considered

Assistant-only memory omits the question being answered. Unbounded history
keeps detail but grows the prompt every turn. Summarizing older turns would
require more inference and could change their meaning.

## Consequences

### Positive

Follow-ups retain both sides of recent exchanges. Prompt edits apply without
deleting the conversation. A retry or vision handoff does not double-count a turn.

### Negative

Older context expires. Historical assistant-only entries cannot be reconstructed.
An abrupt shutdown can lose unsaved exchanges.

## Raspberry Pi resource considerations

Limiting message count controls growth across turns without a second model or
database. It is not a token limit: a few long messages can still be expensive.

## System invariants

Missing or blank prompt settings fall back to code defaults. Keep memory local
and out of Git. Do not put credentials in prompts or configuration.

## Validation and evidence

[Memory tests](../../tests/test_conversation_memory.py) cover prompt refresh,
bounded saves and follow-up context. [Streaming tests](../../tests/test_sentence_streaming.py)
check failed speech and the single-pair vision handoff.

## Future considerations

If prompt processing becomes a bottleneck, measure latency against actual
prompt length before replacing the message limit with a token budget.

[Decision index](README.md)
