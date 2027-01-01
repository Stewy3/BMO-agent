# ADR-0004 — Stream complete sentences to a single Piper worker

- **Status:** Accepted
- **Date:** 2026-12-31
- **Milestone:** 2 — Streaming TTS
- **Decision drivers:** Time to first speech, ordering, interruption and reliable playback completion
- **Related ADRs:** [ADR-0001 — State ownership](0001-centralized-state-management.md) · [ADR-0003 — Follow-up](0003-conversational-follow-up.md)
- **Implementation references:** [ea49f47](https://github.com/Stewy3/BMO-agent/commit/ea49f47980f1019b64b164594484062d7f89fe10) · [PR #5](https://github.com/Stewy3/BMO-agent/pull/5)

## Context

The original loop already streamed Ollama output. It submitted the whole
buffer when a chunk contained punctuation, even if the next sentence had
started. An unpunctuated final fragment could be lost. The speech worker
polled for work every 50 ms.

## Decision

Keep one [speech queue and worker](../../agent.py). `VisibleText` filters
inline thinking tags across chunks. Keep tool JSON out of ordinary speech.
`SentenceBuffer` emits complete sentences, retains partial text and flushes
the tail on normal completion. Never flush a canceled stream.

Queue `(text, timing)` and signal `tts_condition`. The worker runs Piper
serially while generation continues. It tracks active playback and accumulates
success across utterances. On normal completion, drain output and wait for
both an empty queue and an inactive worker. On Space, clear pending speech,
terminate Piper and discard late model output.

## Alternatives considered

Waiting for the entire answer avoids sentence parsing but delays speech.
Speaking each token would fragment phrasing and repeatedly start Piper.
Polling is simpler but inserts a delay unrelated to synthesis.

## Consequences

### Positive

Generation and playback overlap without concurrent voices. The turn worker
can distinguish the end of inference from the end of playback.

### Negative

Sentence boundaries are heuristic. Each utterance still starts a Piper process.
`SPEAKING` may precede the first PCM sample, so the face state is not an audio clock.

## Raspberry Pi resource considerations

Keep the text model warm (`keep_alive=-1`) and request vision unload after
use (`keep_alive=0`). One speech worker serializes output, but synthesis and
generation can still compete for Pi CPU time.

## System invariants

Tk does not wait for inference or speech. Preserve the 22050 Hz Piper source,
native-device fallback, resampling and turn-specific timing markers.

## Validation and evidence

- In a synthetic Pi check with playback stubbed, 20 back-to-back queue handoffs
  after warm-up had a median dispatch time of about 50 ms before notification
  and under 1 ms afterward. This measures queue-to-worker delay only.
- In one live Pi turn, the first `tts_audio_submit` was at +16.034 s and
  `llm_done` at +24.815 s. Submission preceded generation completion by
  **8.781 s**. This demonstrates overlap, not an end-to-end speedup or a
  measurement of when the speaker became audible.
- [Streaming tests](../../tests/test_sentence_streaming.py) check overlap,
  interruption and draining. [Timing tests](../../tests/test_agent_timing.py)
  verify attribution and the first output submission.

## Future considerations

Compare first-content, first-sentence and first-PCM times separately before
optimizing another stage. Any future audio-driven renderer must account for
the difference between generated samples and device playback.

[Decision index](README.md)
