# Architecture decision records

An ADR records one decision that would be costly or surprising to reverse.
Use the [design](../../Design.md) for planned work and the [runtime reference](../../.cursor/skills/bmo-assistant/architecture.md)
for current behavior.

## Decision index

### Milestone 1 — Core decoupling

- [ADR-0001 — Centralize state and apply transitions on the Tk thread](0001-centralized-state-management.md) · Accepted
- [ADR-0002 — Route deterministic actions through an ordered skill registry](0002-plugin-based-action-routing.md) · Accepted

### Milestone 2 — Conversation and playback

- [ADR-0003 — Listen for follow-ups after spoken replies](0003-conversational-follow-up.md) · Accepted
- [ADR-0004 — Stream complete sentences to a single Piper worker](0004-sentence-streamed-tts.md) · Accepted
- [ADR-0005 — Keep bounded conversational memory](0005-conversation-memory.md) · Accepted

### Milestone 2.1 — Reliability

- [ADR-0006 — Validate camera intent and recover from capture failures](0006-camera-intent-and-recovery.md) · Accepted

The first six records document decisions retrospectively from
[PR #4](https://github.com/Stewy3/BMO-agent/pull/4) and
[PR #5](https://github.com/Stewy3/BMO-agent/pull/5). ADR-0003 includes the
Milestone 2.1 farewell refinement. Alternatives in these records are retrospective
comparisons, not claims that each option was prototyped or benchmarked.

### Milestone 3A — Procedural face rendering

- [ADR-0007 — Render procedural expressions on a retained Tk Canvas](0007-procedural-face-rendering.md) · Accepted

### Milestone 3B — RMS-driven lip-sync

- [ADR-0008 — Estimate Piper playback timing without changing the audio path](0008-piper-playback-timing.md) · Accepted

## Recording a decision

1. Copy the [template](template.md) for a significant choice about ownership, interfaces, data retention, hardware access or resource use. Routine fixes belong in tests and change history.
2. Use the next unused four-digit ID and a short lowercase slug: `NNNN-decision-name.md`. Never renumber or reuse an ID. Date the decision, link related records, and add it to this index as **Proposed**.
3. Explain the trade-off, the relevant [system invariants](../../Design.md) and how to verify the outcome on the Pi. Distinguish tests, measurements and assumptions. Never include credentials, recordings, private transcripts, memory files or raw session logs.
4. After review, update the status in both the record and the index. Add implementation links when available. Do not mark planned milestones as accepted.
5. Preserve accepted reasoning. Correct factual errors or links in place, but document a replacement in a new ADR. Once accepted, link both records using **Supersedes** and **Superseded by**, and update the old status.

## Status definitions

- **Proposed** — awaiting review or implementation.
- **Accepted** — approved and in effect.
- **Deprecated** — no longer recommended, without an accepted replacement.
- **Superseded** — replaced by a linked, accepted decision.
- **Rejected** — evaluated but not adopted; retain the rationale.

[Back to project documentation](../README.md)
