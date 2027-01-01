# BMO documentation

Start with the document that answers your question:

- **How do I run BMO?** The [project README](../README.md) covers setup, controls and measuring a turn on the Raspberry Pi.
- **What are we building?** [Design and roadmap](../Design.md) defines the system invariants, hardware constraints and milestone scope. Its target module map includes future work.
- **How does the current implementation work?** The [runtime reference](../.cursor/skills/bmo-assistant/architecture.md) traces a turn from microphone input through playback. The [BMO skill](../.cursor/skills/bmo-assistant/SKILL.md) gives instructions for agents working in this repository.
- **Why did we build it this way?** The [architecture decision records](adr/README.md) explain the choices, alternatives, costs and evidence behind the implementation.

## Before changing behavior

Read the design and the relevant accepted decisions. For example, a change to
the speaking face needs both [state ownership](adr/0001-centralized-state-management.md)
and [speech playback timing](adr/0004-sentence-streamed-tts.md): entering
`SPEAKING` does not mean audio has reached the speaker.

Update the runtime reference when the implementation changes. If a change
replaces an architectural decision, follow the [ADR process](adr/README.md#recording-a-decision)
so the original reasoning remains available.
