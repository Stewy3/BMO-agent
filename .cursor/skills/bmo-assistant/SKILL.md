---
name: bmo-assistant
description: >-
  Project context for Be More Agent (BMO), a localized Adventure Time BMO
  desktop assistant on a Raspberry Pi used as an on-device AI systems research
  project. Use when developing, debugging, or reviewing features for this
  agent, including agent.py, StateManager, BaseSkill plugins, fast actions,
  wake word, Silero follow-up listening, Whisper, Ollama, streamed Piper TTS,
  camera routing, procedural faces, RMS lip-sync, sounds, conversation memory, config.json, or the
  Raspberry Pi runtime.
---

# BMO assistant

BMO is a local, on-device desktop assistant. The character is BMO from Adventure Time (pronounced "beemo"): a small robot friend on the desk. The codebase is a research system for localized AI, not a cloud chatbot.

Read [Design.md](../../../Design.md) in full before editing, then [architecture.md](architecture.md) for the running implementation. The design includes future modules. Work only on the requested milestone and files; never rewrite `agent.py` wholesale.

## Architecture decisions

Before changing behavior, consult the [ADR index](../../../docs/adr/README.md) and read the relevant accepted records. For face or audio work, start with [state ownership](../../../docs/adr/0001-centralized-state-management.md), [playback timing](../../../docs/adr/0004-sentence-streamed-tts.md), and [procedural face rendering](../../../docs/adr/0007-procedural-face-rendering.md).

Preserve accepted decisions unless the user explicitly authorizes a replacement. For a significant new choice, recommend a [new ADR](../../../docs/adr/template.md) and follow the [recording process](../../../docs/adr/README.md#recording-a-decision) when documentation is in scope. Supersede rather than rewrite historical reasoning. Routine implementation changes only need the runtime reference kept current.

## Current baseline

`main` includes Milestone 1 (state manager and skill registry), Milestone 2 (follow-up conversation, paired history and sentence-streamed TTS), and 2.1 (camera intent checks, recovery and compound farewells). The owner tested these changes on the Pi. The Milestone 2.1 baseline has 75 passing tests.

`dynamic_face` adds Milestone 3: a retained Tk Canvas targeting 60 FPS, batched transcript updates, and Piper-only RMS mouth animation. The Pi owner confirmed that short-reply onset and closure line up on the touchscreen/Bluetooth setup. Lip movement follows amplitude rather than words; longer replies can still drift or stutter. The branch baseline is 135 passing tests. See [RMS lip-sync](architecture.md#rms-lip-sync) and [GUI states](architecture.md#gui-states). Milestones 4–5 are not implemented.

## Research intent

- Keep inference, speech recognition, wake word, and speech on the Pi. DuckDuckGo search is the existing network exception.
- Prefer changes that can be observed: state logs, tool traces, latency, and failure modes. A feature that only "feels smarter" with no trace is incomplete.
- Stay inside the Pi 5 budget. The live text model is a small Ollama model (`qwen3:1.7b`). Do not swap in a large model or a cloud API unless the user asks.
- Personality is part of the system under test. New features should still sound like BMO: 1–3 sentences, playful, curious, willing to admit not knowing.

## Where the code runs

| Item | Value |
| --- | --- |
| Machine | Raspberry Pi 5 Model B Rev 1.1, 8 GB, `aarch64`, host `raspberrypi` |
| Tree | `/home/cmoney/be-more-agent` |
| Branch | `main` is the integration branch. Check `git status -sb` for the actual Pi checkout. |
| Remote | https://github.com/Stewy3/BMO-agent (fork of https://github.com/brenpoly/be-more-agent) |
| Run | `./start_agent.sh` or `source venv/bin/activate && python agent.py` |
| Brain | Ollama on localhost. Warmup calls `ollama.generate` for the text model. |
| Ear | OpenWakeWord `wakeword.onnx`, threshold `0.5`, ONNX framework |
| Speech in | `whisper.cpp/build/bin/whisper-cli` with `whisper.cpp/models/ggml-base.en.bin` |
| Speech out | `./piper/piper` and `config.json` `voice_model` (`piper/bmo.onnx`, 22050 Hz) |

Runtime that is installed on the Pi and not in git: `venv/`, `piper/` (binary and voice weights), `whisper.cpp/`, `voices/`, `memory.json`, `input.wav`, and `agent.py` backups. Do not commit those.

`be-more-agent.desktop` still points at `/home/pi/be-more-agent`. The live tree is `/home/cmoney/be-more-agent`.

## Feature rules

1. Keep `agent.py` responsible for turn orchestration and side effects. Tk owns widgets on the main thread; `safe_main_execution` runs on a daemon thread. Keep transcription, inference and playback off the UI thread.
2. `core/state.py` owns `BotStates` and `StateManager`. Read `BotGUI.current_state`; request transitions through `BotGUI.set_state(...)`. Never assign `current_state` or bypass the Tk callback by writing to the manager from a worker.
3. `fast_actions.py` checks `SKILLS` in order before text inference. Implement `BaseSkill` from `skills/base_skill.py` and register an instance for deterministic intents. Return an `ActionResult` request, not spoken text or a hardware side effect. See [Adding a tool](architecture.md#adding-a-tool) for the shared executor and model path.
4. Preserve procedural poses and PNG fallback. `FOLLOW_UP` reuses listening frames in PNG mode; singing always uses the separate PNG sequence. Keep the HUD, camera overlay and Stop singing button on the 800×480 fullscreen display.
5. Sounds are random `.wav` picks from `sounds/<category>/`. Music uses `sounds/music_sounds/` and the `singing` state.
6. Keep the Pi audio safeguards: `sd.stop()` before opening a new input stream, overflow treated as fatal so the listen loop falls back, nearest-neighbor resample for wake word, and the silence gate before OpenWakeWord `predict`.
7. `SYSTEM_PROMPT` combines `system_prompt`, `system_prompt_extras` and `BASE_SYSTEM_PROMPT` in that order. Restart to pick up changes. `load_chat_history` refreshes the system message without erasing conversation history; no memory reset is needed.
8. Treat ALSA rate detection, microphone resampling and Piper playback as frozen unless explicitly in scope. `PIPER_RATE` is 22050 Hz for `piper/bmo.onnx`.
9. Give new config keys safe defaults. Keep credentials out of `config.json` and Git.

## Conversation safeguards

- Reuse `VisibleText`, `SentenceBuffer` and the existing TTS worker. `SPEAKING` can start before Piper produces audio. Only `_finish_reply` after successful playback should invite a follow-up. Never open the mic on `llm_done` or between sentences.
- `follow_up_timeout_sec` defaults to 6.0; 0 disables the window. It limits speech **onset**, not utterance duration. `FOLLOW_UP` (“Still listening...”) differs from wake-word standby (`IDLE`, “Waiting...”). Check whole-utterance exits only on final follow-up transcripts, before acknowledgement or routing.
- Validate the original transcript with `has_camera_intent` on both fast and model paths, including aliases. Keep the single tool-free retry and spoken capture-failure fallback. An imaginary adventure is not a camera request.
- Keep RMS analysis off Tk and audio I/O outside shared locks. The envelope is an estimate, not the speaker clock. Use `BMO_DEBUG=1` to separate frame stalls from envelope timing; `BMO_LIP_SYNC_LEAD_MS=0` gives the unadvanced visual baseline without changing audio. Check the physical speaker and display together before retuning.

## Personality and legal

Speak and write BMO's lines as a friend, not a help desk. Short, a little strange, no encyclopedia voice.

This is a non-commercial fan project. Code is MIT. Do not add Adventure Time video, audio, or images that are not already in the repo. The Piper voice is a local fine-tune, not a studio recording to redistribute casually.

## When you finish a change

- For code changes, run `./venv/bin/python -B -m unittest discover -s tests -v` from the repo root. See [regression checks](architecture.md#regression-checks) for focused tests and Pi smoke checks.
- Say which path you touched: fast action, model tool JSON, GUI state, audio, or config.
- Say how to try it on the Pi (wake word or Enter for push-to-talk, Space to interrupt).
- Call out anything you could not run here (microphone, camera, speaker, Ollama model missing).
- Do not commit unless the user asks. Never commit `memory.json`, session logs, captures, `venv/`, `piper/`, or `whisper.cpp/`.
