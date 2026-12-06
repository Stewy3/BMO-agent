---
name: bmo-assistant
description: >-
  Project context for Be More Agent (BMO), a localized Adventure Time BMO
  desktop assistant on a Raspberry Pi used as an on-device AI systems research
  project. Use when developing, debugging, or reviewing features for this
  agent, including agent.py, fast actions, Ollama, Whisper, Piper, wake word,
  faces, sounds, memory, config.json, or the Raspberry Pi runtime.
---

# BMO assistant

BMO is a local, on-device desktop assistant. The character is BMO from Adventure Time (pronounced "beemo"): a small robot friend on the desk. The codebase is a research system for localized AI, not a cloud chatbot.

Read [architecture.md](architecture.md) before changing the conversation loop, audio path, tools, or GUI.

## Research intent

Edit this section when the research question changes.

- Keep inference, speech recognition, wake word, and speech on the Pi. DuckDuckGo search is the existing network exception.
- Prefer changes that can be observed: state logs, tool traces, latency, and failure modes. A feature that only "feels smarter" with no trace is incomplete.
- Stay inside the Pi 5 budget. The live text model is a small Ollama model (`qwen3:1.7b`). Do not swap in a large model or a cloud API unless the user asks.
- Personality is part of the system under test. New features should still sound like BMO: 1–3 sentences, playful, curious, willing to admit not knowing.

## Where the code runs

| Item | Value |
| --- | --- |
| Machine | Raspberry Pi 5 Model B Rev 1.1, 8 GB, `aarch64`, host `raspberrypi` |
| Tree | `/home/cmoney/be-more-agent` |
| Live branch | `bmo_config` (pushed). GitHub default branch is `main`. |
| Remote | https://github.com/Stewy3/BMO-agent (fork of https://github.com/brenpoly/be-more-agent) |
| Run | `./start_agent.sh` or `source venv/bin/activate && python agent.py` |
| Brain | Ollama on localhost. Warmup calls `ollama.generate` for the text model. |
| Ear | OpenWakeWord `wakeword.onnx`, threshold `0.5`, ONNX framework |
| Speech in | `whisper.cpp/build/bin/whisper-cli` with `whisper.cpp/models/ggml-base.en.bin` |
| Speech out | `./piper/piper` and `config.json` `voice_model` (`piper/bmo.onnx`, 22050 Hz) |

`main` has the BMO code (music, singing faces, fast actions, wake-word ONNX load, voice clips). `bmo_config` only changes `config.json`: text model `qwen3:1.7b`, voice `piper/bmo.onnx`, camera rotation `180`, and the BMO personality strings. `origin/fix/setup-and-agent-bugs` is unmerged.

Runtime that is installed on the Pi and not in git: `venv/`, `piper/` (binary and voice weights), `whisper.cpp/`, `voices/`, `memory.json`, `input.wav`, and `agent.py` backups. Do not commit those.

`be-more-agent.desktop` still points at `/home/pi/be-more-agent`. The live tree is `/home/cmoney/be-more-agent`.

## Feature rules

1. Change the smallest surface that implements the feature. `agent.py` is the loop. `fast_actions.py` is the regex bypass. `config.json` is hardware and personality. Faces and sounds are assets.
2. A new tool needs all of these, or it will only work on one path:
   - a regex in `fast_actions.py` when the phrase is unambiguous
   - an entry in `VALID_TOOLS` and a branch in `execute_action_and_get_result`
   - an example in `BASE_SYSTEM_PROMPT` so the model can emit the JSON
   - a spoken result, or an explicit `ACTION_COMPLETE_NO_TTS` / `IMAGE_CAPTURE_TRIGGERED` return
3. GUI updates go through `master.after`. The Tk main thread owns the window. `safe_main_execution` runs on a daemon thread.
4. A new face state needs a `BotStates` value, a `faces/<state>/` PNG sequence, and a line in `load_animations`. The canvas is 800×480, fullscreen.
5. Sounds are random `.wav` picks from `sounds/<category>/`. Music uses `sounds/music_sounds/` and the `singing` state.
6. Keep the Pi audio safeguards: `sd.stop()` before opening a new input stream, overflow treated as fatal so the listen loop falls back, nearest-neighbor resample for wake word, and the silence gate before OpenWakeWord `predict`.
7. `config.json` key `system_prompt` is not read. The live prompt is `BASE_SYSTEM_PROMPT` in `agent.py` plus `system_prompt_extras`. Saved `memory.json` freezes the old system message until memory is reset. If you change personality, update the live prompt path and say that memory must be reset.
8. Leave `PIPER_RATE` at 22050 unless the voice JSON `audio.sample_rate` changes. `inference.length_scale` on `piper/bmo.onnx` is `1`.

## Personality and legal

Speak and write BMO's lines as a friend, not a help desk. Short, a little strange, no encyclopedia voice.

This is a non-commercial fan project. Code is MIT. Do not add Adventure Time video, audio, or images that are not already in the repo. The Piper voice is a local fine-tune, not a studio recording to redistribute casually.

## When you finish a change

- Say which path you touched: fast action, model tool JSON, GUI state, audio, or config.
- Say how to try it on the Pi (wake word or Enter for push-to-talk, Space to interrupt).
- Call out anything you could not run here (microphone, camera, speaker, Ollama model missing).
- Do not commit unless the user asks. Never commit `memory.json`, audio captures, `venv/`, `piper/`, or `whisper.cpp/`.
