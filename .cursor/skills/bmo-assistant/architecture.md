# BMO architecture

Reference for the skill in `SKILL.md`. Edit this when the loop changes.

## Turn loop

`BotGUI.__init__` loads the wake-word model, faces, and starts `safe_main_execution` on a daemon thread. Tk stays on the main thread.

1. `warm_up_logic` pins the text model in Ollama (`keep_alive=-1`) and plays a random greeting from `sounds/greeting_sounds/`.
2. `detect_wake_word_or_ptt` listens until OpenWakeWord scores above `0.5`, Enter toggles push-to-talk, or stdin gets a line. If the model file is missing, the loop waits for push-to-talk only.
3. Wake path keeps the mic stream open into `record_voice_adaptive`.
   `WakeSpeechDetector` uses Silero to allow up to 3 s for speech to start,
   then stop after ~0.8 s without speech (max 30 s of capture). No speech
   within the grace window returns to idle without acknowledgement or processing.
   `LiveWhisper` decodes growing audio snapshots on a worker; one draft at
   a time, with no pending backlog. The drafts replace one `YOU:` line in the
   HUD. Push-to-talk records until Enter again and has no live drafts.
4. The recording is written to WAV and an ack clip from `sounds/ack_sounds/` plays.
5. `transcribe_audio` runs whisper-cli (English, 4 threads) on the full recording
   and joins all transcript segments. For a wake turn, the final text replaces
   the draft before `chat_and_respond` runs. If a draft decode fails, the final
   pass still runs; if the final transcript is empty, nothing is sent.

Space during speaking or thinking sets `interrupted`, clears the TTS queue,
and kills the Piper process. During singing, Space and the **Stop singing**
button cancel only the current song, allowing the next turn to run normally.

Exit (Escape or the Exit button) saves memory, unloads the text model (`keep_alive=0`), and stops audio.

## Decisions inside a turn

`chat_and_respond` order:

1. Phrases `forget everything` / `reset memory` clear session memory and rewrite `memory.json` with the current system prompt.
2. If there is no image, `detect_fast_action` runs first. A match never calls Ollama. Handled today: `play_music`, `get_time`, `capture_image`.
3. Otherwise `ollama.chat` streams with `OLLAMA_OPTIONS` (`temperature` 0.7, 4 threads, model kept loaded).
4. If the stream contains `{"` or `action:`, the rest is treated as a tool call. `extract_json_from_text` parses the first `{...}` object.
5. Plain text is spoken sentence by sentence (split on `.!?` or newline) through the TTS queue.
6. Tool results other than the sentinels below get a second non-streaming Ollama call: "Summarize this result in one short sentence."

Sentinels from `execute_action_and_get_result`:

| Return | Meaning |
| --- | --- |
| `ACTION_COMPLETE_NO_TTS` | Music (or similar) already played. Return to idle. |
| `IMAGE_CAPTURE_TRIGGERED` | `rpicam-still` saved `current_image.jpg`, rotated by `camera_rotation`, then the same user text is sent again with the image to `vision_model`. |
| `CHAT_FALLBACK::<text>` | Unknown action whose `value` looks like a sentence. Speak that sentence. |
| `INVALID_ACTION` | Speak a short "not sure" line. |
| `SEARCH_EMPTY` / `SEARCH_ERROR` | Fixed spoken fallbacks. DuckDuckGo tries news, then text, region `us-en`, one result. |
| any other string | Summarize with the LLM and speak it. |

`play_music` picks a random WAV in `sounds/music_sounds/`, stops the thinking
loop, and sets state `singing`. The turn worker owns the playback stream,
aborts queued song audio on cancellation, and closes the stream before
returning to idle. The same turn logs `music_stop_requested` (button, Space,
or shutdown) and `music_done` (`finished`, `stopped`, or `error`).

Vision messages are a single user turn with `images`. They do not include chat memory.

## Timing logs

The agent prefixes its logs with UTC wall time (milliseconds). `[TIME]` markers
also include the turn ID, elapsed monotonic time since the detected wake word
or accepted push-to-talk keypress, and `dt` since the previous marker for that
turn. Turn 0 is startup/idle. `trigger` is logged when the worker receives the
trigger, so its elapsed time includes the trigger handoff. Wake `record_closed`
logs `stop` and `detector`, plus `last_speech_audio` (offset in the captured
audio) and `tail` (audio captured since that frame) when speech was detected.
`whisper_preview_first` and `transcript_final` mark the draft and final text
updates in the HUD. `turn_end` marks the main-loop boundary; already-running TTS can
finish after it, with its original turn ID. For wake-score debug logs, set
`BMO_DEBUG=1`.

## Memory

`memory.json` is a list of chat messages. Index 0 is the system prompt captured at last save or reset. `save_chat_history` keeps the system message plus the last 10 conversation turns. Session memory is appended in the process and only some paths write the assistant turn back (streamed chat and the summary path). Fast actions that speak a tool result do not append to `session_memory`.

## Audio

Input device comes from `config.json` `input_device` (name substring or index). `null` means PortAudio default. Sample rate tries `input_sample_rate`, then the device default, then 48000, 44100, 32000, 16000.

Wake word always wants 16 kHz frames of 1280 samples. If the mic rate differs, the listen loop nearest-neighbor decimates. Prediction is skipped when peak amplitude is 200 or below.

For wake-turn endpointing, OpenWakeWord's Silero ONNX model runs on one CPU
thread in the capture worker. It receives 30 ms frames from a 16 kHz side
stream; the native-rate recording still goes to Whisper. `setup.sh` provisions
the matching weights only if absent. Missing weights or inference errors fall
back to the volume threshold with the same timeouts.

Piper is spawned per utterance: `./piper/piper --model <voice> --output-raw`. Playback is 22050 Hz mono int16, or resampled to the output device rate if 22050 is rejected.

Thinking clips loop from `sounds/thinking_sounds/` while `thinking_sound_active` is set. Music and TTS both use the output device, so thinking audio is cleared before a song.

## GUI states

`BotStates`: `idle`, `listening`, `thinking`, `speaking`, `singing`, `error`, `capturing`, `warmup`.

PNGs in `faces/<state>/` are resized to 800×480 and cycled every 500 ms, except speaking (random frame, 50 ms) and singing (sequential, 100 ms). Missing art falls back to idle, then a blue frame.

The transcript HUD opens on a wake-word turn. Click the face to show or hide
the transcript, status line, and Exit button. Camera overlay appears during
thinking and speaking when an image path is set. The **Stop singing** button
is independent of the HUD.

## Config keys that matter

| Key | Used by |
| --- | --- |
| `text_model` | Chat and warmup. Live value `qwen3:1.7b`. `setup.sh` still pulls `gemma3:1b`. |
| `vision_model` | Image turns. Live value `moondream`. |
| `voice_model` | Piper `--model`. Live value `piper/bmo.onnx`. |
| `system_prompt_extras` | Appended to `BASE_SYSTEM_PROMPT`. |
| `system_prompt` | Stored in `config.json` only. `agent.py` ignores it. |
| `camera_rotation` | Degrees applied after `rpicam-still`. Live value `180`. |
| `chat_memory` | Present in config. The save/load path does not consult it. |
| `input_device` / `input_sample_rate` | Mic selection. Live rate `44100`. |

## Adding a tool

1. Add patterns and a default value in `fast_actions.py` if a short spoken phrase should skip the LLM.
2. Add the action name to `VALID_TOOLS` and implement it in `execute_action_and_get_result`. Accept both `value` and `query`.
3. Add a one-line JSON example to `BASE_SYSTEM_PROMPT` so the model path matches the fast path.
4. If the tool should show a new face, add the state, the folder, and the loader list.
5. Return either a string for the summarizer or one of the sentinels above. Do not start a second TTS path inside the tool unless the return is `ACTION_COMPLETE_NO_TTS`.
