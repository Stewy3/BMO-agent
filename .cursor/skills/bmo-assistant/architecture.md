# BMO architecture

Runtime reference for [the BMO skill](SKILL.md). This describes the merged Milestone 1 code, not the full [roadmap](../../../Design.md).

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
6. After `run_turn` returns, `safe_main_execution` closes any remaining wake input,
   marks `turn_end`, and waits for a fresh trigger. There is no `FOLLOW_UP` state.

Space during speaking or thinking sets `interrupted`, clears the TTS queue,
and kills the Piper process. During singing, Space and the **Stop singing**
button cancel only the current song, allowing the next turn to run normally.

Exit (Escape or the Exit button) saves memory, unloads the text model (`keep_alive=0`), and stops audio.

## Decisions inside a turn

`chat_and_respond` order:

1. Phrases `forget everything` / `reset memory` clear session memory and rewrite `memory.json` with the current system prompt.
2. With `img_path is None`, `detect_fast_action(text)` runs before text inference. Music and time need no Ollama call. Successful camera capture re-enters `chat_and_respond` with the image, skipping the router and calling the vision model once.
3. On a miss or an image turn, `ollama.chat` streams with `think=False` and `OLLAMA_OPTIONS` (`temperature` 0.7, 4 threads).
4. If the stream contains `{"` or `action:`, the rest is treated as a tool call. `extract_json_from_text` parses the first `{...}` object.
5. Plain chat already streams to Piper. When a chunk contains `.`, `!`, `?` or a newline, `chat_and_respond` checks the accumulated `sentence_buffer` and queues eligible text. It does not explicitly flush an unpunctuated tail at end of stream.
6. Ordinary **model-routed** tool results get a second, non-streaming `ollama.chat` call with `think=False` for a one-sentence summary. Fast-path results like the time go directly to TTS.

## Fast actions and execution

`fast_actions.detect_fast_action` applies `text.lower().strip()` once and walks the
`SKILLS` tuple. The first `can_handle(text)` match wins, regardless of phrase
position. Only that skill's `execute(text)` runs. No match returns `None`.

1. `PlayMusicSkill` → `play_music` / `random`
2. `GetTimeSkill` → `get_time` / `now`
3. `CaptureImageSkill` → `capture_image` / `environment`

`skills/base_skill.py` defines the `BaseSkill` interface and `ActionResult`, a
`TypedDict` with string keys `action` and `value`. This is a request, not the
result of playback, capture or inference. Both this request and model-generated
tool JSON go through `BotGUI.execute_action_and_get_result` for timing, then
`_execute_action_and_get_result` for aliases, validation and dispatch.
`search_web` is model-routed only.

Sentinels from `execute_action_and_get_result`:

| Return | Meaning |
| --- | --- |
| `ACTION_COMPLETE_NO_TTS` | Music (or similar) already played. Return to idle. |
| `IMAGE_CAPTURE_TRIGGERED` | Requests `capture_image()`. On success, send the same text with `current_image.jpg` (rotated by `camera_rotation`) to `vision_model`. |
| `CHAT_FALLBACK::<text>` | Unknown action whose `value` looks like a sentence. Speak that sentence. |
| `INVALID_ACTION` | Speak a short "not sure" line. |
| `SEARCH_EMPTY` / `SEARCH_ERROR` | Fixed spoken fallbacks. DuckDuckGo tries news, then text, region `us-en`, one result. |
| other nonempty string | Speak directly on the fast path; summarize first on the model path. |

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

The live file is `memory.json`, not the roadmap's `chat_memory.json`. Index 0
is the saved system message. A fresh history or reset uses `BASE_SYSTEM_PROMPT`
plus `system_prompt_extras`. `save_chat_history` keeps that first message and
up to 10 subsequent **messages**, not 10 user/assistant pairs.

Text requests include `permanent_memory + session_memory + [user_msg]`.
The current user message is not appended to `session_memory`. Streamed chat,
tool summaries and `CHAT_FALLBACK` append assistant messages; direct fast
actions do not. Do not assume complete turn pairs when testing follow-ups.

## Audio

Input device comes from `config.json` `input_device` (name substring or index). `null` means PortAudio default. Sample rate tries `input_sample_rate`, then the device default, then 48000, 44100, 32000, 16000.

Wake word always wants 16 kHz frames of 1280 samples. If the mic rate differs, the listen loop nearest-neighbor decimates. Prediction is skipped when peak amplitude is 200 or below.

For wake-turn endpointing, OpenWakeWord's Silero ONNX model runs on one CPU
thread in the capture worker. It receives 30 ms frames from a 16 kHz side
stream; the native-rate recording still goes to Whisper. `setup.sh` provisions
the matching weights only if absent. Missing weights or inference errors fall
back to the volume threshold with the same timeouts.

Piper is spawned per utterance: `./piper/piper --model <voice> --output-raw`. Playback is 22050 Hz mono int16, or resampled to the output device rate if 22050 is rejected.

`queue_tts` stores `(text, timing)` for `_tts_worker`, which sets `tts_active`
when it dequeues an item and clears it after `speak` finishes. `wait_for_tts`
checks both the queue and `tts_active`, and can return early on interruption.
Neither `llm_done` nor the displayed face proves playback has finished. Reuse
this queue and its timing markers rather than starting a second Piper path.

Thinking clips loop from `sounds/thinking_sounds/` while `thinking_sound_active` is set. Music and TTS both use the output device, so thinking audio is cleared before a song.

## GUI states

`core/state.py` defines the eight `BotStates` strings: `idle`, `listening`,
`thinking`, `speaking`, `singing`, `error`, `capturing`, `warmup`.
Each `BotGUI` owns one `StateManager`, initially `WARMUP`. The manager protects
reads and writes with a lock. `current_state` and `is_state(state)` read it;
`set_state(state)` atomically returns whether the value changed.

`BotGUI.current_state` is a read-only property. Use
`BotGUI.set_state(state, msg="", cam_path=None, *, music=None)` for transitions:

1. The call captures the turn's timing trace and schedules `master.after(0, _update)`. The visible state does **not** change synchronously.
2. On the Tk thread, `_update` drops requests during shutdown or for an obsolete music session **before** calling `state_manager.set_state(state)`.
3. Only a state change resets the frame index. A status-only change still logs and updates the HUD. The same callback manages the camera overlay and Stop singing button. Do not skip it for duplicate states.

Tests that bypass `BotGUI.__init__` with `__new__` should initialize
`bot.state_manager = StateManager(initial_state)` and drain scheduled callbacks
before asserting a transition.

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

1. For another phrase for an existing regex skill, extend its `ACTION_PATTERNS` entry. For a new regex skill, also set `DEFAULT_VALUES`, subclass `_PatternSkill` with the matching `action`, and register an instance in `SKILLS`.
2. For custom matching, implement `BaseSkill.can_handle(text) -> bool` and `execute(text) -> ActionResult`. Register the instance at an intentional priority. Keep matching and request construction free of side effects.
3. For a new action, update `VALID_TOOLS` and dispatch inside `BotGUI._execute_action_and_get_result`. Accept `value` or `query`. Return text or an existing sentinel; preserve the timing wrapper and caller's TTS handling.
4. If the model should also invoke it, update `BASE_SYSTEM_PROMPT` with a JSON example. Test model routing separately from fast routing.
5. Cover matches, misses, priority conflicts and exact request dictionaries in `tests/test_fast_actions.py`. Check actual call counts and timing in `tests/test_agent_timing.py`; camera handoff should not trigger text inference.
