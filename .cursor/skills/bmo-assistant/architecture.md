# BMO architecture

Runtime reference for [the BMO skill](SKILL.md) through Milestone 3 on `dynamic_face`. At the Milestone 3 review, `main` contains the Milestone 2.1 baseline; the Canvas renderer and RMS lip-sync are on the feature branch. The [roadmap](../../../Design.md) describes future work too.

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
4. `save_audio_buffer` writes the WAV and normally plays a clip from `sounds/ack_sounds/`. Follow-ups defer acknowledgement until the final transcript passes the exit check.
5. `transcribe_audio` runs whisper-cli (English, 4 threads) on the full recording
   and joins all transcript segments. For wake and follow-up turns, the final text replaces
   the draft before `chat_and_respond` runs. If a draft decode fails, the final
   pass still runs; if the final transcript is empty, nothing is sent.
6. `run_turn` returns whether to invite a follow-up. `safe_main_execution` closes any remaining input, waits for TTS, marks `turn_end` and clears the turn trace. On the next iteration it either calls `listen_for_follow_up` or returns to `detect_wake_word_or_ptt`. Conversation turns do not recurse.

## Follow-up and interruption

- `_finish_reply` waits for playback to drain. A successful, uninterrupted spoken response can open `FOLLOW_UP` (“Still listening...”) if `follow_up_timeout_sec > 0`. Greeting clips, music, empty turns and failed playback do not open the window. `IDLE` (“Waiting...”) means standby, not follow-up.
- `listen_for_follow_up` opens one native-rate input stream, reads 30 ms blocks and retains up to 12 blocks (360 ms) of pre-roll. On `no_speech` at the detector's 3 s deadline, it renews the detector, not the mic or the overall timeout. Silero can confirm speech just after the deadline if onset was in time. RMS remains the fallback.
- On speech, the worker starts a new `FOLLOW_UP` turn, enters `LISTENING` and hands the stream, cleanup scope, detector and pre-roll to `_record_wake_command`. It reuses the wake path's live drafts, endpointing and 30 s recording limit. Enter can switch the window to push-to-talk. Silence or capture failure releases the input and returns to standby.
- `is_exit_phrase` runs **only** on the final follow-up transcript. It matches the whole normalized utterance, including compound closings such as “Thanks Beemo. I'm done talking.” An exit skips acknowledgement, routing, TTS and history. “Thanks, but I have another question” continues normally.
- Space cancels listening, follow-up, capture, thinking or speech via `interrupted`, clears queued speech and terminates active Piper. The worker clears cancellation before waiting for a fresh trigger. During singing, Space and **Stop singing** cancel only the current song.

Exit (Escape or the Exit button) saves memory, unloads the text model (`keep_alive=0`), and stops audio.

## Decisions inside a turn

`chat_and_respond` order:

1. Phrases `forget everything` / `reset memory` clear session memory and rewrite `memory.json` with the current system prompt.
2. With `img_path is None`, `detect_fast_action(text)` runs before text inference. Music and time need no Ollama call. Camera requests must pass the [camera checks](#camera-checks).
3. `_model_responses` reads Ollama on a daemon thread through a request-local queue. The turn worker can stop waiting on Space; a late response cannot feed the next turn. Calls use `think=False`, `temperature=0.7`, four threads and top-level `keep_alive=-1` for text or `0` for vision.
4. `stream_reply` feeds only visible content to the HUD and speech. `VisibleText` strips split `<think>` blocks. Accumulated output starting with `{` or containing a JSON object opener or `action:` switches to tool handling. `extract_json_from_text` parses the request.
5. `SentenceBuffer.feed` queues complete sentences while generation continues. It handles multiple sentences in one chunk, split decimals and common abbreviations. `flush` emits a speakable unpunctuated tail only after an uninterrupted plain-text stream.
6. Ordinary model-routed tool results get a non-streaming one-sentence summary. Fast results like the time and local fallbacks use `_speak_reply`. Both streamed and fixed speech finish through `_finish_reply`.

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
| `IMAGE_CAPTURE_TRIGGERED` | Calls `handle_camera_request` for capture, vision handoff or a spoken fallback. |
| `CHAT_FALLBACK::<text>` | Unknown action whose `value` looks like a sentence. Speak that sentence. |
| `INVALID_ACTION` | Speak a short "not sure" line. |
| `SEARCH_EMPTY` / `SEARCH_ERROR` | Fixed spoken fallbacks. DuckDuckGo tries news, then text, region `us-en`, one result. |
| other nonempty string | Speak directly on the fast path; summarize first on the model path. |

`play_music` picks a random WAV in `sounds/music_sounds/`, stops the thinking
loop, and sets state `singing`. The turn worker owns the playback stream,
aborts queued song audio on cancellation, and closes the stream before
returning to idle. The same turn logs `music_stop_requested` (button, Space,
or shutdown) and `music_done` (`finished`, `stopped`, or `error`).

## Camera checks

`has_camera_intent` checks the user's transcript, not model-supplied arguments. A rejected fast match falls through to chat. A rejected model action (`capture_image`, `look` or `see`) gets **one** streamed retry on the same turn with the conversation history and a temporary text-only instruction. Never dispatch a tool from that retry. A second tool request or empty retry gets a local clarification.

Both approved routes use `handle_camera_request`. On success, `capture_image` saves `current_image.jpg` using `rpicam-still` and applies `camera_rotation`. `chat_and_respond` sends the original text and image to Moondream without chat history or fast routing. A vision response cannot trigger another capture. On capture failure, speak the local camera fallback and allow follow-up after playback; interruption or shutdown suppresses it.

## Timing logs

The agent prefixes its logs with UTC wall time (milliseconds). `[TIME]` markers
also include the turn ID, elapsed monotonic time since the detected wake word
or accepted push-to-talk keypress, or estimated follow-up speech onset. `dt`
is the gap since the previous marker for that turn. `trigger` is logged when the worker receives the
trigger, so its elapsed time includes the trigger handoff. Wake `record_closed`
logs `stop` and `detector`, plus `last_speech_audio` (offset in the captured
audio) and `tail` (audio captured since that frame) when speech was detected.
`whisper_preview_first` and `transcript_final` mark the draft and final text
updates in the HUD. For wake-score debug logs, set `BMO_DEBUG=1`.

- Turn 0 covers startup, standby and the window between turns: `follow_up_open`, `follow_up_speech_detected`, `follow_up_timeout` or `follow_up_cancelled`. Accepted speech gets a new `trigger source=FOLLOW_UP`; `follow_up_exit` belongs to that turn.
- Measure trigger-to-output with the first `tts_audio_submit` elapsed time, not its `dt`. Compare `llm_first_content`, `tts_first_sentence`, `tts_queued`, `tts_start`, `tts_first_pcm` and `llm_done` on the same turn. Audio submission can precede `llm_done`. `tts_done` is per utterance, not proof of success; `turn_end` follows the worker's TTS wait.
- For an unexpected return to standby, check `tool_intent_rejected`, `tool_retry_start` / `tool_retry_done`, `camera_failed` / `camera_fallback`, `record_failed` and `tts_failed` before attributing it to the timeout.
- `BMO_DEBUG=1 bash ./start_agent.sh` enables `[FACE_STATS]` (callback cadence, frame intervals, render and transcript costs) and `[FACE_STALL]` (worst gaps of at least 100 ms, with measured work and unattributed time). A long frame gap is not necessarily expensive Canvas math or a text callback; some gaps occurred with neither. Tk callback FPS is not the measured display presentation rate.
- `[LIP_SYNC]` reports one summary per Piper utterance. With `clock=turn_ms`, compare `first_voiced_submit_ms`, `first_envelope_due_ms` (unadvanced), `first_visual_due_ms` (corrected), `first_mouth_published_ms` and `first_mouth_rendered_ms`. `mouth_cleared_ms` is the software reset, not the last displayed motion. `reported_latency_ms` is a PortAudio estimate and `visual_lead_ms` is the applied advance. None of these markers measures when sound reaches the listener or pixels reach the screen.

## Memory

The live file is `memory.json`, not the roadmap's `chat_memory.json`. Startup builds `SYSTEM_PROMPT` from `system_prompt`, `system_prompt_extras` and `BASE_SYSTEM_PROMPT`, in that order. `load_chat_history` refreshes index 0 and keeps up to 10 saved user/assistant **messages**. Restart after prompt edits; do not wipe history to apply them.

Text calls use `_history() + [user_msg]`. `_history()` combines the system message with the latest 10 messages across loaded and session history. `_finish_reply(text, reply)` records a user/assistant pair only after successful playback, including spoken fast results and camera fallbacks. Retry and vision handoffs must not duplicate the pair. `save_chat_history` writes the bounded history on exit or reset.

## Audio

Input device comes from `config.json` `input_device` (name substring or index). `null` means PortAudio default. Sample rate tries `input_sample_rate`, then the device default, then 48000, 44100, 32000, 16000.

Wake word always wants 16 kHz frames of 1280 samples. If the mic rate differs, the listen loop nearest-neighbor decimates. Prediction is skipped when peak amplitude is 200 or below.

For wake-turn endpointing, OpenWakeWord's Silero ONNX model runs on one CPU
thread in the capture worker. It receives 30 ms frames from a 16 kHz side
stream; the native-rate recording still goes to Whisper. `setup.sh` provisions
the matching weights only if absent. Missing weights or inference errors fall
back to the volume threshold with the same timeouts.

Piper is spawned per utterance: `./piper/piper --model <voice> --output-raw`. `speak` reads up to 4096 bytes of mono int16 PCM. It writes the bytes to the existing blocking `RawOutputStream` with a 2048-frame block size, at 22050 Hz or the output device's rate after the existing resampling fallback.

`queue_tts` stores `(text, timing)` and signals `tts_condition`. `_tts_worker` sets `tts_active` when dequeuing, calls `speak`, updates `playback_ok` and notifies waiters. `begin_turn` resets `playback_ok`; a failed utterance keeps it false for that turn. Except during shutdown, `wait_for_tts` requires both an empty queue and an inactive worker. Normal output drains on stream close; interruption aborts it. Do not add a fixed post-speech delay or a second playback path.

Thinking clips loop from `sounds/thinking_sounds/` while `thinking_sound_active` is set. Music and TTS both use the output device, so thinking audio is cleared before a song.

## RMS lip-sync

Only procedural mode enables [`SpeechEnvelope`](../../../core/audio_bus.py). The Piper worker observes output PCM **after** any resampling, at the actual output rate. A full 22050 Hz read gives five ~18.6 ms RMS windows without changing the PCM bytes or write sizes. The envelope uses a 0.006 noise floor, fixed gain of 8, and 15 ms attack / 35 ms release. Sound effects and music never feed it.

The worker timestamps the envelope at submission and retains up to 64 windows, not audio. The timeline estimates playback using reported stream latency and submitted sample durations; a write underflow re-anchors the estimate. The existing Tk tick samples this timeline, skips expired windows and publishes `mouth_openness` to `StateManager`. No additional audio stream or timing thread is involved. Keep locks outside audio I/O and let the existing playback/drain lifecycle control follow-ups. Completion, failure, Space, shutdown and renderer fallback clear pending mouth motion; stale utterances cannot republish it.

The app requests a 186 ms visual advance, capped at 200 ms and at the stream's reported latency (zero advance if latency is unavailable). It advances the visual sample time, not the audio or the underlying timeline. Launch with `BMO_DEBUG=1 BMO_LIP_SYNC_LEAD_MS=0 bash ./start_agent.sh` for an unadvanced comparison; omit the override to restore the default. Keep the same screen and speaker between runs. On the tested Bluetooth route the applied advance was 185.76 ms; the owner confirmed short-reply onset and closure aligned. The envelope tracks loudness, not phonemes. Longer replies can still appear to drift, and frame stalls remain a separate issue. Confirm physical sync with the screen and audible speaker in the same recording before changing calibration.

## GUI states

`core/state.py` defines the nine `BotStates` strings: `idle`, `follow_up`, `listening`,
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

With `procedural_face` enabled, [`FaceAnimator` and `FaceEngine`](../../../ui/face_engine.py) use elapsed time and retained Canvas items for blinking, gaze, breathing and mouth shapes. `BotGUI.update_animation` owns one frame timer with a 60 FPS target and skips missed deadlines. It reads state, expression and mouth openness together via `StateManager.face_snapshot()`. During `SPEAKING`, the animator uses the already-smoothed audio envelope directly; a `SPEAKING` state or `tts_active` alone cannot start mouth motion.

PNG mode remains available via `procedural_face=false` or after a procedural renderer failure. `load_animations` loads eight PNG sequences at 800×480 and aliases `FOLLOW_UP` to `LISTENING`. PNG frames cycle every 500 ms except speaking (random frame, 50 ms) and singing (sequential, 100 ms). Singing always uses PNGs and retains its separate playback stream.

The transcript HUD opens on wake and follow-up turns. Click the face to show or hide
the transcript, status line, and Exit button. Camera overlay appears during
thinking and speaking when an image path is set. The **Stop singing** button
is independent of the HUD.

`TranscriptUpdates` preserves FIFO order across bot text appends and Whisper draft/final callbacks. Tk coalesces adjacent text into one pending drain with 40 ms streamed batches of up to 2048 characters. Draft/final callbacks remain ordering boundaries, and the final transcript still reaches the Tk idle barrier before routing. Batching reduces widget calls but does not guarantee that each callback is fast.

## Config keys that matter

| Key | Used by |
| --- | --- |
| `text_model` | Chat and warmup. Live value `qwen3:1.7b`. `setup.sh` still pulls `gemma3:1b`. |
| `vision_model` | Image turns. Live value `moondream`. |
| `voice_model` | Piper `--model`. Live value `piper/bmo.onnx`. |
| `follow_up_timeout_sec` | Speech-start window. Numeric 0–60 seconds; 0 disables it. Missing or invalid values default to 6.0. |
| `procedural_face` | Boolean, defaults to `true`. `false` selects PNGs and disables RMS lip-sync. Singing uses PNGs either way. |
| `system_prompt` | BMO identity and personality. Missing, blank or non-string values use `DEFAULT_CONFIG`. |
| `system_prompt_extras` | Concise spoken style and one clarifying question for vague requests. Same fallback rules. |
| `camera_rotation` | Degrees applied after `rpicam-still`. Live value `180`. |
| `chat_memory` | Present in config. The save/load path does not consult it. |
| `input_device` / `input_sample_rate` | Mic selection. Live rate `44100`. |

## Adding a tool

1. For another phrase for an existing regex skill, extend its `ACTION_PATTERNS` entry. For a new regex skill, also set `DEFAULT_VALUES`, subclass `_PatternSkill` with the matching `action`, and register an instance in `SKILLS`.
2. For custom matching, implement `BaseSkill.can_handle(text) -> bool` and `execute(text) -> ActionResult`. Register the instance at an intentional priority. Keep matching and request construction free of side effects.
3. For a new action, update `VALID_TOOLS` and dispatch inside `BotGUI._execute_action_and_get_result`. Accept `value` or `query`. Return text or an existing sentinel; preserve the timing wrapper and caller's TTS handling.
4. If the model should also invoke it, update `BASE_SYSTEM_PROMPT` with a JSON example. Test model routing separately from fast routing.
5. Cover matches, misses, priority conflicts and exact request dictionaries in `tests/test_fast_actions.py`. Check actual call counts and timing in `tests/test_agent_timing.py`; camera handoff should not trigger text inference.

## Regression checks

Run `./venv/bin/python -B -m unittest discover -s tests -v` from the project root. Start with `test_follow_up.py`, `test_conversation_memory.py`, `test_sentence_streaming.py` and `test_camera_recovery.py` for Milestone 2 behavior. For Milestone 3, use `test_face_engine.py`, `test_audio_bus.py`, `test_tts_lip_sync.py` and `test_transcript_batching.py`; retain state, timing, live transcription and music regressions.

On the Pi, try a wake turn, a reply without the wake word, silence, a compound farewell, Enter for push-to-talk and Space during speech. Check that a forest adventure stays conversational and that an explicit photo request gets vision or a spoken failure. Verify the listening face, camera overlay and Stop singing button with the HUD hidden. Mocks do not validate physical playback or display timing.
