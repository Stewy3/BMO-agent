BMO-Agent Software Design Document (DESIGN.md)

> **AI Assistant Instruction:** Read this entire document before modifying any files. Never perform a full rewrite of agent.py. Adhere strictly to the **System Invariants**, **Target Architecture**, and **Phased Milestones** below. Only modify the files explicitly listed in the active milestone.  
---

1\. Context & Scope

* **Project:** Stewy3/BMO-agent (forked from brenpoly/be-more-agent)  
* **Goal:** Transform a baseline offline voice assistant into an expressive, interactive desktop companion modeled after the character *BMO* from the cartoon "Adventure Time", adding conversational depth, lip-synced/dynamic face animations, Spotify playback, on-screen mini-games, and smart home control—without rewriting the working audio/LLM core.  
* **Non-Goals:**  
  * Replacing Ollama, Whisper.cpp, Piper TTS, or OpenWakeWord with cloud APIs.  
  * Rewriting the entire codebase into a heavy web framework (e.g., Electron/React) that degrades Pi 5 responsiveness.

---

2\. Hardware & Runtime Constraints (Raspberry Pi 5 — 8GB)

* **Compute & RAM Budget (\~8GB Total):**  
  * OS \+ Desktop Environment \+ GUI: \~1.0–1.5 GB  
  * Ollama LLM (gemma3:1b / qwen3:1.7b kept warm in RAM): \~1.5–2.2 GB  
  * Ollama Vision (moondream, loaded on-demand only): \~1.8 GB  
  * Whisper.cpp \+ Piper TTS \+ OpenWakeWord: \~0.8 GB  
  * **Rule:** Keep keep\_alive enabled for the primary text model so responses stay fast, and unload moondream immediately after vision queries to preserve headroom for games and audio.  
* **Audio Pipeline (Frozen Zone):**  
  * Microphone capture relies on hardware-aware sample rate detection and resampling to avoid ALSA errors.  
  * Piper TTS outputs at the sample rate defined in voices/bmo.onnx.json (default 22050 Hz). Do not alter ALSA buffer/rate logic unless explicitly required.  
* **Display & Input:**  
  * Small DSI/HDMI LCD screen (touchscreen and/or USB controller/keyboard input for mini-games).

---

3\. System Invariants (Rules AI Tools Must Never Violate)

1. **Never Block the Main UI Thread:** Tkinter/Pygame rendering must run on the main thread at a steady frame rate. All Whisper transcription, Ollama inference, Spotify HTTP calls, and smart home requests must execute in background worker threads or async tasks.  
2. **Thread-Safe State Updates:** Background workers must never mutate GUI widgets directly. They must update a central StateManager (or post events to a thread-safe queue.Queue) that the UI loop reads on each tick.  
3. **Preserve Deterministic Fast-Path Routing:** Commands that do not require generative reasoning (music playback, smart home toggles, launching games) must be intercepted by fast\_actions.py *before* hitting Ollama to keep latency near-instant.  
4. **Backward-Compatible Config:** Any new settings added to config.json must have safe fallback defaults in code so existing setups never crash on missing keys.  
5. **Secrets Stay Out of Git:** Spotify tokens, Home Assistant tokens, and API keys must live in .env or a gitignored secrets.json, never in config.json.

---

4\. Repository & Target Module Map

To avoid bloating agent.py, isolate new functionality into clean modules behind clear seams:

text

```
BMO-agent/
├── agent.py                  # Core lifecycle orchestrator & audio/LLM worker loop (Keep lean)
├── fast_actions.py           # Deterministic intent router (intercepts commands before Ollama)
├── config.json               # User settings (models, personality, feature toggles)
├── chat_memory.json          # Rolling conversation history & user context
├── wakeword.onnx             # OpenWakeWord model
├── core/                     # [NEW] Shared infrastructure
│   ├── state.py              # Thread-safe StateManager (IDLE, LISTENING, THINKING, SPEAKING, SINGING, GAMING)
│   └── audio_bus.py          # Audio playback wrapper emitting real-time RMS amplitude for lip-sync
├── ui/                       # [NEW] Rendering & interactive screen modes
│   ├── face_engine.py        # Smooth procedural/layered face renderer + lip-sync mouth shapes
│   └── game_manager.py       # Screen switcher that pauses face loop while a mini-game is active
├── skills/                   # [NEW] Modular capabilities called by fast_actions.py or LLM tools
│   ├── base_skill.py         # Standard interface: can_handle [text]-> bool,execute ; [text] -> ActionResult
│   ├── spotify_skill.py      # Spotipy integration (play, pause, skip, mood playlists)
│   └── smarthome_skill.py    # [FUTURE] Home Assistant REST/MQTT (stubbed until hardware ready)
├── games/                    # [NEW] Self-contained mini-games (Pygame/Tkinter canvas)
│   └── base_game.py          # Standard interface: start(), update(dt), handle_input(), exit()
├── faces/                    # Existing PNG assets (kept as fallback / base layers)
└── sounds/                   # Existing WAV sound effects
```

Use code with caution.  
---

5\. Feature Specifications (Mini-ADRs)

Feature 1: Deeper BMO Personality & Multi-Turn Conversation

* **Goal:** Make BMO sound playful, curious, and coherent across follow-up turns, with faster response times.  
* **Design:**  
  * **Conversation Window (Follow-Up State):** After BMO finishes speaking, keep the microphone active in a short listening window (e.g., 5–8 seconds) without requiring the wake word again, allowing natural back-and-forth dialogue until the user says "thanks/bye" or silence times out.  
  * **Prompt & Clarification:** Structure system\_prompt in config.json with BMO's speech patterns (third-person self-reference, playful curiosity, concise 1–3 sentence replies) and explicit instructions to ask one clarifying question when a request is ambiguous.  
  * **Latency Optimization:** Stream Ollama tokens sentence-by-sentence into Piper TTS so BMO starts speaking the first sentence while the LLM generates the second.  
* **Files Touched:** agent.py, config.json, chat\_memory.json.

Feature 2: Dynamic, Audio-Synced Face Animations

* **Goal:** Replace rigid static PNG cycling with smooth, expressive animations synced to BMO's voice.  
* **Design:**  
  * **Audio Amplitude Envelope:** Modify audio playback (core/audio\_bus.py) to compute real-time RMS volume chunks as Piper audio plays, writing the normalized amplitude (0.0 to 1.0) to StateManager.  
  * **Layered Face Rendering (ui/face\_engine.py):** Separate the face into independent layers on a canvas: background color, eyes (randomized natural blinking, directional glances, squints), eyebrows, and mouth (mapping RMS amplitude thresholds to 4–5 viseme/mouth shapes: closed, slight open, wide open, smile).  
  * **Fallback:** Keep faces/ PNG sequences available if procedural mode is disabled in config.json. Static PNG sequences are needed for singing since the RMS cannot be read for songs played using Spotify.
* **Files Touched:** core/state.py, core/audio\_bus.py, ui/face\_engine.py, agent.py.

Feature 3: Spotify API Connectivity

* **Goal:** Control music playback via voice ("BMO, play Adventure Time lo-fi", "skip song", "pause").  
* **Design:**  
  * Use spotipy with OAuth PKCE cached locally (.cache-spotify).  
  * Route playback commands (play, pause, next, previous, volume) through fast\_actions.py → skills/spotify\_skill.py for zero-LLM-latency execution.  
  * Optional: Lower BMO's listening/TTS volume or pause Spotify automatically when the wake word triggers (ducking).  
* **Files Touched:** fast\_actions.py, skills/spotify\_skill.py, requirements.txt.

Feature 4: On-Screen Mini-Games (Solo & vs. BMO)

* **Goal:** Let users play simple games on BMO's screen via touch/buttons/voice, and eventually play against BMO.  
* **Design:**  
  * Add a PLAYING\_GAME state to core/state.py.  
  * When triggered ("BMO, let's play Pong / Tic-Tac-Toe / Snake"), ui/game\_manager.py swaps the face canvas for the active game module implementing games/base\_game.py.  
  * **Phase A (User Plays):** Touch or USB controller/keyboard input drives the game loop; exiting returns state to IDLE and restores BMO's face.  
  * **Phase B (BMO Plays With User):** Use lightweight rule-based AI (e.g., Minimax for Tic-Tac-Toe, imperfect paddle tracking for Pong) paired with pre-recorded or Piper-generated voice reactions ("Ooh, good move\!", "BMO wins\!").  
* **Files Touched:** core/state.py, ui/game\_manager.py, games/base\_game.py, fast\_actions.py.

Feature 5: Extensible Actions & Future Smart Home Control

* **Goal:** Keep the action router clean so smart home devices (and other plugins) can be dropped in later without modifying agent.py.   
* **Design:**  
  * Standardize fast\_actions.py as a registry of BaseSkill classes (can\_handle(text) \-\> bool, execute(text) \-\> ActionResult).  
  * Leave skills/smarthome\_skill.py as an optional, disabled-by-default plugin targeting Home Assistant's local REST API (or local device libraries like python-kasa / Hue) for when hardware is available to test.   
* **Files Touched:** fast\_actions.py, skills/base\_skill.py, skills/smarthome\_skill.py, config.json.

---

6\. Phased Implementation Roadmap

Build and verify one milestone at a time on the Raspberry Pi before moving to the next:

* **Milestone 1 — Core Decoupling & Plugin Seam (Zero New Features):** Extract core/state.py and formalize the fast\_actions.py \+ skills/base\_skill.py router interface. Verify existing wake word, STT, Ollama, Piper TTS, and face states work identically.  
* **Milestone 2 — Conversational Follow-Up & Streaming TTS:** Add the post-speech wake-word-free FOLLOW\_UP listening window, refine BMO's system prompt for clarifying questions, and stream sentence chunks from Ollama to Piper for faster responses.  
* **Milestone 3 — Dynamic Lip-Synced Face Engine:** Implement core/audio\_bus.py RMS amplitude tracking and ui/face\_engine.py layered blinking \+ mouth animation synced to voice output.  
* **Milestone 4 — Spotify Connectivity:** Build skills/spotify\_skill.py (spotipy OAuth PKCE) and plug it into fast\_actions.py for voice-controlled music playback.  
* **Milestone 5 — Mini-Game Framework & First Game:** Implement ui/game\_manager.py and one starter game (e.g., Tic-Tac-Toe or Pong) with BMO voice reactions.  
* **Future Backlog — Smart Home Control:** Implement skills/smarthome\_skill.py once smart home hardware is available for live testing.

