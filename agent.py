# =========================================================================
#  Be More Agent 🤖
#  A Local, Offline-First AI Agent for Raspberry Pi
#
#  Copyright (c) 2026 brenpoly
#  Licensed under the MIT License
#  Source: https://github.com/brenpoly/be-more-agent
#
#  DISCLAIMER:
#  This software is provided "as is", without warranty of any kind.
#  This project is a generic framework and includes no copyrighted assets.
# =========================================================================

if __name__ == "__main__":
    from session_log import start_session_log

    start_session_log()

import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import threading
import time
import json
import os
import subprocess
import random
import re
import sys
import select
import logging
import atexit
import datetime
import warnings
import wave
from contextlib import ExitStack

LOG = logging.getLogger("bmo")

if __name__ == "__main__":
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        "%(asctime)s.%(msecs)03dZ %(message)s", "%Y-%m-%dT%H:%M:%S"
    )
    formatter.converter = time.gmtime
    handler.setFormatter(formatter)
    LOG.addHandler(handler)
    LOG.setLevel(logging.DEBUG if os.getenv("BMO_DEBUG") == "1" else logging.INFO)
    LOG.propagate = False

# Suppress harmless library warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, module="duckduckgo_search")

# Core dependencies
import sounddevice as sd
import numpy as np
import scipy.signal 

# --- AI ENGINES ---
import openwakeword
from openwakeword.model import Model
import ollama 

# --- WEB SEARCH (Using your working import) ---
from duckduckgo_search import DDGS 

# --- Fast Actions to save Ollama time ---
from fast_actions import detect_fast_action
from speech_endpoint import WakeSpeechDetector, load_silero
from speech_transcription import (
    WHISPER_COMMAND,
    LiveWhisper,
    parse_whisper_output,
    write_audio_wav,
)

class TimingTrace:
    """Monotonic stage timing for a single turn (or for startup/idle)."""

    def __init__(self, turn_id, started_at=None):
        self.turn_id = turn_id
        self.started_at = time.perf_counter() if started_at is None else started_at
        self.last = self.started_at
        self.lock = threading.Lock()

    def mark(self, label, extra=""):
        # Serialize sampling and emission so concurrent TTS and chat markers
        # appear in the same order used to calculate dt.
        with self.lock:
            now = time.perf_counter()
            delta = now - self.last
            self.last = now
            LOG.info(
                "[TIME] turn=%d %s +%.3fs dt=%.3fs%s",
                self.turn_id, label, now - self.started_at, delta,
                f" {extra}" if extra else "",
            )


class MusicPlayback:
    """Cancellation and cleanup for one song, tied to its original turn."""

    def __init__(self, timing):
        self.timing = timing
        self.cancelled = threading.Event()
        self.finished = threading.Event()

    def request_stop(self, source):
        # Callers hold the BotGUI music lock so only the first request logs.
        if not self.cancelled.is_set():
            self.timing.mark("music_stop_requested", extra=f"source={source}")
            self.cancelled.set()

# =========================================================================
# 1. CONFIGURATION & CONSTANTS
# =========================================================================

CONFIG_FILE = "config.json"
MEMORY_FILE = "memory.json"
BMO_IMAGE_FILE = "current_image.jpg"
WAKE_WORD_MODEL = "./wakeword.onnx"
WAKE_WORD_THRESHOLD = 0.5

# HARDWARE SETTINGS
INPUT_DEVICE_NAME = None

DEFAULT_CONFIG = {
    "text_model": "gemma3:1b",
    "vision_model": "moondream",
    "voice_model": "piper/en_GB-semaine-medium.onnx",
    "chat_memory": True,
    "camera_rotation": 0,
    "system_prompt_extras": "",
    "input_device": None,
    "input_sample_rate": None
}

# LLM SETTINGS
OLLAMA_OPTIONS = {
    'keep_alive': '-1',     
    'num_thread': 4,
    'temperature': 0.7,     
    'top_k': 40,
    'top_p': 0.9
}

def load_config():
    config = DEFAULT_CONFIG.copy()
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r") as f:
                user_config = json.load(f)
                config.update(user_config)
        except Exception as e:
            LOG.warning("Config Error: %s. Using defaults.", e)
    return config

CURRENT_CONFIG = load_config()
TEXT_MODEL = CURRENT_CONFIG["text_model"]
VISION_MODEL = CURRENT_CONFIG["vision_model"]

def resolve_input_device(config):
    requested = config.get("input_device")
    if requested in (None, "", "default"):
        return None

    try:
        devices = sd.query_devices()
    except Exception as e:
        LOG.warning("[AUDIO] Device query failed: %s", e)
        return None

    if isinstance(requested, int) or (isinstance(requested, str) and requested.isdigit()):
        index = int(requested)
        if 0 <= index < len(devices):
            return index
        LOG.warning("[AUDIO] Input device index not found: %s", index)
        return None

    requested_lower = str(requested).lower()
    for idx, dev in enumerate(devices):
        LOG.debug("[AUDIO] Index %d: %s (In: %s)", idx, dev.get("name"), dev.get("max_input_channels"))
        if dev.get("max_input_channels", 0) > 0 and requested_lower in dev.get("name", "").lower():
            return idx

    LOG.warning("[AUDIO] Input device name not found: %s", requested)
    return None

INPUT_DEVICE_NAME = resolve_input_device(CURRENT_CONFIG)
if INPUT_DEVICE_NAME is not None:
    try:
        device_info = sd.query_devices(INPUT_DEVICE_NAME)
        LOG.info("[AUDIO] Using input device: %s", device_info.get("name", INPUT_DEVICE_NAME))
    except Exception:
        LOG.info("[AUDIO] Using input device index: %s", INPUT_DEVICE_NAME)

def choose_input_samplerate(device, preferred=None):
    candidates = []
    if preferred:
        candidates.append(preferred)
    try:
        device_info = sd.query_devices(device)
        LOG.debug("[AUDIO] Device info: %s", device_info)
        if "default_samplerate" in device_info:
            candidates.append(int(device_info["default_samplerate"]))
    except Exception as e:
        LOG.warning("[AUDIO] Query failed: %s", e)
        pass

    candidates.extend([48000, 44100, 32000, 16000])
    seen = set()
    for rate in candidates:
        if not rate or rate in seen:
            continue
        seen.add(rate)
        try:
            sd.check_input_settings(device=device, samplerate=rate, channels=1, dtype="int16")
            return rate
        except Exception:
            continue

    return int(candidates[0]) if candidates else 44100

class BotStates:
    IDLE = "idle"             
    LISTENING = "listening"   
    THINKING = "thinking"     
    SPEAKING = "speaking"     
    SINGING = "singing"     
    ERROR = "error"           
    CAPTURING = "capturing" 
    WARMUP = "warmup"       

# --- SYSTEM PROMPT ---
BASE_SYSTEM_PROMPT = """You are a helpful robot assistant running on a Raspberry Pi.
Personality: Cute, helpful, robot.
Style: Short sentences. Enthusiastic.

INSTRUCTIONS:
- If the user asks for a physical action (time, search, photo, music), output JSON.
- If the user asks to play music, play a song, or play something, use the play_music action.
- If the user just wants to chat, reply with NORMAL TEXT.

### EXAMPLES ###

User: What time is it?
You: {"action": "get_time", "value": "now"}

User: Hello!
You: Hi! I am ready to help!

User: Play some music.
You: {"action": "play_music", "value": "random"}

User: Search for news about robots.
You: {"action": "search_web", "value": "robots news"}

User: What do you see right now?
You: {"action": "capture_image", "value": "environment"}

### END EXAMPLES ###
"""

SYSTEM_PROMPT = BASE_SYSTEM_PROMPT + "\n\n" + CURRENT_CONFIG.get("system_prompt_extras", "")

# Sound Directories
greeting_sounds_dir = "sounds/greeting_sounds"
ack_sounds_dir = "sounds/ack_sounds"
thinking_sounds_dir = "sounds/thinking_sounds"
error_sounds_dir = "sounds/error_sounds"
music_sounds_dir = "sounds/music_sounds"

# =========================================================================
# 2. GUI CLASS
# =========================================================================

class BotGUI:
    BG_WIDTH, BG_HEIGHT = 800, 480 
    OVERLAY_WIDTH, OVERLAY_HEIGHT = 400, 300 
    VOICE_DRAFT_TAG = "voice_draft"

    def __init__(self, master):
        self.master = master
        master.title("Pi Assistant")
        master.attributes('-fullscreen', True) 
        master.bind('<Escape>', self.exit_fullscreen)
        
        # Inputs
        master.bind('<Return>', self.handle_ptt_toggle)
        master.bind('<space>', self.handle_speaking_interrupt)
        
        # State
        self.current_state = BotStates.WARMUP
        self.current_volume = 0 
        self.animations = {}
        self.current_frame_index = 0
        self.current_overlay_image = None
        
        self.permanent_memory = self.load_chat_history()
        self.session_memory = []
        self.thinking_sound_active = threading.Event()
        self.thinking_audio_lock = threading.Lock()
        self.music_lock = threading.Lock()
        self.music_playback = None
        
        self.last_ptt_time = 0 
        self.ptt_started_at = None
        self.ptt_event = threading.Event()       
        self.recording_active = threading.Event() 
        self.interrupted = threading.Event() 
        
        self.tts_queue = []          
        self.tts_queue_lock = threading.Lock() 
        self.tts_thread = None       
        self.tts_active = threading.Event()
        self.current_audio_process = None 
        self.exiting = False
        self.turn_id = 0
        self.idle_timing = TimingTrace(0)
        self.turn_timing = None
        self.wake_vad = None
        
        # --- WAKE WORD INITIALIZATION ---
        LOG.info("[INIT] Loading Wake Word...")
        self.oww_model = None
        if os.path.exists(WAKE_WORD_MODEL):
            try:
                self.oww_model = Model(wakeword_model_paths=[WAKE_WORD_MODEL], inference_framework="onnx")
                LOG.info("[INIT] Wake Word Loaded (ONNX).")
            except TypeError:
                try:
                    self.oww_model = Model(wakeword_models=[WAKE_WORD_MODEL])
                    LOG.info("[INIT] Wake Word Loaded (New API).")
                except Exception as e:
                    LOG.error("[INIT] Failed to load wake word model: %s", e)
            except Exception as e:
                LOG.error("[INIT] Failed to load wake word model: %s", e)
        else:
            LOG.error("[INIT] Wake word model not found: %s", WAKE_WORD_MODEL)

        # GUI Setup
        self.background_label = tk.Label(master)
        self.background_label.place(x=0, y=0, width=self.BG_WIDTH, height=self.BG_HEIGHT)
        self.background_label.bind('<Button-1>', self.toggle_hud_visibility) 
        
        self.overlay_label = tk.Label(master, bg='black')
        self.overlay_label.bind('<Button-1>', self.toggle_hud_visibility)
        
        self.response_text = tk.Text(master, height=6, width=60, wrap=tk.WORD, 
                                     state=tk.DISABLED, bg="#ffffff", fg="#000000", font=('Arial', 12)) 
        self.response_text.tag_configure(self.VOICE_DRAFT_TAG, foreground="#555555")
        
        self.status_var = tk.StringVar(value="Initializing...")
        self.status_label = ttk.Label(master, textvariable=self.status_var, background="#2e2e2e", foreground="white")
        
        self.exit_button = ttk.Button(master, text="Exit & Save", command=self.safe_exit)
        self.stop_music_button = ttk.Button(master, text="Stop singing", takefocus=False)
        master.protocol("WM_DELETE_WINDOW", self.safe_exit)
        atexit.register(self.safe_exit)

        self.load_animations()
        self.update_animation() 
        
        threading.Thread(target=self.safe_main_execution, daemon=True).start()

    # --- HELPERS ---

    def extract_json_from_text(self, text):
        try:
            match = re.search(r'\{.*\}', text, re.DOTALL)
            if match:
                return json.loads(match.group(0))
            return None
        except: return None

    def safe_exit(self):
        with self.music_lock:
            if self.exiting:
                return
            self.exiting = True
            music = self.music_playback
            if music is not None:
                music.request_stop("shutdown")
        LOG.info("--- SHUTDOWN SEQUENCE ---")
        try:
            self.stop_music_button.place_forget()
        except tk.TclError:
            pass
        if self.current_audio_process:
            try:
                self.current_audio_process.terminate()
                self.current_audio_process.wait(timeout=1)
            except: pass

        self.recording_active.clear()
        self.ptt_event.set()
        self.thinking_sound_active.clear()
        self.tts_active.clear() 

        # Keep the daemon worker alive long enough to abort/close its stream.
        if music is not None:
            music.finished.wait(timeout=1)
        
        self.save_chat_history()
        
        try:
            ollama.generate(model=TEXT_MODEL, prompt="", keep_alive=0)
        except: pass
        try:
            sd.stop()
        except: pass

        try:
            self.master.quit()
        except Exception:
            pass
        
    def exit_fullscreen(self, event=None):
        self.master.attributes('-fullscreen', False)
        self.safe_exit()

    def toggle_hud_visibility(self, event=None):
        try:
            self.set_hud_visible(not self.response_text.winfo_ismapped())
        except tk.TclError: pass

    def set_hud_visible(self, visible):
        if visible:
            self.response_text.place(relx=0.5, rely=0.82, anchor=tk.S)
            self.status_label.place(relx=0.5, rely=1.0, anchor=tk.S, relwidth=1)
            self.exit_button.place(x=10, y=10)
        else:
            self.response_text.place_forget()
            self.status_label.place_forget()
            self.exit_button.place_forget()

    def handle_ptt_toggle(self, event=None):
        current_time = time.perf_counter()
        if current_time - self.last_ptt_time < 0.5: 
            return 
        self.last_ptt_time = current_time

        if self.recording_active.is_set():
            self.mark("ptt_stop")
            self.recording_active.clear() 
        else:
            if self.current_state == BotStates.IDLE or "Wait" in self.status_var.get():
                self.ptt_started_at = current_time
                self.recording_active.set() 
                LOG.info("[PTT] Toggle ON")
                self.ptt_event.set()

    def request_music_stop(self, music):
        with self.music_lock:
            if self.music_playback is music:
                music.request_stop("button")

    def handle_speaking_interrupt(self, event=None):
        with self.music_lock:
            music = self.music_playback
            if music is not None or self.current_state == BotStates.SINGING:
                if music is not None:
                    music.request_stop("space")
                return "break"
            if self.current_state not in (BotStates.SPEAKING, BotStates.THINKING):
                return
            self.mark("interrupt_requested")
            self.interrupted.set()
        self.thinking_sound_active.clear()
        with self.tts_queue_lock:
            self.tts_queue.clear()
        if self.current_audio_process:
            try: self.current_audio_process.terminate()
            except: pass
        self.set_state(BotStates.IDLE, "Interrupted.")

    def load_animations(self):
        base_path = "faces"
        states = ["idle", "listening", "thinking", "speaking", "singing", "error", "capturing", "warmup"] 
        for state in states:
            folder = os.path.join(base_path, state)
            self.animations[state] = []
            if os.path.exists(folder):
                files = sorted([f for f in os.listdir(folder) if f.lower().endswith('.png')])
                for f in files:
                    img = Image.open(os.path.join(folder, f)).resize((self.BG_WIDTH, self.BG_HEIGHT))
                    self.animations[state].append(ImageTk.PhotoImage(img))
            if not self.animations[state]:
                if state in self.animations.get("idle", []):
                     self.animations[state] = self.animations["idle"]
                else:
                    # Blue screen fallback
                    blank = Image.new('RGB', (self.BG_WIDTH, self.BG_HEIGHT), color='#0000FF')
                    self.animations[state].append(ImageTk.PhotoImage(blank))

    def update_animation(self):
        frames = self.animations.get(self.current_state, []) or self.animations.get(BotStates.IDLE, [])
        if not frames:
            self.master.after(500, self.update_animation)
            return

        if self.current_state == BotStates.SPEAKING:
            speed = 50
            if len(frames) > 1:
                self.current_frame_index = random.randint(1, len(frames) - 1)
            else:
                self.current_frame_index = 0 
        elif self.current_state == BotStates.SINGING:
            speed = 100
            self.current_frame_index = (self.current_frame_index + 1) % len(frames)
        else:
            speed = 500
            self.current_frame_index = (self.current_frame_index + 1) % len(frames)

        self.background_label.config(image=frames[self.current_frame_index])
        self.master.after(speed, self.update_animation)

    @property
    def timing(self):
        return self.turn_timing or self.idle_timing

    def begin_turn(self, source, started_at):
        self.turn_id += 1
        self.turn_timing = TimingTrace(self.turn_id, started_at)
        self.mark("trigger", extra=f"source={source}")

    def mark(self, label, extra=""):
        self.timing.mark(label, extra)

    def queue_tts(self, text):
        timing = self.timing
        with self.tts_queue_lock:
            self.tts_queue.append((text, timing))
            timing.mark("tts_queued")

    def set_state(self, state, msg="", cam_path=None, *, music=None):
        timing = self.timing

        def _update():
            if self.exiting or (music is not None and self.music_playback is not music):
                return
            changed = self.current_state != state or (msg and msg != self.status_var.get())
            if self.current_state != state:
                self.current_state = state
                self.current_frame_index = 0
            if msg: self.status_var.set(msg)
            if changed: timing.mark(f"state={state}", extra=msg)
            if music is not None:
                self.stop_music_button.configure(command=lambda: self.request_music_stop(music))
                self.stop_music_button.place(relx=1.0, x=-10, y=10, anchor=tk.NE, width=140, height=46)
            else:
                self.stop_music_button.place_forget()
            if cam_path and os.path.exists(cam_path) and state in [BotStates.THINKING, BotStates.SPEAKING]:
                try:
                    img = Image.open(cam_path).resize((self.OVERLAY_WIDTH, self.OVERLAY_HEIGHT))
                    self.current_overlay_image = ImageTk.PhotoImage(img)
                    self.overlay_label.config(image=self.current_overlay_image)
                    self.overlay_label.place(x=200, y=90)
                except: pass
            else:
                self.overlay_label.place_forget()
        self.master.after(0, _update)

    def append_to_text(self, text, newline=True):
        def _update():
            self.response_text.config(state=tk.NORMAL)
            if newline: 
                self.response_text.insert(tk.END, text + "\n")
            else: 
                self.response_text.insert(tk.END, text)
            
            self.response_text.see(tk.END)
            self.response_text.config(state=tk.DISABLED)
            
        self.master.after(0, _update)

    def update_voice_transcript(self, text, *, final=False):
        if self.exiting:
            return False
        timing = self.timing
        rendered = threading.Event() if final else None

        def _update():
            try:
                if self.exiting:
                    return
                draft = self.response_text.tag_ranges(self.VOICE_DRAFT_TAG)
                self.response_text.config(state=tk.NORMAL)
                try:
                    if draft:
                        self.response_text.delete(*draft)
                    if text:
                        index = draft[0] if draft else "end-1c"
                        tags = () if final else (self.VOICE_DRAFT_TAG,)
                        self.response_text.insert(index, f"YOU: {text}\n", tags)
                    self.response_text.see(tk.END)
                finally:
                    self.response_text.config(state=tk.DISABLED)
                if text and final:
                    timing.mark("transcript_final")
                elif text and not draft:
                    timing.mark("whisper_preview_first")
            finally:
                if rendered is not None:
                    self.master.after_idle(rendered.set)

        self.master.after(0, _update)
        if rendered is not None:
            # The turn worker waits, leaving Tk free to redraw before routing.
            while not self.exiting and not rendered.wait(0.05):
                pass
        return not self.exiting

    def _stream_to_text(self, chunk):
        def update_text_stream():
            self.response_text.config(state=tk.NORMAL)
            self.response_text.insert(tk.END, chunk)
            self.response_text.see(tk.END) 
            self.response_text.config(state=tk.DISABLED)
        self.master.after(0, update_text_stream)

    # =========================================================================
    # 3. ACTION ROUTER
    # =========================================================================
    
    def execute_action_and_get_result(self, action_data):
        raw = action_data.get("action", "")
        self.mark("action_start", extra=f"action={raw!r}")
        try:
            result = self._execute_action_and_get_result(action_data)
        except Exception:
            self.mark("action_failed", extra=f"action={raw!r}")
            raise
        self.mark("action_done", extra=f"action={raw!r}")
        return result

    def _execute_action_and_get_result(self, action_data):
        raw_action = action_data.get("action", "").lower().strip()
        value = action_data.get("value") or action_data.get("query")
        
        VALID_TOOLS = {
            "get_time", "search_web", "capture_image", "play_music"
        }
        
        ALIASES = {
            "google": "search_web",
            "browser": "search_web",
            "news": "search_web",         
            "search_news": "search_web",
            "look": "capture_image",
            "see": "capture_image", 
            "check_time": "get_time",
            "play_song": "play_music",
            "music": "play_music",
            "random_song": "play_music"
        }

        action = ALIASES.get(raw_action, raw_action)
        LOG.info("ACTION: %r -> %r", raw_action, action)

        if action not in VALID_TOOLS:
            if value and isinstance(value, str) and len(value.split()) > 1:
                return f"CHAT_FALLBACK::{value}"
            return "INVALID_ACTION"

        if action == "get_time":
            now = datetime.datetime.now().strftime("%I:%M %p")
            return f"The current time is {now}."
        
        elif action == "search_web":
            LOG.info("Searching web for: %s", value)
            try:
                # 'us-en' region is often more stable for CLI queries
                with DDGS() as ddgs:
                    results = []
                    # 1. News search
                    try:
                        results = list(ddgs.news(value, region='us-en', max_results=1))
                        if results: 
                            LOG.info("[SEARCH] Found news: %s", results[0].get("title"))
                    except Exception as e: 
                        LOG.warning("[SEARCH] News search error: %s", e)
                    
                    # 2. Text fallback
                    if not results:
                        LOG.info("[SEARCH] No news found, trying text search...")
                        try: 
                            results = list(ddgs.text(value, region='us-en', max_results=1))
                            if results: 
                                LOG.info("[SEARCH] Found text: %s", results[0].get("title"))
                        except Exception as e:
                            LOG.warning("[SEARCH] Text search error: %s", e)

                    if results:
                        r = results[0]
                        # Safe get
                        title = r.get('title', 'No Title')
                        body = r.get('body', r.get('snippet', 'No Body'))
                        return f"SEARCH RESULTS for '{value}':\nTitle: {title}\nSnippet: {body[:300]}"
                    else: 
                        LOG.info("[SEARCH] Search returned 0 results.")
                        return "SEARCH_EMPTY"
            except Exception as e:
                LOG.warning("[SEARCH] Connection/library error: %s", e)
                return "SEARCH_ERROR"
        
        elif action == "play_music":
            song = self.get_random_sound(music_sounds_dir)

            if not song:
                LOG.warning("[MUSIC] No .wav files found.")
                return "ACTION_COMPLETE_NO_TTS"

            LOG.info("[MUSIC] Selected: %s", song)
            self.play_music(song)
            return "ACTION_COMPLETE_NO_TTS"

        elif action == "capture_image":
             return "IMAGE_CAPTURE_TRIGGERED"

        return None

    # =========================================================================
    # 4. CORE LOGIC
    # =========================================================================

    def safe_main_execution(self):
        try:
            if self.oww_model is not None:
                self.wake_vad = load_silero()
            self.warm_up_logic()
            self.tts_active.clear()
            self.tts_thread = threading.Thread(target=self._tts_worker, daemon=True)
            self.tts_thread.start()
            
            while not self.exiting:
                trigger_source, started_at, wake_input = self.detect_wake_word_or_ptt()
                try:
                    if self.exiting:
                        break
                    self.begin_turn(trigger_source, started_at)
                    self.run_turn(trigger_source, wake_input)
                except Exception:
                    self.mark("turn_failed")
                    raise
                finally:
                    if wake_input is not None:
                        wake_input[1].close()
                    if self.turn_timing is not None:
                        self.mark("turn_end", extra=f"interrupted={self.interrupted.is_set()}")
                        self.turn_timing = None
                    
        except Exception as e:
            LOG.exception("Fatal error in BMO's main loop")
            if not self.exiting:
                self.set_state(BotStates.ERROR, f"Fatal Error: {str(e)[:40]}")

    def run_turn(self, trigger_source, wake_input=None):
        if self.interrupted.is_set():
            self.interrupted.clear()
            self.mark("turn_skipped", extra="reason=reset_after_interrupt")
            self.set_state(BotStates.IDLE, "Resetting...")
            return

        live = trigger_source == "WAKE"
        self.set_state(BotStates.LISTENING, "I'm listening!")
        if live:
            self.master.after(0, self.set_hud_visible, True)
            audio_file = self.record_voice_adaptive(wake_input=wake_input)
            if self.exiting:
                return
        elif trigger_source == "PTT":
            audio_file = self.record_voice_ptt()
        else:
            audio_file = self.record_voice_adaptive()

        if not audio_file:
            if live and not self.update_voice_transcript("", final=True):
                return
            self.set_state(BotStates.IDLE, "Heard nothing.")
            return

        if live:
            self.set_state(BotStates.LISTENING, "Checking what I heard...")
        user_text = self.transcribe_audio(audio_file)
        if live and not self.update_voice_transcript(user_text, final=True):
            return
        if not user_text:
            self.set_state(BotStates.IDLE, "Transcription empty.")
            return

        if not live:
            self.append_to_text(f"YOU: {user_text}")
        self.interrupted.clear()
        self.chat_and_respond(user_text, img_path=None)

    def warm_up_logic(self):
        self.set_state(BotStates.WARMUP, "Warming up brains...")
        self.mark("warmup_start", extra=f"model={TEXT_MODEL}")
        try:
            ollama.generate(model=TEXT_MODEL, prompt="", keep_alive=-1)
        except Exception as e:
            LOG.error("Failed to load %s: %s", TEXT_MODEL, e)
            self.mark("warmup_failed")
        else:
            self.mark("warmup_done")
        self.mark("greeting_start")
        self.play_sound(self.get_random_sound(greeting_sounds_dir))
        self.mark("greeting_done")

    def detect_wake_word_or_ptt(self):
        self.set_state(BotStates.IDLE, "Waiting...")
        self.ptt_event.clear()
        
        if self.oww_model: self.oww_model.reset()

        if self.oww_model is None:
            self.mark("wake_ptt_only")
            self.ptt_event.wait()
            self.ptt_event.clear()
            return "PTT", self.ptt_started_at, None

        CHUNK_SIZE = 1280
        OWW_SAMPLE_RATE = 16000

        input_rate = choose_input_samplerate(INPUT_DEVICE_NAME, CURRENT_CONFIG.get("input_sample_rate"))
        use_resampling = (input_rate != OWW_SAMPLE_RATE)
        input_chunk_size = int(CHUNK_SIZE * (input_rate / OWW_SAMPLE_RATE)) if use_resampling else CHUNK_SIZE

        stream_args = {
            "samplerate": input_rate, 
            "channels": 1, 
            "dtype": 'int16', 
            "blocksize": input_chunk_size, 
            "device": INPUT_DEVICE_NAME
        }

        # Try to find a compatible block size and sample rate
        try:
            # First attempt: standard settings
            return self._listen_loop(stream_args, input_chunk_size, CHUNK_SIZE, use_resampling)
        except Exception as e:
            LOG.warning("[AUDIO] Stream failed with defaults: %s. Retrying with loose settings...", e)
            try:
                # Retry with a small fixed block and more buffering.
                stream_args["blocksize"] = 1024
                stream_args["latency"] = "high"
                return self._listen_loop(stream_args, 1024, CHUNK_SIZE, use_resampling=True)
            except Exception as e2:
                LOG.error("[AUDIO] Wake word stream error: %s", e2)
                self.mark("wake_ptt_only")
                self.ptt_event.wait()
                return "PTT", self.ptt_started_at, None

    def _listen_loop(self, stream_args, input_chunk_size, target_chunk_size, use_resampling):
        sd.stop()
        with ExitStack() as input_scope:
            stream = sd.InputStream(**stream_args)
            input_scope.callback(stream.close)
            stream.start()
            self.mark(
                "wake_listening",
                extra=f"rate={stream_args['samplerate']} block={stream_args['blocksize']}",
            )
            while not self.exiting:
                if self.ptt_event.is_set():
                    self.ptt_event.clear()
                    return "PTT", self.ptt_started_at, None

                rlist, _, _ = select.select([sys.stdin], [], [], 0.001)
                if rlist and sys.stdin.readline():
                    return "CLI", time.perf_counter(), None

                data, overflow = stream.read(input_chunk_size)
                if overflow:
                    raise RuntimeError("Audio buffer overflow while listening for the wake word")
                audio_data = data.reshape(-1)
                if use_resampling:
                    # Keep the wake path light enough to avoid Pi input overruns.
                    indices = np.arange(target_chunk_size) * len(audio_data) // target_chunk_size
                    audio_data = audio_data[indices]

                current_max = np.max(np.abs(audio_data))
                if current_max > 200:
                    self.oww_model.predict(audio_data)
                    for model, scores in self.oww_model.prediction_buffer.items():
                        score = scores[-1]
                        if score > WAKE_WORD_THRESHOLD:
                            detected_at = time.perf_counter()
                            LOG.info("[WAKE] Triggered on %r with score: %.2f", model, score)
                            # Leave the mic open so the very next frames go into
                            # the command recording, without including the wake frame.
                            return "WAKE", detected_at, (stream, input_scope.pop_all())
                        if score > 0.1:
                            LOG.debug("[WAKE] Score: %.3f | Vol: %d", score, current_max)
        return None, None, None

    def record_voice_adaptive(self, filename="input.wav", wake_input=None):
        self.mark("record_prep", extra="mode=adaptive")
        if wake_input is not None:
            return self._record_wake_command(filename, wake_input)

        time.sleep(0.5)
        samplerate = choose_input_samplerate(INPUT_DEVICE_NAME, CURRENT_CONFIG.get("input_sample_rate"))

        silence_threshold = 0.006
        silence_duration = 1.5
        max_record_time = 30.0
        buffer = []
        silent_chunks = 0
        chunk_duration = 0.05 
        chunk_size = int(samplerate * chunk_duration)
        
        num_silent_chunks = int(silence_duration / chunk_duration)
        max_chunks = int(max_record_time / chunk_duration)
        recorded_chunks = 0
        silence_confirmed_at = None

        def callback(indata, frames, time_info, status):
            nonlocal silent_chunks, recorded_chunks, silence_confirmed_at
            volume_norm = np.linalg.norm(indata) / np.sqrt(len(indata))
            buffer.append(indata.copy())
            recorded_chunks += 1
            if volume_norm >= silence_threshold:
                silent_chunks = 0
            elif recorded_chunks >= 5:
                silent_chunks += 1
                if silent_chunks >= num_silent_chunks and silence_confirmed_at is None:
                    silence_confirmed_at = time.perf_counter()

        try:
            sd.stop()
            time.sleep(0.2)
            self.mark("record_open_start", extra=f"mode=adaptive rate={samplerate}")
            with sd.InputStream(samplerate=samplerate, channels=1, callback=callback,
                                device=INPUT_DEVICE_NAME, blocksize=chunk_size):
                self.mark("record_opened")
                while silence_confirmed_at is None and recorded_chunks < max_chunks:
                    sd.sleep(int(chunk_duration * 1000))
        except Exception as e: 
            self.mark("record_failed", extra=f"mode=adaptive error={str(e)!r}")
            return None

        if silence_confirmed_at is not None:
            stop = f"silence close_after_detection={time.perf_counter() - silence_confirmed_at:.3f}s"
        else:
            stop = "limit"
        self.mark("record_closed", extra=f"chunks={recorded_chunks} stop={stop}")
        return self.save_audio_buffer(buffer, filename, samplerate)

    def _record_wake_command(self, filename, wake_input):
        stream, input_scope = wake_input
        samplerate = int(stream.samplerate)
        chunk_size = samplerate // 20  # 50 ms
        max_frames = 30 * samplerate
        buffer = []
        try:
            with LiveWhisper(samplerate) as decoder, input_scope:
                detector = WakeSpeechDetector(samplerate, self.wake_vad)
                self.mark("record_opened", extra=f"stream=reused rate={samplerate} detector={detector.backend}")
                preview_enabled = True
                last_draft = ""
                while not self.exiting and detector.frames_read < max_frames:
                    data, overflow = stream.read(min(chunk_size, max_frames - detector.frames_read))
                    if overflow:
                        raise RuntimeError("Audio buffer overflow during command recording")
                    buffer.append(data.astype(np.float32) / 32768)
                    detector.advance(data)
                    if detector.stop_reason is not None:
                        break
                    if preview_enabled:
                        try:
                            draft = decoder.advance(buffer, detector.frames_read, detector.last_speech_frame)
                        except (OSError, RuntimeError, subprocess.SubprocessError) as e:
                            self.mark("whisper_preview_failed", extra=f"error={str(e)!r}")
                            preview_enabled = False
                        else:
                            if draft and draft != last_draft:
                                last_draft = draft
                                self.update_voice_transcript(draft)
        except Exception as e:
            self.mark("record_failed", extra=f"mode=wake error={str(e)!r}")
            return None
        if self.exiting:
            return None

        stop = detector.stop_reason or "limit"
        details = f"chunks={len(buffer)} stop={stop} detector={detector.backend}"
        if detector.last_speech_frame:
            last_speech = detector.last_speech_frame / samplerate
            tail = (detector.frames_read - detector.last_speech_frame) / samplerate
            details += f" last_speech_audio={last_speech:.3f}s tail={tail:.3f}s"
        self.mark("record_closed", extra=details)
        if not detector.last_speech_frame:
            return None
        return self.save_audio_buffer(buffer, filename, samplerate)

    def record_voice_ptt(self, filename="input.wav"):
        self.mark("record_prep", extra="mode=ptt")
        time.sleep(0.5)
        samplerate = choose_input_samplerate(INPUT_DEVICE_NAME, CURRENT_CONFIG.get("input_sample_rate"))

        buffer = []
        def callback(indata, frames, time_info, status): buffer.append(indata.copy())
        
        try:
            # Explicitly close stream if it exists to free hardware
            # This is critical on Pi 5 where hardware contention causes freezes
            sd.stop() 
            time.sleep(0.2)
            self.mark("record_open_start", extra=f"mode=ptt rate={samplerate}")
            
            with sd.InputStream(samplerate=samplerate, channels=1, callback=callback, device=INPUT_DEVICE_NAME):
                self.mark("record_opened")
                while self.recording_active.is_set(): 
                    sd.sleep(50)
        except Exception as e: 
            self.mark("record_failed", extra=f"mode=ptt error={str(e)!r}")
            return None

        self.mark("record_closed", extra="mode=ptt")
        return self.save_audio_buffer(buffer, filename, samplerate)

    def save_audio_buffer(self, buffer, filename, samplerate=16000):
        if not buffer:
            self.mark("record_empty")
            return None
        self.mark("wav_write_start")
        try:
            num_frames = write_audio_wav(filename, buffer, samplerate)
        except (OSError, wave.Error) as e:
            self.mark("wav_write_failed", extra=f"error={str(e)!r}")
            return None
        dur = num_frames / samplerate
        self.mark("wav_written", extra=f"dur={dur:.2f}s rate={samplerate}")
        ack = self.get_random_sound(ack_sounds_dir)
        if ack:
            self.mark("ack_start", extra=os.path.basename(ack))
            self.play_sound(ack)
            self.mark("ack_done")
        return filename

    def transcribe_audio(self, filename):
        self.mark("whisper_start")
        try:
            result = subprocess.run(
                [*WHISPER_COMMAND, "-t", "4", "-f", filename],
                capture_output=True, text=True
            )
            transcription = parse_whisper_output(result.stdout) if result.returncode == 0 else ""
            self.mark("whisper_done", extra=f"exit_code={result.returncode} empty={not transcription}")
            LOG.info("Heard: %r", transcription)
            return transcription
        except Exception as e:
            self.mark("whisper_failed", extra=f"error={str(e)!r}")
            return ""

    def capture_image(self):
        self.set_state(BotStates.CAPTURING, "Watching...")
        self.mark("camera_start")
        try:
            subprocess.run(["rpicam-still", "-t", "500", "-n", "--width", "640", "--height", "480", "-o", BMO_IMAGE_FILE], check=True)
            rotation = CURRENT_CONFIG.get("camera_rotation", 0)
            if rotation != 0:
                img = Image.open(BMO_IMAGE_FILE)
                img = img.rotate(rotation, expand=True) 
                img.save(BMO_IMAGE_FILE)
            self.mark("camera_done")
            return BMO_IMAGE_FILE
        except Exception as e:
            self.mark("camera_failed", extra=f"error={str(e)!r}")
            return None

    # =========================================================================
    # 5. CHAT & RESPOND
    # =========================================================================

    def chat_and_respond(self, text, img_path=None):
        if "forget everything" in text.lower() or "reset memory" in text.lower():
            self.mark("memory_reset_start")
            self.session_memory = []
            self.permanent_memory = [{"role": "system", "content": SYSTEM_PROMPT}]
            self.save_chat_history()
            self.mark("memory_reset_done")
            self.queue_tts("Okay. Memory wiped.")
            self.set_state(BotStates.IDLE, "Memory Wiped")
            return

        model_to_use = VISION_MODEL if img_path else TEXT_MODEL
        self.set_state(BotStates.THINKING, "Thinking...", cam_path=img_path)
        
        messages = []
        if img_path:
            messages = [{"role": "user", "content": text, "images": [img_path]}]
        else:
            user_msg = {"role": "user", "content": text}
            messages = self.permanent_memory + self.session_memory + [user_msg]
        
        self.thinking_sound_active.set()
        threading.Thread(target=self._run_thinking_sound_loop, args=(self.timing,), daemon=True).start()
        
        full_response_buffer = ""
        sentence_buffer = ""

        # -------------------------------------------------------------
        # FAST LOCAL ACTION ROUTER to bypass Ollama for simple commands
        # -------------------------------------------------------------
        if img_path is None:
            fast_action = detect_fast_action(text)
            if fast_action:
                # Handle the fast action
                self.mark("fast_action", extra=f"action={fast_action['action']}")
                self.thinking_sound_active.clear()
                tool_result = self.execute_action_and_get_result(fast_action)

                #Actions such as music already handle themselves
                if tool_result == "ACTION_COMPLETE_NO_TTS":
                    self.set_state(BotStates.IDLE, "Ready")
                    return

                if tool_result == "IMAGE_CAPTURE_TRIGGERED":
                    new_img_path = self.capture_image()
                    if new_img_path:
                        self.chat_and_respond(text, img_path=new_img_path)
                        return

                if tool_result:
                    self.set_state(BotStates.SPEAKING, "Speaking...")
                    self.append_to_text(f"BOT: {tool_result}")
                    self.queue_tts(tool_result)
                    self.wait_for_tts()
                    self.set_state(BotStates.IDLE, "Ready")
                    return

        try:
            self.mark("llm_start", extra=f"model={model_to_use} vision={bool(img_path)}")
            stream = ollama.chat(model=model_to_use, messages=messages, stream=True, think=False, options=OLLAMA_OPTIONS)
            
            is_action_mode = False
            seen_thinking = False
            seen_content = False
            
            for chunk in stream:
                if self.interrupted.is_set(): break 
                message = chunk["message"]
                content = message["content"]
                if not seen_thinking and message.get("thinking"):
                    self.mark("llm_first_reasoning")
                    seen_thinking = True
                if content and not seen_content:
                    self.mark("llm_first_content")
                    seen_content = True
                full_response_buffer += content
                
                if '{"' in content or "action:" in content.lower():
                    is_action_mode = True
                    self.thinking_sound_active.clear()
                    continue 

                if is_action_mode: continue

                self.thinking_sound_active.clear()
                if self.current_state != BotStates.SPEAKING:
                    self.set_state(BotStates.SPEAKING, "Speaking...", cam_path=img_path)
                    self.append_to_text("BOT: ", newline=False)

                self._stream_to_text(content)
                
                sentence_buffer += content
                if any(punct in content for punct in ".!?\n"):
                    clean_sentence = sentence_buffer.strip()
                    if clean_sentence and re.search(r'[a-zA-Z0-9]', clean_sentence):
                        self.queue_tts(clean_sentence)
                    sentence_buffer = ""

            self.mark("llm_done", extra=f"interrupted={self.interrupted.is_set()} tool={is_action_mode}")

            if is_action_mode:
                action_data = self.extract_json_from_text(full_response_buffer)
                if action_data:
                    tool_result = self.execute_action_and_get_result(action_data)

                    if tool_result and tool_result.startswith("CHAT_FALLBACK::"):
                        chat_text = tool_result.split("::", 1)[1]
                        self.thinking_sound_active.clear()
                        self.set_state(BotStates.SPEAKING, "Speaking...", cam_path=img_path)
                        self.append_to_text("BOT: ", newline=False)
                        self.append_to_text(chat_text, newline=True)
                        self.queue_tts(chat_text)
                        self.session_memory.append({"role": "assistant", "content": chat_text})
                        self.wait_for_tts()
                        self.set_state(BotStates.IDLE, "Ready")
                        return

                    if tool_result == "IMAGE_CAPTURE_TRIGGERED":
                        new_img_path = self.capture_image()
                        if new_img_path:
                            self.chat_and_respond(text, img_path=new_img_path)
                            return 

                    elif tool_result == "ACTION_COMPLETE_NO_TTS":
                        self.thinking_sound_active.clear()

                        self.set_state(BotStates.IDLE, "Ready")
                        return
                    
                    elif tool_result == "INVALID_ACTION":
                        fallback_text = "I am not sure how to do that."
                        self.thinking_sound_active.clear()
                        self.set_state(BotStates.SPEAKING, "Speaking...", cam_path=img_path)
                        self.append_to_text("BOT: ", newline=False)
                        self.append_to_text(fallback_text, newline=True)
                        self.queue_tts(fallback_text)

                    elif tool_result == "SEARCH_EMPTY":
                        fallback_text = "I searched, but I couldn't find any news about that."
                        self.thinking_sound_active.clear()
                        self.set_state(BotStates.SPEAKING, "Speaking...", cam_path=img_path)
                        self.append_to_text("BOT: ", newline=False)
                        self.append_to_text(fallback_text, newline=True)
                        self.queue_tts(fallback_text)

                    elif tool_result == "SEARCH_ERROR":
                        fallback_text = "I cannot reach the internet right now."
                        self.thinking_sound_active.clear()
                        self.set_state(BotStates.SPEAKING, "Speaking...", cam_path=img_path)
                        self.append_to_text("BOT: ", newline=False)
                        self.append_to_text(fallback_text, newline=True)
                        self.queue_tts(fallback_text)

                    elif tool_result:
                        summary_prompt = [
                            {"role": "system", "content": "Summarize this result in one short sentence."},
                            {"role": "user", "content": f"RESULT: {tool_result}\nUser Question: {text}"}
                        ]
                        
                        self.set_state(BotStates.THINKING, "Reading...")
                        self.thinking_sound_active.set()
                        
                        self.mark("llm_summary_start", extra=f"model={model_to_use}")
                        final_resp = ollama.chat(model=model_to_use, messages=summary_prompt, stream=False, think=False, options=OLLAMA_OPTIONS)
                        final_text = final_resp['message']['content']
                        self.mark("llm_summary_done")
                        
                        self.thinking_sound_active.clear()
                        self.set_state(BotStates.SPEAKING, "Speaking...", cam_path=img_path)
                        
                        self.append_to_text("BOT: ", newline=False)
                        self.append_to_text(final_text, newline=True)
                        self.queue_tts(final_text)
                        self.session_memory.append({"role": "assistant", "content": final_text})
            else:
                self.append_to_text("")
                self.session_memory.append({"role": "assistant", "content": full_response_buffer}) 
            
            self.wait_for_tts()
            self.set_state(BotStates.IDLE, "Ready")
                
        except Exception as e:
            self.mark("chat_failed", extra=f"error={str(e)!r}")
            self.set_state(BotStates.ERROR, "Brain Freeze!")

    def wait_for_tts(self):
        while not self.interrupted.is_set():
            with self.tts_queue_lock:
                if not self.tts_queue and not self.tts_active.is_set():
                    return
            time.sleep(0.1)

    def _tts_worker(self):
        while True:
            with self.tts_queue_lock:
                item = self.tts_queue.pop(0) if self.tts_queue else None
                if item is not None:
                    self.tts_active.set()
            if item is None:
                time.sleep(0.05)
                continue

            text, timing = item
            timing.mark("tts_start")
            try:
                self.speak(text, timing)
            finally:
                timing.mark("tts_done")
                self.tts_active.clear()

    def speak(self, text, timing):
        clean = re.sub(r"[^\w\s,.!?:-]", "", text)
        if not clean.strip():
            timing.mark("tts_skipped", extra="reason=empty")
            return
        
        LOG.info("[PIPER SPEAKING] %r", clean)
        voice_model = CURRENT_CONFIG.get("voice_model", "piper/en_GB-semaine-medium.onnx")
        
        try:
            self.current_audio_process = subprocess.Popen(
                ["./piper/piper", "--model", voice_model, "--output-raw"], 
                stdin=subprocess.PIPE, 
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL
            )
            
            self.current_audio_process.stdin.write(clean.encode() + b'\n')
            self.current_audio_process.stdin.close() 

            try:
                device_info = sd.query_devices(kind='output')
                native_rate = int(device_info['default_samplerate'])
            except:
                native_rate = 48000 

            PIPER_RATE = 22050
            use_native_rate = False
            
            try:
                sd.check_output_settings(device=None, samplerate=PIPER_RATE)
            except:
                use_native_rate = True

            sent_audio = False
            with sd.RawOutputStream(samplerate=native_rate if use_native_rate else PIPER_RATE,
                                    channels=1, dtype='int16', 
                                    device=None, latency='low', blocksize=2048) as stream:
                while True:
                    if self.interrupted.is_set(): break
                    data = self.current_audio_process.stdout.read(4096)
                    if not data: break 
                    
                    audio_chunk = np.frombuffer(data, dtype=np.int16)
                    if len(audio_chunk) > 0:
                        if not sent_audio:
                            timing.mark("tts_first_pcm")
                        self.current_volume = np.max(np.abs(audio_chunk))
                        if use_native_rate:
                            num_samples = int(len(audio_chunk) * (native_rate / PIPER_RATE))
                            audio_chunk = scipy.signal.resample(audio_chunk, num_samples).astype(np.int16)
                        if not sent_audio:
                            timing.mark("tts_audio_submit")
                            sent_audio = True
                        stream.write(audio_chunk.tobytes())
                    else:
                        self.current_volume = 0
                time.sleep(0.5) 
            if not sent_audio and not self.interrupted.is_set():
                timing.mark("tts_no_audio")
                    
        except Exception as e:
            timing.mark("tts_failed", extra=f"error={str(e)!r}")
        finally:
            self.current_volume = 0 
            if self.current_audio_process:
                if self.current_audio_process.stdout: self.current_audio_process.stdout.close()
                if self.current_audio_process.poll() is None: self.current_audio_process.terminate()
                self.current_audio_process = None

    def _run_thinking_sound_loop(self, timing):
        time.sleep(0.5)
        while self.timing is timing and self.thinking_sound_active.is_set():
            sound = self.get_random_sound(thinking_sounds_dir)
            if sound:
                timing.mark("thinking_sound_start")
                self.play_sound(sound, thinking_timing=timing)
                timing.mark("thinking_sound_done")
            for _ in range(50):
                if not self.thinking_sound_active.is_set(): return
                time.sleep(0.1)

    def get_random_sound(self, directory):
        if os.path.exists(directory):
            files = [f for f in os.listdir(directory) if f.endswith(".wav")]
            return os.path.join(directory, random.choice(files)) if files else None
        return None

    def play_music(self, file_path):
        with self.music_lock:
            if self.exiting or self.interrupted.is_set():
                return
            music = MusicPlayback(self.timing)
            self.music_playback = music
            music.timing.mark("music_start")

        failed = False
        try:
            self.thinking_sound_active.clear()
            with self.thinking_audio_lock:
                sd.stop()
            if not music.cancelled.is_set():
                self.set_state(BotStates.SINGING, "Playing music...", music=music)
                self._play_music_stream(file_path, music.cancelled)
        except Exception as e:
            failed = True
            LOG.error("[MUSIC] Failed to play %s: %s", file_path, e)
        finally:
            with self.music_lock:
                reason = "error" if failed else "stopped" if music.cancelled.is_set() else "finished"
                music.timing.mark("music_done", extra=f"reason={reason}")
                self.music_playback = None
                music.finished.set()
            if not self.exiting:
                self.set_state(BotStates.IDLE, "Ready")

    def _play_music_stream(self, file_path, cancelled):
        if cancelled.is_set():
            return
        with wave.open(file_path, "rb") as wav:
            rate, channels = wav.getframerate(), wav.getnchannels()
            if wav.getsampwidth() != 2:
                raise ValueError("Music WAV must use 16-bit PCM")
            audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").reshape(-1, channels)
        if cancelled.is_set() or not len(audio):
            return

        settings = {"channels": channels, "dtype": "int16"}
        try:
            sd.check_output_settings(samplerate=rate, **settings)
        except sd.PortAudioError:
            try:
                native_rate = int(sd.query_devices(kind="output")["default_samplerate"])
            except sd.PortAudioError:
                native_rate = 48000
            frames = max(1, round(len(audio) * native_rate / rate))
            audio = scipy.signal.resample(audio, frames, axis=0).clip(-32768, 32767).astype(np.int16)
            rate = native_rate
        if cancelled.is_set():
            return

        offset = 0

        def fill(outdata, frames, _time, _status):
            nonlocal offset
            count = min(frames, len(audio) - offset)
            outdata[:count] = audio[offset:offset + count]
            offset += count
            if count < frames:
                outdata[count:].fill(0)
            if offset == len(audio):
                raise sd.CallbackStop  # Play the final buffer before going inactive.

        stream = sd.OutputStream(samplerate=rate, latency="low", callback=fill, **settings)
        try:
            if not cancelled.is_set():
                stream.start()
                while stream.active:
                    if cancelled.wait(0.02):
                        stream.abort(ignore_errors=False)
                        return
                if offset < len(audio):
                    raise RuntimeError("Music output stopped before the end of the WAV")
        finally:
            stream.close(ignore_errors=False)

    def play_sound(self, file_path, *, thinking_timing=None):
        if not file_path or not os.path.exists(file_path): return
        try:
            with wave.open(file_path, 'rb') as wf:
                file_sr = wf.getframerate()
                data = wf.readframes(wf.getnframes())
                audio = np.frombuffer(data, dtype=np.int16)

            try:
                device_info = sd.query_devices(kind='output')
                native_rate = int(device_info['default_samplerate'])
            except:
                native_rate = 48000 

            playback_rate = file_sr
            try:
                sd.check_output_settings(device=None, samplerate=file_sr)
            except:
                playback_rate = native_rate
                num_samples = int(len(audio) * (native_rate / file_sr))
                audio = scipy.signal.resample(audio, num_samples).astype(np.int16)

            if thinking_timing is None:
                sd.play(audio, playback_rate)
            else:
                # Do not let a thinking clip still being prepared start on top of a song.
                with self.thinking_audio_lock:
                    if self.timing is not thinking_timing or not self.thinking_sound_active.is_set():
                        return
                    sd.play(audio, playback_rate)
            sd.wait()
        except Exception as e:
            LOG.error("[AUDIO] Failed to play %s: %s", file_path, e)

    def load_chat_history(self):
        if os.path.exists(MEMORY_FILE):
            try:
                with open(MEMORY_FILE, "r") as f: return json.load(f)
            except: pass
        return [{"role": "system", "content": SYSTEM_PROMPT}]

    def save_chat_history(self):
        full = self.permanent_memory + self.session_memory
        conv = full[1:]
        if len(conv) > 10: conv = conv[-10:]
        with open(MEMORY_FILE, "w") as f: 
            json.dump([full[0]] + conv, f, indent=4)

if __name__ == "__main__":
    LOG.info("--- SYSTEM STARTING ---")
    root = tk.Tk()
    app = BotGUI(root)
    root.mainloop()
