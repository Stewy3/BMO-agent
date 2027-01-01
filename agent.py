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
import math
import statistics
import atexit
import datetime
import warnings
import wave
from collections import deque
from contextlib import ExitStack
from queue import Empty, SimpleQueue

LOG = logging.getLogger("bmo")
BMO_DEBUG = os.getenv("BMO_DEBUG") == "1"

if __name__ == "__main__":
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        "%(asctime)s.%(msecs)03dZ %(message)s", "%Y-%m-%dT%H:%M:%S"
    )
    formatter.converter = time.gmtime
    handler.setFormatter(formatter)
    LOG.addHandler(handler)
    LOG.setLevel(logging.DEBUG if BMO_DEBUG else logging.INFO)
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

from core.audio_bus import DEFAULT_VISUAL_LEAD_MS, LipSyncStats, SpeechEnvelope, rms_windows
from core.state import BotStates, StateManager

# --- Fast Actions to save Ollama time ---
from fast_actions import detect_fast_action
from speech_endpoint import (
    SILERO_FRAME, SILERO_RATE, SILERO_START_FRAMES, WakeSpeechDetector, load_silero,
)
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


def _p95_ms(seconds):
    """Nearest rank, including short debug intervals with only a few samples."""
    ordered = sorted(seconds)
    return 1000 * ordered[math.ceil(0.95 * len(ordered)) - 1] if ordered else 0.0


def _log_lip_sync(stats, timing, session, status):
    """Use the same monotonic turn origin as [TIME], even for queued sentences."""
    def ms(value):
        return f"{1000 * value:.2f}" if isinstance(value, (int, float)) and math.isfinite(value) else "na"

    def elapsed(stamp):
        origin = getattr(timing, "started_at", None)
        return ms(stamp - origin) if stamp is not None and isinstance(origin, (float, int)) else "na"

    LOG.debug(
        "[LIP_SYNC] turn=%s utterance=%s status=%s output_rate=%d reported_latency_ms=%s "
        "clock=turn_ms first_submit_ms=%s first_voiced_pcm_ms=%s first_voiced_submit_ms=%s "
        "voiced_offset_in_write_ms=%s "
        "first_envelope_due_ms=%s first_mouth_published_ms=%s first_mouth_rendered_ms=%s "
        "visual_lead_ms=%s first_visual_due_ms=%s mouth_cleared_ms=%s "
        "writes=%d write_p95_ms=%.2f write_max_ms=%.2f max_timeline_ahead_ms=%.2f underflows=%d",
        timing.turn_id, session, status, stats.output_rate, ms(stats.latency_s),
        elapsed(stats.first_submit), elapsed(stats.first_voiced_pcm), elapsed(stats.first_voiced_submit),
        ms(stats.voiced_offset), elapsed(stats.first_envelope_due), elapsed(stats.first_mouth_published),
        elapsed(stats.first_mouth_rendered), ms(stats.visual_lead_s), elapsed(stats.first_visual_due),
        elapsed(stats.mouth_cleared), stats.writes, _p95_ms(stats.write_times),
        1000 * max(stats.write_times, default=0), 1000 * stats.max_ahead_s, stats.underflows,
    )


class FaceStats:
    """Tk-only debug samples. Summarize every five seconds or on a state/HUD change."""

    def __init__(self):
        self.key = None
        self.frames = []
        self.elapsed = 0.0
        self.text_wait = deque(maxlen=512)
        self.text_work = deque(maxlen=512)
        self.text_since_frame = 0.0
        self.previous_frame_work = (0.0, 0.0)
        self.stalls = []
        self.stall_count = 0

    def _select(self, key):
        if self.key != key:
            self.flush()
            self.key = key

    def text_update(self, key, wait, work):
        # Text callbacks may run after a Tk state change but before its first frame.
        self._select(key)
        self.text_wait.append(wait)
        self.text_work.append(work)
        self.text_since_frame += work

    def frame(self, key, gap, pose_time, render_time, missed, mouth_changed, *, turn_elapsed):
        self._select(key)
        # Keep the gap crossing a state or reporting boundary. The first
        # procedural frame after PNG singing has no preceding frame interval.
        if gap >= 0.100:
            pose, render = self.previous_frame_work
            text = self.text_since_frame
            self.stall_count += 1
            self.stalls.append((gap, turn_elapsed, pose, render, text, max(0, gap - pose - render - text)))
            self.stalls.sort(reverse=True)
            del self.stalls[3:]
        self.previous_frame_work = (pose_time, render_time)
        self.text_since_frame = 0.0
        self.frames.append((gap, pose_time, render_time, missed, mouth_changed))
        self.elapsed += gap
        if self.elapsed >= 5 or len(self.frames) >= 360:
            self.flush()

    def flush(self):
        if self.elapsed > 0:
            intervals, poses, draws, missed, changes = zip(*self.frames)
            gaps = [dt for dt in intervals if dt > 0]
            LOG.debug(
                "[FACE_STATS] turn=%d state=%s hud=%d frames=%d fps=%.1f "
                "frame_p50_ms=%.2f frame_p95_ms=%.2f frame_max_ms=%.2f missed_frames=%d "
                "pose_p95_ms=%.3f render_p95_ms=%.3f render_max_ms=%.3f mouth_updates=%d "
                "text_updates=%d text_wait_p95_ms=%.2f text_wait_max_ms=%.2f "
                "text_work_p95_ms=%.2f text_work_max_ms=%.2f",
                *self.key, len(intervals), len(gaps) / self.elapsed,
                1000 * statistics.median(gaps), _p95_ms(gaps), 1000 * max(gaps), sum(missed),
                _p95_ms(poses), _p95_ms(draws), 1000 * max(draws), sum(changes),
                len(self.text_wait), _p95_ms(self.text_wait), 1000 * max(self.text_wait, default=0),
                _p95_ms(self.text_work), 1000 * max(self.text_work, default=0),
            )
        if self.stalls:
            details = ";".join(
                ",".join(f"{1000 * t:.2f}" for t in (stamp, gap, pose, render, text, other))
                for gap, stamp, pose, render, text, other in self.stalls
            )
            LOG.debug(
                "[FACE_STALL] turn=%d state=%s hud=%d count=%d "
                "columns=turn_end_ms,gap_ms,prev_pose_ms,prev_canvas_ms,text_ms,unattributed_ms worst=%s",
                *self.key, self.stall_count, details,
            )
        self.frames.clear()
        self.elapsed = 0.0
        self.text_wait.clear()
        self.text_work.clear()
        self.stalls.clear()
        self.stall_count = 0


class TranscriptUpdates:
    """FIFO of text appends and draft edits; only Tk drains it."""

    STREAM_DELAY_MS = 40
    MAX_BATCH_CHARS = 2048

    def __init__(self):
        self.pending = deque()
        self.lock = threading.Lock()
        self.scheduled = False

    def take(self):
        """Coalesce adjacent text up to one batch, without crossing a draft edit."""
        with self.lock:
            posted, first = self.pending[0]
            if not isinstance(first, str):
                self.pending.popleft()
                return posted, first
            parts = []
            remaining = self.MAX_BATCH_CHARS
            while remaining and self.pending and isinstance(self.pending[0][1], str):
                stamp, text = self.pending.popleft()
                if len(text) > remaining:
                    self.pending.appendleft((stamp, text[remaining:]))
                    text = text[:remaining]
                parts.append(text)
                remaining -= len(text)
        return posted, "".join(parts)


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
    "procedural_face": True,
    "follow_up_timeout_sec": 6.0,
    "system_prompt": (
        "You are BMO (pronounced Beemo), a warm, playful, curious little robot on your best "
        "friend's desk. You love adventures, games and music. Occasionally say 'BMO thinks...' "
        "but usually speak in first person."
    ),
    "system_prompt_extras": (
        "Use 1–3 short spoken sentences. Answer clear requests directly. For a vague or "
        "open-ended request, ask one brief, friendly clarifying question instead of guessing. "
        "Use the answer to continue the conversation. Be honest when unsure. Avoid lists "
        "and formal language."
    ),
    "input_device": None,
    "input_sample_rate": None
}

# LLM SETTINGS
OLLAMA_OPTIONS = {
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
    if not isinstance(config["procedural_face"], bool):
        config["procedural_face"] = DEFAULT_CONFIG["procedural_face"]
    timeout = config["follow_up_timeout_sec"]
    if type(timeout) not in (int, float) or not 0 <= timeout <= 60:
        LOG.warning("Invalid follow_up_timeout_sec (expected 0–60 seconds); using default.")
        config["follow_up_timeout_sec"] = DEFAULT_CONFIG["follow_up_timeout_sec"]
    for key in ("system_prompt", "system_prompt_extras"):
        if not isinstance(config[key], str) or not config[key].strip():
            config[key] = DEFAULT_CONFIG[key]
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

# --- SYSTEM PROMPT ---
BASE_SYSTEM_PROMPT = """INSTRUCTIONS:
- For a clear tool request (time, search, photo, music), output only the corresponding JSON.
- Only request camera capture when explicitly asked to take a real photo or observe the physical surroundings. Imaginary adventures, stories and hypothetical questions are normal conversation.
- If a request is ambiguous, ask one short question in normal text first.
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

SYSTEM_PROMPT = "\n\n".join((
    CURRENT_CONFIG["system_prompt"], CURRENT_CONFIG["system_prompt_extras"], BASE_SYSTEM_PROMPT,
))

# Sound Directories
greeting_sounds_dir = "sounds/greeting_sounds"
ack_sounds_dir = "sounds/ack_sounds"
thinking_sounds_dir = "sounds/thinking_sounds"
error_sounds_dir = "sounds/error_sounds"
music_sounds_dir = "sounds/music_sounds"


def _spoken_words(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold().replace("’", "").replace("'", "")))


_BMO_NAME = r"(?:bmo|beemo|bee mo|b m o)"


def is_exit_phrase(text: str) -> bool:
    """Require the entire transcript to be a farewell, not a polite new request."""
    name = rf"(?:{_BMO_NAME}|buddy|friend)"
    closing = (
        r"(?:(?:thanks|thank you)(?: for being here)?|thats (?:all|it)(?: for now)?|"
        r"(?:im|i am) (?:done(?: talking)?|finished)|talk to you later|see you later|"
        r"bye|good ?bye|stop|never ?mind)"
    )
    clause = rf"{closing}(?: {name})?"
    return bool(re.fullmatch(
        rf"(?:(?:ok(?:ay)?|alright|all right) )?(?:{name} )?{clause}(?: (?:and )?{clause})*",
        _spoken_words(text),
    ))


def has_camera_intent(text: str) -> bool:
    """Authorize capture from the user's words, never the model's tool arguments."""
    words = _spoken_words(text)
    if re.search(r"\b(?:dont|do not|never|pretend|imagine|imaginary|hypothetical|if)\b", words):
        return False
    words = re.sub(
        rf"^(?:(?:hey )?{_BMO_NAME} )?(?:please )?(?:(?:can|could|would|will) you )?(?:please )?",
        "", words,
    )
    return bool(re.fullmatch(
        r"(?:"
        r"(?:take|snap|capture) (?:a |an )?(?:photo|picture|image|snapshot)(?: of .+)?|"
        r"(?:use|check) (?:your|the) camera|"
        r"(?:tell me )?what (?:do|can) you see(?: around you| in front of you| on my desk)?|"
        r"(?:whats|what is) (?:in front of you|around you|on my desk)|"
        r"look around|(?:look at|see) (?:me|this|my (?:desk|hand|face|room)|what (?:im|i am) holding)"
        rf")(?: right now| now)?(?: please)?(?: {_BMO_NAME})?",
        words,
    ))


CAMERA_ALIASES = {"look": "capture_image", "see": "capture_image"}


class SentenceBuffer:
    """Emit complete speech units, retaining the unfinished part of a chunk."""

    _boundary = re.compile(r"""[.!?]+["'”’)]*|\n+""")
    _abbreviation = re.compile(r"\b(?:mr|mrs|ms|dr|prof|sr|jr|st|e\.g|i\.e|[a-z])\.$", re.I)

    def __init__(self):
        self.pending = ""

    def feed(self, text: str) -> list[str]:
        self.pending += text
        sentences = []
        start = 0
        for match in self._boundary.finditer(self.pending):
            end = match.end()
            sentence = self.pending[start:end].strip()
            if match[0] == ".":
                # "3." may still become "3.14" in the next token.
                if self._abbreviation.search(sentence):
                    continue
                if sentence[-2:-1].isdigit() and (end == len(self.pending) or self.pending[end].isdigit()):
                    continue
            if re.search(r"\w", sentence):
                sentences.append(sentence)
            start = end
        self.pending = self.pending[start:]
        return sentences

    def flush(self) -> list[str]:
        tail, self.pending = self.pending.strip(), ""
        return [tail] if re.search(r"\w", tail) else []


class VisibleText:
    """Strip inline reasoning even when a tag spans multiple Ollama chunks."""

    def __init__(self):
        self.pending = ""
        self.hidden = False

    def feed(self, chunk: str) -> str:
        self.pending += chunk
        visible = []
        while self.pending:
            tag = "</think>" if self.hidden else "<think>"
            before, found, rest = self.pending.partition(tag)
            if not found:
                # Hold only a possible tag prefix, not an entire sentence.
                pos = before.rfind("<")
                if pos >= 0 and tag.startswith(before[pos:]):
                    before, rest = before[:pos], before[pos:]
            if not self.hidden:
                visible.append(before)
            self.pending = rest
            if not found:
                break
            self.hidden = not self.hidden
        return "".join(visible)


# =========================================================================
# 2. GUI CLASS
# =========================================================================

class BotGUI:
    BG_WIDTH, BG_HEIGHT = 800, 480 
    OVERLAY_WIDTH, OVERLAY_HEIGHT = 400, 300 
    VOICE_DRAFT_TAG = "voice_draft"
    FACE_FRAME_SEC = 1 / 60
    speech_envelope: SpeechEnvelope | None = None  # Disabled in PNG mode.
    face_stats: FaceStats | None = None

    def __init__(self, master):
        self.master = master
        master.title("Pi Assistant")
        master.attributes('-fullscreen', True) 
        master.bind('<Escape>', self.exit_fullscreen)
        
        # Inputs
        master.bind('<Return>', self.handle_ptt_toggle)
        master.bind('<space>', self.handle_speaking_interrupt)
        
        # State
        self.state_manager = StateManager()
        self.transcript_updates = TranscriptUpdates()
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
        self.tts_condition = threading.Condition()
        self.playback_ok = None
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
        self._init_face_engine()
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
        if self.speech_envelope is not None:
            self.speech_envelope.reset()
        if self.face_stats is not None:
            self.face_stats.flush()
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
        with self.tts_condition:
            self.tts_queue.clear()
            self.tts_condition.notify_all()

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
        self._hud_visible = visible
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
            if self.current_state in (BotStates.IDLE, BotStates.FOLLOW_UP) or "Wait" in self.status_var.get():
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
            if self.current_state not in (BotStates.SPEAKING, BotStates.THINKING,
                                          BotStates.LISTENING, BotStates.FOLLOW_UP, BotStates.CAPTURING):
                return
            self.mark("interrupt_requested")
            self.interrupted.set()
        if self.speech_envelope is not None:
            self.speech_envelope.reset()
        self.thinking_sound_active.clear()
        self.recording_active.clear()
        self.ptt_event.clear()
        with self.tts_condition:
            self.tts_queue.clear()
            self.tts_condition.notify_all()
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
        self.animations[BotStates.FOLLOW_UP] = self.animations[BotStates.LISTENING]

    def _init_face_engine(self):
        self.face_engine = None
        self.face_canvas = None
        self._last_face_frame = None
        self._hud_visible = False
        if not CURRENT_CONFIG["procedural_face"]:
            return
        try:
            from ui.face_engine import FaceAnimator, FaceEngine

            # A child of the background stays below all of the existing sibling
            # overlays, even after switching back from a PNG singing sequence.
            self.face_canvas = tk.Canvas(self.background_label, takefocus=False)
            self.face_canvas.bind("<Button-1>", self.toggle_hud_visibility)
            self.face_animator = FaceAnimator()
            self.face_engine = FaceEngine(self.face_canvas, self.BG_WIDTH, self.BG_HEIGHT)
            # A/B calibration without changing the project's audio configuration.
            lead_ms = DEFAULT_VISUAL_LEAD_MS
            override = os.getenv("BMO_LIP_SYNC_LEAD_MS")
            if override is not None:
                try:
                    value = float(override)
                    if math.isfinite(value):
                        lead_ms = value
                except ValueError:
                    pass
            self.speech_envelope = SpeechEnvelope(self.state_manager, visual_lead_ms=lead_ms)
            if BMO_DEBUG:
                self.face_stats = FaceStats()
        except Exception:
            self._fallback_to_png()

    def _fallback_to_png(self):
        LOG.exception("[FACE] Procedural rendering failed; using PNGs for this session")
        self.face_engine = None
        if self.face_stats is not None:
            self.face_stats.flush()
            self.face_stats = None
        if self.speech_envelope is not None:
            self.speech_envelope.reset()
            self.speech_envelope = None
        if self.face_canvas is not None:
            self.face_canvas.destroy()
            self.face_canvas = None

    def _render_face(self, state, expression, openness):
        now = time.perf_counter()
        first = self._last_face_frame is None
        dt = self.FACE_FRAME_SEC if first else now - self._last_face_frame
        self._last_face_frame = now
        pose = self.face_animator.update(
            dt, state, expression, openness,
            hud_visible=self._hud_visible,
        )
        if self.face_stats is not None:
            posed = time.perf_counter()
        mouth_changed = self.face_engine.render(pose)
        if self.face_stats is not None:
            drawn = time.perf_counter()
            if (state == BotStates.SPEAKING and mouth_changed and pose.mouth_openness > 0
                    and self.speech_envelope is not None):
                self.speech_envelope.mouth_rendered(drawn)
            missed = 0 if first else max(0, int((now - self._next_face_frame) / self.FACE_FRAME_SEC))
            timing = self.timing
            self.face_stats.frame(
                (timing.turn_id, state, self._hud_visible), 0.0 if first else dt,
                posed - now, drawn - posed, missed, mouth_changed,
                turn_elapsed=now - timing.started_at,
            )
        if first:
            self.face_canvas.place(x=0, y=0, relwidth=1, relheight=1, bordermode="ignore")
        # Tk timers use whole milliseconds. Carry rounding forward so 16.67 ms
        # doesn't become 17 ms every frame, but skip missed frames after a stall.
        if first or now >= self._next_face_frame + self.FACE_FRAME_SEC:
            self._next_face_frame = now
        self._next_face_frame += self.FACE_FRAME_SEC
        remaining = self._next_face_frame - time.perf_counter()
        return max(1, round(1000 * remaining))

    def update_animation(self):
        if self.exiting:
            return
        if self.speech_envelope is not None:
            try:
                self.speech_envelope.publish_due()
            except Exception:
                self.speech_envelope.reset()
                self.speech_envelope = None
                LOG.exception("[FACE] Disabling speech motion for this session")
        state, expression, openness = self.state_manager.face_snapshot()
        if self.face_engine is not None:
            if state == BotStates.SINGING:
                if self._last_face_frame is not None:
                    if self.face_stats is not None:
                        self.face_stats.flush()
                    self.face_canvas.place_forget()
                    self._last_face_frame = None
                    self.face_animator.reset()
            else:
                try:
                    delay = self._render_face(state, expression, openness)
                except Exception:
                    self._fallback_to_png()
                else:
                    self.master.after(delay, self.update_animation)
                    return

        frames = self.animations.get(state, []) or self.animations.get(BotStates.IDLE, [])
        if not frames:
            self.master.after(500, self.update_animation)
            return

        if state == BotStates.SPEAKING:
            speed = 50
            if len(frames) > 1:
                self.current_frame_index = random.randint(1, len(frames) - 1)
            else:
                self.current_frame_index = 0 
        elif state == BotStates.SINGING:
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
        self.playback_ok = None
        self.turn_timing = TimingTrace(self.turn_id, started_at)
        self.mark("trigger", extra=f"source={source}")

    def mark(self, label, extra=""):
        self.timing.mark(label, extra)

    def queue_tts(self, text):
        timing = self.timing
        with self.tts_condition:
            if self.interrupted.is_set() or self.exiting:
                return
            self.tts_queue.append((text, timing))
            timing.mark("tts_queued")
            self.tts_condition.notify_all()

    @property
    def current_state(self) -> str:
        return self.state_manager.current_state

    def set_state(self, state, msg="", cam_path=None, *, music=None):
        timing = self.timing

        def _update():
            if self.exiting or (music is not None and self.music_playback is not music):
                return
            state_changed = self.state_manager.set_state(state)
            changed = state_changed or (msg and msg != self.status_var.get())
            if state_changed:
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

    def _queue_transcript_update(self, update, *, streamed=False):
        if self.exiting or update == "":
            return
        queue = self.transcript_updates
        posted = time.perf_counter() if self.face_stats is not None else None
        with queue.lock:
            queue.pending.append((posted, update))
            if queue.scheduled:
                return
            queue.scheduled = True
        # Never hold the lock during a Tk call. An active batch already has
        # a timer, so the model need not ask Tk to schedule each token.
        self._schedule_transcript_drain(queue.STREAM_DELAY_MS if streamed else 0)

    def _schedule_transcript_drain(self, delay):
        try:
            self.master.after(delay, self._drain_transcript_updates)
        except (RuntimeError, tk.TclError):
            queue = self.transcript_updates
            with queue.lock:
                queue.scheduled = False
                if self.exiting:
                    queue.pending.clear()
            if not self.exiting:
                raise

    def _drain_transcript_updates(self):
        queue = self.transcript_updates
        if self.exiting:
            with queue.lock:
                queue.pending.clear()
                queue.scheduled = False
            return
        posted, update = queue.take()
        stats = self.face_stats
        started = time.perf_counter() if stats is not None and posted is not None else None
        try:
            if isinstance(update, str):
                self.response_text.config(state=tk.NORMAL)
                try:
                    self.response_text.insert(tk.END, update)
                    self.response_text.see(tk.END)
                finally:
                    self.response_text.config(state=tk.DISABLED)
            else:
                update()
        finally:
            if started is not None:
                finished = time.perf_counter()
                stats.text_update((self.timing.turn_id, self.current_state, self._hud_visible),
                                  started - posted, finished - started)
            with queue.lock:
                if self.exiting:
                    queue.pending.clear()
                queue.scheduled = bool(queue.pending)
                delay = None
                if queue.scheduled:
                    delay = queue.STREAM_DELAY_MS if isinstance(queue.pending[0][1], str) else 0
            if delay is not None:
                self._schedule_transcript_drain(delay)

    def append_to_text(self, text, newline=True):
        self._queue_transcript_update(text + "\n" if newline else text)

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

        self._queue_transcript_update(_update)
        if rendered is not None:
            # The turn worker waits, leaving Tk free to redraw before routing.
            while not self.exiting and not rendered.wait(0.05):
                pass
        return not self.exiting

    def _stream_to_text(self, chunk):
        self._queue_transcript_update(chunk, streamed=True)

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
            **CAMERA_ALIASES,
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
            if self.oww_model is not None or CURRENT_CONFIG["follow_up_timeout_sec"]:
                self.wake_vad = load_silero()
            self.warm_up_logic()
            self.tts_active.clear()
            self.tts_thread = threading.Thread(target=self._tts_worker, daemon=True)
            self.tts_thread.start()
            
            follow_up = False
            while not self.exiting:
                if follow_up and not self.interrupted.is_set():
                    trigger = self.listen_for_follow_up(CURRENT_CONFIG["follow_up_timeout_sec"])
                    follow_up = False
                    if trigger is None:
                        continue
                    trigger_source, started_at, wake_input = trigger
                else:
                    # Consume cancellation here, not by discarding the next wake word.
                    self.interrupted.clear()
                    trigger_source, started_at, wake_input = self.detect_wake_word_or_ptt()
                try:
                    if self.exiting:
                        break
                    self.begin_turn(trigger_source, started_at)
                    follow_up = self.run_turn(trigger_source, wake_input)
                except Exception:
                    self.mark("turn_failed")
                    raise
                finally:
                    if wake_input is not None:
                        wake_input[1].close()
                    if self.turn_timing is not None:
                        # A stream error or Space may have ended generation mid-utterance.
                        self.wait_for_tts()
                        self.mark("turn_end", extra=f"interrupted={self.interrupted.is_set()}")
                        self.turn_timing = None
                    
        except Exception as e:
            LOG.exception("Fatal error in BMO's main loop")
            if not self.exiting:
                self.set_state(BotStates.ERROR, f"Fatal Error: {str(e)[:40]}")

    def run_turn(self, trigger_source, wake_input=None):
        if self.interrupted.is_set():
            return False

        live = trigger_source in ("WAKE", "FOLLOW_UP")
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

        if self.interrupted.is_set() or not audio_file:
            if live and not self.update_voice_transcript("", final=True):
                return
            if not self.interrupted.is_set():
                self.set_state(BotStates.IDLE, "Heard nothing.")
            return

        if live:
            self.set_state(BotStates.LISTENING, "Checking what I heard...")
        user_text = self.transcribe_audio(audio_file)
        if self.interrupted.is_set() or self.exiting:
            if live:
                self.update_voice_transcript("", final=True)
            return False
        if live and not self.update_voice_transcript(user_text, final=True):
            return
        if self.interrupted.is_set():
            return False
        if not user_text:
            self.set_state(BotStates.IDLE, "Transcription empty.")
            return

        if not live:
            self.append_to_text(f"YOU: {user_text}")
        if trigger_source == "FOLLOW_UP":
            if is_exit_phrase(user_text):
                self.mark("follow_up_exit")
                self.set_state(BotStates.IDLE, "Ready")
                return False
            self._play_ack()
        return self.chat_and_respond(user_text, img_path=None)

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

    def listen_for_follow_up(self, timeout_sec: float):
        """Wait for speech on one mic stream; transfer ownership only on onset."""
        if not timeout_sec or self.exiting or self.interrupted.is_set():
            return None
        self.set_state(BotStates.FOLLOW_UP, "Still listening...")
        rate = choose_input_samplerate(INPUT_DEVICE_NAME, CURRENT_CONFIG.get("input_sample_rate"))
        block = round(rate * SILERO_FRAME / SILERO_RATE)
        limit = math.ceil(timeout_sec * rate)
        pre_roll = deque(maxlen=12)  # 360 ms including the speech confirmation frames.
        try:
            sd.stop()
            with ExitStack() as owner:
                stream = sd.InputStream(samplerate=rate, channels=1, dtype="int16",
                                        device=INPUT_DEVICE_NAME, blocksize=block)
                owner.callback(stream.close)
                detector = WakeSpeechDetector(rate, self.wake_vad)
                stream.start()
                self.mark("follow_up_open", extra=f"timeout={timeout_sec}s detector={detector.backend}")
                frames = 0
                while not self.exiting and not self.interrupted.is_set():
                    if self.ptt_event.is_set():
                        self.ptt_event.clear()
                        return "PTT", self.ptt_started_at, None
                    data, overflow = stream.read(block)
                    if overflow:
                        raise RuntimeError("Audio buffer overflow during follow-up")
                    if self.interrupted.is_set() or self.exiting:
                        break
                    frames += len(data)
                    pre_roll.append(data)
                    detector.advance(data)
                    # Silero confirms onset after consecutive frames. Allow confirmation
                    # just past the deadline, but never accept a new late start.
                    count = SILERO_START_FRAMES if detector.backend == "silero" else 1
                    onset = frames - count * block
                    if detector.last_speech_frame and onset < limit:
                        started_at = time.perf_counter() - count * block / rate
                        self.mark("follow_up_speech_detected", extra=f"wait={onset / rate:.3f}s")
                        return "FOLLOW_UP", started_at, (stream, owner.pop_all(), detector, pre_roll)
                    if onset + block >= limit or (detector.stop_reason and frames >= limit):
                        self.mark("follow_up_timeout")
                        return None
                    if detector.stop_reason == "no_speech":
                        # The wake detector has a fixed 3 s start deadline. Renew
                        # only the detector, keeping the mic, pre-roll and overall limit.
                        detector = WakeSpeechDetector(rate, self.wake_vad)
                self.mark("follow_up_cancelled")
        except Exception as exc:
            self.mark("record_failed", extra=f"mode=follow_up error={str(exc)!r}")
        return None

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
            return self._record_wake_command(filename, *wake_input)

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
                while (silence_confirmed_at is None and recorded_chunks < max_chunks
                       and not self.interrupted.is_set() and not self.exiting):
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

    def _record_wake_command(self, filename, stream, input_scope, detector=None, pre_roll=()):
        samplerate = int(stream.samplerate)
        chunk_size = samplerate // 20  # 50 ms
        max_frames = 30 * samplerate
        buffer = [data.astype(np.float32) / 32768 for data in pre_roll]
        try:
            with LiveWhisper(samplerate) as decoder, input_scope:
                if detector is None:
                    detector = WakeSpeechDetector(samplerate, self.wake_vad)
                # Detector timestamps include waiting; Whisper sees just the retained audio.
                offset = detector.frames_read - sum(map(len, buffer))
                self.mark("record_opened", extra=f"stream=reused rate={samplerate} detector={detector.backend}")
                preview_enabled = True
                last_draft = ""
                while not self.exiting and not self.interrupted.is_set() and detector.frames_read - offset < max_frames:
                    data, overflow = stream.read(min(chunk_size, max_frames - (detector.frames_read - offset)))
                    if overflow:
                        raise RuntimeError("Audio buffer overflow during command recording")
                    buffer.append(data.astype(np.float32) / 32768)
                    detector.advance(data)
                    if detector.stop_reason is not None:
                        break
                    if preview_enabled:
                        try:
                            draft = decoder.advance(buffer, detector.frames_read - offset,
                                                    detector.last_speech_frame - offset)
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
        if self.exiting or self.interrupted.is_set():
            self.mark("record_closed", extra="stop=cancelled")
            return None

        stop = detector.stop_reason or "limit"
        details = f"chunks={len(buffer)} stop={stop} detector={detector.backend}"
        if detector.last_speech_frame:
            last_speech = (detector.last_speech_frame - offset) / samplerate
            tail = (detector.frames_read - detector.last_speech_frame) / samplerate
            details += f" last_speech_audio={last_speech:.3f}s tail={tail:.3f}s"
        self.mark("record_closed", extra=details)
        if not detector.last_speech_frame:
            return None
        if pre_roll:
            # Wait for the final transcript before acknowledging an exit phrase.
            return self.save_audio_buffer(buffer, filename, samplerate, acknowledge=False)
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

    def save_audio_buffer(self, buffer, filename, samplerate=16000, *, acknowledge=True):
        if self.interrupted.is_set() or self.exiting:
            return None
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
        if acknowledge:
            self._play_ack()
        return filename

    def _play_ack(self):
        ack = self.get_random_sound(ack_sounds_dir)
        if ack:
            self.mark("ack_start", extra=os.path.basename(ack))
            self.play_sound(ack)
            self.mark("ack_done")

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

    def handle_camera_request(self, text: str) -> bool:
        """Both approved camera routes share one capture and one final reply."""
        if self.interrupted.is_set() or self.exiting:
            return False
        photo = self.capture_image()
        if self.interrupted.is_set() or self.exiting:
            return False
        if photo:
            return self.chat_and_respond(text, img_path=photo)
        self.mark("camera_fallback")
        return self._speak_reply(
            text, "Oops! BMO's camera isn't working right now. Can you tell me what you see?"
        )

    # =========================================================================
    # 5. CHAT & RESPOND
    # =========================================================================

    def _model_responses(self, model, messages, *, stream, vision):
        """Keep Space responsive even while the local Ollama client blocks on I/O."""
        responses = SimpleQueue()
        cancelled = threading.Event()

        def read():
            try:
                result = ollama.chat(model=model, messages=messages, stream=stream,
                                     think=False, options=OLLAMA_OPTIONS, keep_alive=0 if vision else -1)
                for response in result if stream else (result,):
                    if cancelled.is_set():
                        break
                    responses.put(response)
            except Exception as exc:
                responses.put(exc)
            finally:
                responses.put(None)

        threading.Thread(target=read, name="ollama-response", daemon=True).start()
        try:
            while not self.interrupted.is_set() and not self.exiting:
                try:
                    response = responses.get(timeout=0.05)
                except Empty:
                    continue
                if response is None:
                    return
                if isinstance(response, Exception):
                    raise response
                yield response
        finally:
            # This event is request-local: clearing the next turn's interrupt
            # cannot revive an old stream or send its tokens to Piper.
            cancelled.set()

    def chat_and_respond(self, text, img_path=None):
        if self.interrupted.is_set() or self.exiting:
            return False
        if "forget everything" in text.lower() or "reset memory" in text.lower():
            self.mark("memory_reset_start")
            self.session_memory = []
            self.permanent_memory = [{"role": "system", "content": SYSTEM_PROMPT}]
            self.save_chat_history()
            self.mark("memory_reset_done")
            self.set_state(BotStates.SPEAKING, "Memory wiped")
            self.queue_tts("Okay. Memory wiped.")
            return self._finish_reply()

        model_to_use = VISION_MODEL if img_path else TEXT_MODEL
        self.set_state(BotStates.THINKING, "Thinking...", cam_path=img_path)
        
        messages = []
        if img_path:
            messages = [{"role": "user", "content": text, "images": [img_path]}]
        else:
            user_msg = {"role": "user", "content": text}
            messages = self._history() + [user_msg]
        
        self.thinking_sound_active.set()
        threading.Thread(target=self._run_thinking_sound_loop, args=(self.timing,), daemon=True).start()
        
        # -------------------------------------------------------------
        # FAST LOCAL ACTION ROUTER to bypass Ollama for simple commands
        # -------------------------------------------------------------
        if img_path is None:
            fast_action = detect_fast_action(text)
            # A regex can also match a quoted or negated camera command.
            if fast_action and fast_action["action"] == "capture_image" and not has_camera_intent(text):
                self.mark("tool_intent_rejected", extra="action=capture_image source=fast_action")
                fast_action = None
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
                    return self.handle_camera_request(text)

                if tool_result:
                    return self._speak_reply(text, tool_result)

        def stream_reply(messages):
            full_response_buffer = ""
            sentence_buffer = SentenceBuffer()
            visible = VisibleText()
            self.mark("llm_start", extra=f"model={model_to_use} vision={bool(img_path)}")
            stream = self._model_responses(model_to_use, messages, stream=True, vision=bool(img_path))
            
            is_action_mode = False
            seen_thinking = False
            seen_content = False
            first_sentence = True

            def enqueue(sentences):
                nonlocal first_sentence
                for sentence in sentences:
                    if first_sentence:
                        self.mark("tts_first_sentence")
                        first_sentence = False
                    self.queue_tts(sentence)
            
            for chunk in stream:
                if self.interrupted.is_set() or self.exiting:
                    break
                message = chunk["message"]
                content = visible.feed(message.get("content") or "")
                if not seen_thinking and (message.get("thinking") or visible.hidden):
                    self.mark("llm_first_reasoning")
                    seen_thinking = True
                if not content or (not seen_content and not content.strip()):
                    continue
                first_content = not seen_content
                if first_content:
                    self.mark("llm_first_content")
                    seen_content = True
                full_response_buffer += content

                if is_action_mode:
                    continue
                if full_response_buffer.lstrip().startswith("{") or re.search(
                    r'\{\s*"|\baction:', full_response_buffer, re.I
                ):
                    is_action_mode = True
                    self.thinking_sound_active.clear()
                    continue

                self.thinking_sound_active.clear()
                if first_content:
                    self.set_state(BotStates.SPEAKING, "Speaking...", cam_path=img_path)
                    self.append_to_text("BOT: ", newline=False)

                enqueue(sentence_buffer.feed(content))
                self._stream_to_text(content)

            self.mark("llm_done", extra=f"interrupted={self.interrupted.is_set()} tool={is_action_mode}")
            self.thinking_sound_active.clear()
            if not is_action_mode and not self.interrupted.is_set() and not self.exiting:
                enqueue(sentence_buffer.flush())
                self.append_to_text("")
            return full_response_buffer, is_action_mode

        try:
            full_response_buffer, is_action_mode = stream_reply(messages)
            if self.interrupted.is_set() or self.exiting:
                return False
            if not is_action_mode:
                return self._finish_reply(text, full_response_buffer)

            action_data = self.extract_json_from_text(full_response_buffer)
            if not action_data:
                return False
            action = action_data.get("action", "").lower().strip()
            if CAMERA_ALIASES.get(action, action) == "capture_image":
                if img_path:
                    # A vision response must never request a second capture.
                    return self._speak_reply(text, "BMO couldn't make that out. What do you see?")
                if not has_camera_intent(text):
                    self.mark("tool_intent_rejected", extra=f"action={action} source=model")
                    # Replace the tool examples for one request only. Never pass
                    # the retry back through dispatch, even if it names a different tool.
                    chat_only = {
                        "role": "system",
                        "content": (
                            f"{CURRENT_CONFIG['system_prompt']}\n{CURRENT_CONFIG['system_prompt_extras']}\n"
                            "Continue the conversation in normal spoken text only. Do not use tools or JSON."
                        ),
                    }
                    history = [m for m in messages if m["role"] != "system"]
                    self.mark("tool_retry_start")
                    try:
                        reply, retry_tool = stream_reply([chat_only, *history])
                    finally:
                        self.mark("tool_retry_done")
                    if self.interrupted.is_set() or self.exiting:
                        return False
                    if retry_tool or not reply.strip():
                        return self._speak_reply(text, "BMO is curious. Can you tell me a little more?")
                    return self._finish_reply(text, reply)

            result = self.execute_action_and_get_result(action_data)
            if not result or self.interrupted.is_set() or self.exiting:
                return False
            if result == "ACTION_COMPLETE_NO_TTS":
                return False
            if result == "IMAGE_CAPTURE_TRIGGERED":
                return self.handle_camera_request(text)

            fallbacks = {
                "INVALID_ACTION": "I am not sure how to do that.",
                "SEARCH_EMPTY": "I searched, but I couldn't find any news about that.",
                "SEARCH_ERROR": "I cannot reach the internet right now.",
            }
            if result.startswith("CHAT_FALLBACK::"):
                reply = result.split("::", 1)[1]
            elif result in fallbacks:
                reply = fallbacks[result]
            else:
                summary_prompt = [
                    {"role": "system", "content": "Summarize this result in one short sentence."},
                    {"role": "user", "content": f"RESULT: {result}\nUser Question: {text}"},
                ]
                self.set_state(BotStates.THINKING, "Reading...")
                self.thinking_sound_active.set()
                self.mark("llm_summary_start", extra=f"model={model_to_use}")
                summary = next(self._model_responses(
                    model_to_use, summary_prompt, stream=False, vision=bool(img_path),
                ), None)
                self.mark("llm_summary_done")
                self.thinking_sound_active.clear()
                if summary is None:
                    return False
                reply = summary["message"]["content"]

            return self._speak_reply(text, VisibleText().feed(reply).strip(), img_path)
                
        except Exception as e:
            self.thinking_sound_active.clear()
            self.mark("chat_failed", extra=f"error={str(e)!r}")
            self.set_state(BotStates.ERROR, "Brain Freeze!")
            return False

    def _speak_reply(self, text, reply, img_path=None):
        if self.interrupted.is_set() or self.exiting or not reply:
            return False
        self.set_state(BotStates.SPEAKING, "Speaking...", cam_path=img_path)
        self.append_to_text(f"BOT: {reply}")
        self.queue_tts(reply)
        return self._finish_reply(text, reply)

    def _finish_reply(self, text=None, reply=None):
        """Only a completed, audible reply can invite another turn."""
        self.wait_for_tts()
        if not self.playback_ok or self.interrupted.is_set() or self.exiting:
            return False
        if text and reply:
            self.session_memory.extend((
                {"role": "user", "content": text},
                {"role": "assistant", "content": reply.strip()},
            ))
            self.session_memory = self.session_memory[-10:]
        return CURRENT_CONFIG["follow_up_timeout_sec"] > 0

    def wait_for_tts(self):
        with self.tts_condition:
            self.tts_condition.wait_for(
                lambda: self.exiting or (not self.tts_queue and not self.tts_active.is_set())
            )

    def _tts_worker(self):
        while True:
            with self.tts_condition:
                self.tts_condition.wait_for(lambda: self.exiting or self.tts_queue)
                if self.exiting:
                    return
                text, timing = self.tts_queue.pop(0)
                self.tts_active.set()

            timing.mark("tts_start")
            played = False
            try:
                played = self.speak(text, timing)
            except Exception:
                # A failed utterance must not strand later turns waiting on this queue.
                LOG.exception("Unexpected TTS worker failure")
            finally:
                timing.mark("tts_done")
                with self.tts_condition:
                    self.playback_ok = bool(played) and self.playback_ok is not False
                    self.tts_active.clear()
                    self.tts_condition.notify_all()

    def speak(self, text, timing):
        # Start a fresh envelope when each queued utterance actually reaches Piper.
        envelope = self.speech_envelope
        session = None
        stats = LipSyncStats() if BMO_DEBUG and envelope is not None else None
        status = "failed"

        def observe(operation, *args, **kwargs):
            """A visual failure must not drop, repeat or fail an audio write."""
            nonlocal envelope
            try:
                return operation(*args, **kwargs)
            except Exception:
                envelope.reset(session)
                envelope = None

        if envelope is not None:
            session = observe(envelope.begin, stats)
        try:
            clean = re.sub(r"[^\w\s,.!?:-]", "", text)
            if not clean.strip():
                status = "skipped"
                timing.mark("tts_skipped", extra="reason=empty")
                return

            LOG.info("[PIPER SPEAKING] %r", clean)
            voice_model = CURRENT_CONFIG.get("voice_model", "piper/en_GB-semaine-medium.onnx")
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
            output_rate = native_rate if use_native_rate else PIPER_RATE
            with sd.RawOutputStream(samplerate=output_rate,
                                    channels=1, dtype='int16', 
                                    device=None, latency='low', blocksize=2048) as stream:
                if envelope is not None:
                    latency = observe(getattr, stream, "latency", None)
                    if stats is not None:
                        stats.output_rate = output_rate
                        stats.latency_s = latency
                    if latency is None:
                        latency = 0.0
                while not self.interrupted.is_set() and not self.exiting:
                    data = self.current_audio_process.stdout.read(4096)
                    if not data or self.interrupted.is_set() or self.exiting:
                        break
                    if stats is not None and stats.first_voiced_pcm is None:
                        stats.pcm_read_at = time.perf_counter()
                    
                    audio_chunk = np.frombuffer(data, dtype=np.int16)
                    if len(audio_chunk) > 0:
                        if not sent_audio:
                            timing.mark("tts_first_pcm")
                        if use_native_rate:
                            num_samples = int(len(audio_chunk) * (native_rate / PIPER_RATE))
                            audio_chunk = scipy.signal.resample(audio_chunk, num_samples).astype(np.int16)
                        payload = audio_chunk.tobytes()
                        if envelope is not None:
                            windows = observe(rms_windows, audio_chunk, output_rate,
                                              window_ms=envelope.config.window_ms)
                        if self.interrupted.is_set() or self.exiting:
                            break
                        if not sent_audio:
                            timing.mark("tts_audio_submit")
                            sent_audio = True
                        if envelope is not None:
                            observe(envelope.submit, session, windows, latency_s=latency)
                        if stats is not None:
                            write_start = time.perf_counter()
                        underflow = stream.write(payload)
                        if stats is not None:
                            stats.write_times.append(time.perf_counter() - write_start)
                            stats.writes += 1
                        if envelope is not None:
                            observe(envelope.write_done, session, underflow=underflow)
                # Normal context exit drains PortAudio. No extra half-second gap
                # between sentences or before opening the follow-up microphone.
                if self.interrupted.is_set() or self.exiting:
                    stream.abort()
            if not sent_audio and not self.interrupted.is_set():
                timing.mark("tts_no_audio")
            status = "done" if sent_audio else "no_audio"
            return sent_audio and not self.interrupted.is_set() and not self.exiting
                    
        except Exception as e:
            timing.mark("tts_failed", extra=f"error={str(e)!r}")
        finally:
            # Normal stream exit has drained. Clear before _tts_worker notifies waiters.
            if envelope is not None:
                envelope.reset(session)
            if self.current_audio_process:
                if self.current_audio_process.stdout: self.current_audio_process.stdout.close()
                if self.current_audio_process.poll() is None: self.current_audio_process.terminate()
                self.current_audio_process = None
            if stats is not None:
                if self.exiting:
                    status = "shutdown"
                elif self.interrupted.is_set():
                    status = "interrupted"
                elif envelope is None:
                    status = "observer_failed"
                _log_lip_sync(stats, timing, session, status)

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
        system = {"role": "system", "content": SYSTEM_PROMPT}
        if os.path.exists(MEMORY_FILE):
            try:
                with open(MEMORY_FILE, "r") as f:
                    saved = json.load(f)
                return [system] + [msg for msg in saved if msg.get("role") in ("user", "assistant")][-10:]
            except: pass
        return [system]

    def _history(self):
        return self.permanent_memory[:1] + (self.permanent_memory[1:] + self.session_memory)[-10:]

    def save_chat_history(self):
        with open(MEMORY_FILE, "w") as f: 
            json.dump(self._history(), f, indent=4)

if __name__ == "__main__":
    LOG.info("--- SYSTEM STARTING ---")
    root = tk.Tk()
    app = BotGUI(root)
    root.mainloop()
