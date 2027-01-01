"""Observe Piper PCM and sample a bounded speech envelope on the UI clock."""

import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Lock

import numpy as np

from core.state import StateManager


DEFAULT_VISUAL_LEAD_MS = 186.0
MAX_VISUAL_LEAD_MS = 200.0


@dataclass(frozen=True, slots=True)
class EnvelopeConfig:
    window_ms: float = 20.0      # Analysis only; never changes playback buffers.
    noise_floor: float = 0.006   # RMS relative to full scale.
    gain: float = 8.0            # Fixed gain, so silence cannot raise the gain.
    attack_ms: float = 15.0
    release_ms: float = 35.0
    close_threshold: float = 0.02
    max_windows: int = 64


_DEFAULTS = EnvelopeConfig()
Windows = tuple[tuple[float, float], ...]  # (duration in seconds, full-scale RMS)


def rms_windows(pcm: bytes | np.ndarray, sample_rate: int, *,
                window_ms: float = _DEFAULTS.window_ms) -> Windows:
    """Split a mono output buffer evenly, accounting for every sample exactly once."""
    if not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0
               for v in (sample_rate, window_ms)):
        return ()
    if isinstance(pcm, bytes):
        if len(pcm) % 2:
            return ()
        pcm = np.frombuffer(pcm, dtype=np.int16)
    if not isinstance(pcm, np.ndarray) or not pcm.size:
        return ()
    if pcm.ndim == 2 and pcm.shape[1] == 1:
        pcm = pcm[:, 0]
    if pcm.ndim != 1:
        return ()

    # Work on a private float buffer: even abs(-32768) overflows signed int16.
    if pcm.dtype == np.int16:
        samples = pcm.astype(np.float32)
        samples *= 1 / 32768
    elif pcm.dtype == np.float32:
        samples = np.nan_to_num(pcm, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(samples, -1.0, 1.0, out=samples)
    else:
        return ()

    n = len(samples)
    count = min(n, max(1, round(1000 * n / (sample_rate * window_ms))))
    edges = np.arange(count + 1, dtype=np.intp) * n // count
    sizes = np.diff(edges)
    np.square(samples, out=samples)
    energy = np.add.reduceat(samples, edges[:-1], dtype=np.float64)
    return tuple(zip((sizes / sample_rate).tolist(), np.sqrt(energy / sizes).tolist()))


@dataclass(frozen=True, slots=True)
class _Segment:
    start: float
    end: float
    initial: float
    target: float


@dataclass(slots=True)
class LipSyncStats:
    """Debug-only observations for one utterance. No PCM or transcript is retained."""

    output_rate: int = 0
    latency_s: float | None = None
    pcm_read_at: float | None = None
    first_submit: float | None = None
    first_voiced_pcm: float | None = None
    first_voiced_submit: float | None = None
    voiced_offset: float | None = None
    first_envelope_due: float | None = None
    visual_lead_s: float = 0.0
    first_visual_due: float | None = None
    first_mouth_published: float | None = None
    first_mouth_rendered: float | None = None
    mouth_cleared: float | None = None
    max_ahead_s: float = 0.0
    underflows: int = 0
    writes: int = 0
    write_times: deque = field(default_factory=lambda: deque(maxlen=2048))

    def submitted(self, now, start, end, windows, floor, visual_lead):
        if self.first_submit is None:
            self.first_submit = now
            self.visual_lead_s = visual_lead
        self.max_ahead_s = max(self.max_ahead_s, end - now)
        if self.first_voiced_submit is None:
            # The first buffer can be silent. Include any silent windows within
            # the first voiced buffer in the scheduled time, not its read time.
            offset = 0.0
            for duration, rms in windows:
                if rms > floor:
                    self.first_voiced_pcm = self.pcm_read_at
                    self.first_voiced_submit = now
                    self.voiced_offset = offset
                    self.first_envelope_due = start + offset
                    self.first_visual_due = max(now, self.first_envelope_due - visual_lead)
                    break
                offset += duration


class SpeechEnvelope:
    """One producer (Piper), one sampler (Tk). Never retain PCM or wait for a frame."""

    def __init__(self, state_manager: StateManager, *, config: EnvelopeConfig = _DEFAULTS,
                 visual_lead_ms: float = 0.0,
                 clock: Callable[[], float] = time.perf_counter) -> None:
        self.config = config
        self._state = state_manager
        self._clock = clock
        self._lock = Lock()
        self._generation = 0
        self._session = None
        self._segments = deque(maxlen=config.max_windows)
        self._in_flight = None
        self._stats = None
        lead = visual_lead_ms if math.isfinite(visual_lead_ms) else 0.0
        self._requested_lead = min(MAX_VISUAL_LEAD_MS, max(0.0, lead)) / 1000
        self._visual_lead = 0.0

    def _clear(self):
        self._segments.clear()
        self._in_flight = None
        self._visual_lead = 0.0
        self._state.set_mouth_openness(0.0)

    def begin(self, stats: LipSyncStats | None = None) -> int:
        with self._lock:
            self._clear()
            self._stats = stats
            self._generation += 1
            self._session = self._generation
            return self._session

    def reset(self, session_id: int | None = None) -> None:
        """Unconditional for Space/shutdown; an old worker cannot reset a newer utterance."""
        with self._lock:
            if session_id is None or session_id == self._session:
                self._session = None
                self._clear()
                if self._stats is not None:
                    self._stats.mouth_cleared = self._clock()
                self._stats = None

    def _approach(self, initial, target, seconds):
        tau = self.config.attack_ms if target > initial else self.config.release_ms
        value = target + (initial - target) * math.exp(-1000 * seconds / tau)
        return 0.0 if target == 0 and value < self.config.close_threshold else value

    def _value_at(self, segment, now):
        if now < segment.start:
            return 0.0
        value = self._approach(segment.initial, segment.target, min(now, segment.end) - segment.start)
        # A stalled producer must not leave the last vowel held open indefinitely.
        if now > segment.end:
            value = self._approach(value, 0.0, now - segment.end)
        return value

    def _append(self, start, windows):
        initial = self._value_at(self._segments[-1], start) if self._segments else 0.0
        for seconds, rms in windows:
            target = min(1.0, max(0.0, (rms - self.config.noise_floor) * self.config.gain))
            end = start + seconds
            self._segments.append(_Segment(start, end, initial, target))
            initial = self._approach(initial, target, seconds)
            start = end

    def submit(self, session_id: int, windows: Windows, *, latency_s: float = 0.0) -> None:
        """At the write boundary, make the timeline available even while write blocks."""
        if not isinstance(latency_s, (int, float)) or not math.isfinite(latency_s):
            latency_s = 0.0
        now = self._clock()
        # Bound even a single oversized input, including the underflow recovery
        # reference. Dropped windows still count towards elapsed playback time.
        skipped = 0.0
        if len(windows) > self.config.max_windows:
            skipped = sum(dt for dt, _ in windows[:-self.config.max_windows])
            windows = windows[-self.config.max_windows:]
        with self._lock:
            if self._session is None or session_id != self._session:
                return
            if not windows:
                self._clear()
                return
            # Apply device latency once, not once per consecutive write. After
            # starvation, anchor the new buffer to its own submission time.
            latency_s = max(0.0, latency_s)
            if not self._segments:
                # Set once for this timeline. Never look ahead past the device's
                # reported latency; an unknown latency gives no visual advance.
                self._visual_lead = min(self._requested_lead, latency_s)
            anchor = now + latency_s
            tail = self._segments[-1].end if self._segments else now
            start = tail if tail > now else anchor
            self._in_flight = (anchor + skipped, windows)
            self._append(start + skipped, windows)
            if self._stats is not None:
                self._stats.submitted(now, start + skipped, self._segments[-1].end,
                                      windows, self.config.noise_floor, self._visual_lead)

    def write_done(self, session_id: int, *, underflow: bool = False) -> None:
        with self._lock:
            if session_id != self._session or self._in_flight is None:
                return
            anchor, windows = self._in_flight
            self._in_flight = None
            if underflow:
                # PortAudio inserted silence before this write. Older queued
                # estimates are invalid; never restart a window at write return.
                self._segments.clear()
                self._append(anchor, windows)
                if self._stats is not None:
                    # Keep the original scheduled onset for diagnosis, even if
                    # the stream later discarded that estimate.
                    self._stats.underflows += 1

    def mouth_rendered(self, drawn: float) -> None:
        """Tk has submitted changed coordinates, not necessarily displayed pixels."""
        stats = self._stats
        if stats is not None and stats.first_mouth_published is not None and stats.first_mouth_rendered is None:
            stats.first_mouth_rendered = drawn

    def publish_due(self) -> float:
        """Sample at most once per Tk tick; elapsed audio time, not tick count, sets the level."""
        # A busy producer can cost one visual frame, never a Tk wait.
        if not self._lock.acquire(blocking=False):
            return self._state.mouth_openness
        try:
            if not self._segments:
                return 0.0
            # Shift only the view of the timeline. Keep sample timing,
            # producer re-anchoring and the write/drain sequence unchanged.
            now = self._clock() + self._visual_lead
            while len(self._segments) > 1 and self._segments[1].start <= now:
                self._segments.popleft()
            value = float(self._value_at(self._segments[0], now))
            # Serialize publication with reset so a late tick cannot undo Space.
            self._state.set_mouth_openness(value)
            if self._stats is not None and value > 0 and self._stats.first_mouth_published is None:
                self._stats.first_mouth_published = self._clock()
            return value
        finally:
            self._lock.release()
