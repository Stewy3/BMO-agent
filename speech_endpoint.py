"""Detect the end of a wake-word command without looking at its transcript."""

import logging
import math

import numpy as np
from scipy.signal import resample_poly


LOG = logging.getLogger("bmo")
START_GRACE_SECONDS = 3.0
END_SILENCE_SECONDS = 0.8
SILERO_RATE = 16000
SILERO_FRAME = 480  # 30 ms at 16 kHz
SILERO_THRESHOLD = 0.5
SILERO_START_FRAMES = 3
RMS_THRESHOLD = 0.006


def load_silero():
    """OpenWakeWord already provides the CPU ONNX runtime for this model."""
    try:
        from openwakeword.vad import VAD

        model = VAD(n_threads=1)
    except Exception as exc:
        LOG.warning("[VAD] Silero unavailable; using volume fallback: %s", exc)
        return None
    LOG.info("[VAD] Silero loaded.")
    return model


class WakeSpeechDetector:
    """A fresh speech window for one turn, with timestamps in native mic frames."""

    def __init__(self, samplerate, silero=None):
        self.samplerate = samplerate
        self.frames_read = 0
        self.last_speech_frame = 0
        self.stop_reason = None
        self._start_deadline = round(START_GRACE_SECONDS * samplerate)
        self._end_silence = round(END_SILENCE_SECONDS * samplerate)
        self._onset_frames = 0
        self._silero = silero
        self._pending = np.empty(0, dtype=np.int16)
        self._vad_samples = 0
        factor = math.gcd(samplerate, SILERO_RATE)
        self._up, self._down = SILERO_RATE // factor, samplerate // factor
        if self._silero is not None:
            try:
                self._silero.reset_states()
            except Exception as exc:
                self._fall_back(exc)

    @property
    def backend(self):
        return "silero" if self._silero is not None else "rms"

    def advance(self, pcm):
        """Accept one block of mono int16 samples from the existing mic stream."""
        if self.stop_reason is not None or not pcm.size:
            return
        pcm = pcm.reshape(-1)
        start = self.frames_read
        self.frames_read += pcm.size

        if self._silero is not None:
            try:
                self._consume_silero(pcm, start)
                return
            except Exception as exc:
                self._fall_back(exc)

        rms = np.linalg.norm(pcm.astype(np.float32)) / (32768 * math.sqrt(pcm.size))
        self._observe(rms >= RMS_THRESHOLD, self.frames_read, confirm_frames=1)

    def _consume_silero(self, pcm, start):
        if self._up != self._down:
            # Only the detector gets the resampled signal. Keep the cumulative
            # sample count in sync even for rates not divisible by the block size.
            count = self.frames_read * self._up // self._down - start * self._up // self._down
            resampled = resample_poly(
                pcm.astype(np.float32), self._up, self._down,
                padtype="line" if pcm.size > 1 else "constant",
            )
            pcm = np.clip(np.rint(resampled[:count]), -32768, 32767).astype(np.int16)
        pending = np.concatenate((self._pending, pcm))
        complete = pending.size // SILERO_FRAME * SILERO_FRAME
        for offset in range(0, complete, SILERO_FRAME):
            score = self._silero.predict(pending[offset:offset + SILERO_FRAME], frame_size=SILERO_FRAME)
            if not math.isfinite(score):
                raise ValueError("invalid Silero speech score")
            self._vad_samples += SILERO_FRAME
            frame_end = self._vad_samples * self.samplerate // SILERO_RATE
            self._observe(score >= SILERO_THRESHOLD, frame_end, confirm_frames=SILERO_START_FRAMES)
            if self.stop_reason is not None:
                return
        self._pending = pending[complete:]

    def _observe(self, speech, frame_end, confirm_frames):
        if speech:
            self._onset_frames += 1
            if self.last_speech_frame or self._onset_frames >= confirm_frames:
                self.last_speech_frame = frame_end
        else:
            self._onset_frames = 0

        if self.last_speech_frame:
            if frame_end - self.last_speech_frame >= self._end_silence:
                self.stop_reason = "silence"
        elif frame_end >= self._start_deadline and not self._onset_frames:
            # If speech starts at the edge of the grace window, allow the
            # remaining confirmation frames instead of cutting the user off.
            self.stop_reason = "no_speech"

    def _fall_back(self, exc):
        LOG.warning("[VAD] Silero failed during capture; using volume fallback: %s", exc)
        self._silero = None
        self._onset_frames = 0
