"""Local Whisper decoding helpers for BMO's speech transcript."""

import io
import math
import os
import re
import subprocess
import threading
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np


WHISPER_COMMAND = (
    "./whisper.cpp/build/bin/whisper-cli",
    "-m", "./whisper.cpp/models/ggml-base.en.bin",
    "-l", "en",
)
_TIMESTAMP = re.compile(r"^\[\d[\d:.]*(?:\s+-->\s+\d[\d:.]*)?\]\s*")


def parse_whisper_output(output):
    """Keep the text of every segment, without timestamps or blank-audio cues."""
    segments = (_TIMESTAMP.sub("", line.strip()) for line in output.splitlines())
    return " ".join(text for text in segments if text and text != "[BLANK_AUDIO]")


def write_audio_wav(destination, chunks, samplerate):
    """Encode mono float microphone chunks as a 16-bit WAV."""
    audio = np.concatenate(chunks, axis=0).flatten()
    np.nan_to_num(audio, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.clip(audio, -1, 1, out=audio)
    with wave.open(destination, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(samplerate)
        wav.writeframes((audio * 32767).astype("<i2").tobytes())
    return len(audio)


class LiveWhisper:
    """Decode growing snapshots without queuing work behind a busy decoder."""

    def __init__(self, samplerate):
        self.samplerate = samplerate
        self._next_frame = int(0.9 * samplerate)
        self._step_frames = int(0.75 * samplerate)
        self._last_voice_frame = 0
        self._future = None
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="whisper-preview")
        self._lock = threading.Lock()
        self._process = None
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        with self._lock:
            self._closed = True
            if self._process is not None:
                self._process.kill()
        self._worker.shutdown(wait=True, cancel_futures=True)

    def advance(self, chunks, num_frames, last_voice_frame):
        """Return a finished draft and start another if there's enough new audio."""
        text = ""
        if self._future is not None:
            if not self._future.done():
                return text
            finished, self._future = self._future, None
            text = finished.result()

        if num_frames >= self._next_frame and last_voice_frame > self._last_voice_frame:
            self._next_frame = num_frames + self._step_frames
            self._last_voice_frame = last_voice_frame
            # The recorder only appends; keep just the references to the chunks
            # available now and do all encoding and decoding on the worker.
            self._future = self._worker.submit(self._decode, tuple(chunks), num_frames)
        return text

    def _decode(self, chunks, num_frames):
        wav = io.BytesIO()
        write_audio_wav(wav, chunks, self.samplerate)
        # Whisper's encoder uses one position per 20 ms. Give short drafts
        # extra context beyond the last frame without encoding 30 s of padding.
        context = min(1500, math.ceil(50 * num_frames / self.samplerate) + 96)
        command = [
            *WHISPER_COMMAND, "-t", "3", "-ac", str(context),
            "-bs", "1", "-bo", "1", "-nf", "-nt", "-np",
            # Use stdin for audio and keep the normal stdout segment output.
            # An input of "-" otherwise also selects file-output-to-stdout
            # mode in newer CLIs, disabling the normal segment output.
            "-f", "-", "-of", os.devnull,
        ]
        with self._lock:
            if self._closed:
                return ""
            process = self._process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
        try:
            with process:
                try:
                    stdout, stderr = process.communicate(wav.getvalue(), timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()
                    raise
                if process.returncode:
                    details = stderr.decode("utf-8", errors="replace").strip()
                    raise RuntimeError(f"whisper-cli exited {process.returncode}: {details[-200:]}")
                return parse_whisper_output(stdout.decode("utf-8", errors="replace"))
        finally:
            with self._lock:
                self._process = None
