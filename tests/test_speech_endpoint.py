import unittest
from unittest.mock import Mock, patch

import numpy as np

from speech_endpoint import SILERO_FRAME, SILERO_RATE, WakeSpeechDetector, load_silero


class SpeechEndpointTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.detector = WakeSpeechDetector(SILERO_RATE, self.model)
        self.frame = np.zeros(SILERO_FRAME, dtype=np.int16)

    def feed(self, score, frames):
        self.model.predict.return_value = score
        for _ in range(frames):
            self.detector.advance(self.frame)

    def test_speech_can_start_at_the_end_of_the_three_second_grace(self):
        self.feed(0.1, 99)
        self.assertIsNone(self.detector.stop_reason)
        self.feed(0.9, 1)  # First speech frame ends at exactly three seconds.
        self.assertIsNone(self.detector.stop_reason)
        self.feed(0.9, 2)
        self.assertEqual(self.detector.last_speech_frame, 102 * SILERO_FRAME)
        self.feed(0.1, 27)
        self.assertEqual(self.detector.stop_reason, "silence")

    def test_silence_timer_resets_when_speech_resumes_and_can_close_before_three_seconds(self):
        self.feed(0.9, 3)
        self.feed(0.1, 20)  # A 600 ms mid-sentence pause.
        self.assertIsNone(self.detector.stop_reason)
        self.feed(0.9, 1)
        self.feed(0.1, 26)  # 780 ms is not enough.
        self.assertIsNone(self.detector.stop_reason)
        self.feed(0.1, 1)
        self.assertEqual(self.detector.stop_reason, "silence")
        self.assertEqual(self.detector.frames_read - self.detector.last_speech_frame, 27 * SILERO_FRAME)
        self.assertLess(self.detector.frames_read, 3 * SILERO_RATE)

    def test_partial_resampled_frames_carry_over_between_reads(self):
        for rate in (16000, 22050, 44100, 48000):
            with self.subTest(rate=rate):
                model = Mock()
                model.predict.return_value = 0.9
                detector = WakeSpeechDetector(rate, model)
                chunk = np.full((rate // 20, 1), 1000, dtype=np.int16)
                for _ in range(10):
                    detector.advance(chunk)
                native_frames = len(chunk) * 10
                expected = native_frames * SILERO_RATE // rate // SILERO_FRAME
                self.assertEqual(detector.frames_read, native_frames)
                self.assertEqual(model.predict.call_count, expected)
                self.assertEqual(detector.last_speech_frame, expected * SILERO_FRAME * rate // SILERO_RATE)
                for call in model.predict.call_args_list:
                    frame, = call.args
                    self.assertEqual(frame.dtype, np.int16)
                    self.assertEqual(frame.shape, (SILERO_FRAME,))

    def test_inference_failure_keeps_detected_speech_and_continues_with_volume(self):
        self.feed(0.9, 3)
        self.model.predict.side_effect = RuntimeError("model stopped working")
        with self.assertLogs("bmo", "WARNING") as logs:
            self.feed(0.1, 26)
        self.assertIn("using volume fallback", logs.output[0])
        self.assertEqual(self.detector.backend, "rms")
        self.assertIsNone(self.detector.stop_reason)
        self.feed(0.1, 1)
        self.assertEqual(self.detector.stop_reason, "silence")
        self.assertEqual(self.detector.last_speech_frame, 3 * SILERO_FRAME)
        self.assertEqual(self.model.predict.call_count, 4)

    @patch("openwakeword.vad.VAD", side_effect=OSError("model missing"))
    def test_missing_model_uses_volume_with_the_same_start_deadline(self, _model):
        with self.assertLogs("bmo", "WARNING") as logs:
            self.assertIsNone(load_silero())
        self.assertIn("Silero unavailable", logs.output[0])
        detector = WakeSpeechDetector(SILERO_RATE)
        for _ in range(99):
            detector.advance(self.frame)
        self.assertIsNone(detector.stop_reason)
        detector.advance(self.frame)
        self.assertEqual(detector.stop_reason, "no_speech")
