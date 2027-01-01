import io
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from agent import BotGUI, BotStates, FaceStats, TimingTrace
from core.audio_bus import SpeechEnvelope, rms_windows
from core.state import StateManager
from ui.face_engine import FaceAnimator


class PiperEnvelopeTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.bot = bot = BotGUI.__new__(BotGUI)
        bot.state_manager = StateManager(BotStates.SPEAKING)
        bot.speech_envelope = SpeechEnvelope(bot.state_manager, clock=lambda: self.now)
        bot.face_engine = Mock()
        bot.face_animator = FaceAnimator()
        bot.face_canvas = Mock()
        bot._last_face_frame = None
        bot._hud_visible = False
        bot.master = Mock()
        bot.set_state = Mock()
        bot.exiting = False
        bot.current_audio_process = None
        bot.music_lock = threading.Lock()
        bot.music_playback = None
        bot.thinking_sound_active = threading.Event()
        bot.recording_active = threading.Event()
        bot.ptt_event = threading.Event()
        bot.interrupted = threading.Event()
        bot.tts_active = threading.Event()
        bot.tts_queue = []
        bot.tts_condition = threading.Condition()
        bot.turn_timing = TimingTrace(1)
        bot.playback_ok = None
        bot.session_memory = []
        self.sd = self.enterContext(patch("agent.sd"))
        self.sd.query_devices.return_value = {"default_samplerate": 48000}
        self.stream = MagicMock(latency=0.010)
        self.stream.write.return_value = False
        self.output = self.sd.RawOutputStream.return_value
        self.output.__enter__.return_value = self.stream
        self.popen = self.enterContext(patch("agent.subprocess.Popen"))
        self.tone = np.full(2048, 4096, np.int16).tobytes()
        self.popen.side_effect = lambda *args, **kwargs: self.piper(self.tone)

    @staticmethod
    def piper(data):
        process = Mock(stdin=io.BytesIO(), stdout=io.BytesIO(data))
        process.poll.return_value = 0
        return process

    def frame(self, now):
        self.now = now
        self.bot.update_animation()
        return self.bot.face_engine.render.call_args.args[0].mouth_openness

    @patch("agent.BMO_DEBUG", True)
    def test_debug_distinguishes_voiced_submission_due_publication_and_draw(self):
        bot = self.bot
        bot.turn_timing = TimingTrace(7, started_at=2.0)
        bot.face_stats = FaceStats()
        self.now = 2.0
        second = np.full(2048, 4096, np.int16)
        second[:409] = 0
        self.popen.side_effect = [self.piper(bytes(4096) + second.tobytes())]

        def write(payload):
            if self.stream.write.call_count == 1:
                self.now = 2.050
            else:
                bot.face_engine.render.return_value = False  # Coordinates still rounded to previous pose.
                self.frame(2.130)
                bot.face_engine.render.return_value = True
                self.frame(2.150)
            return False

        self.stream.write.side_effect = write
        with patch("agent.time.perf_counter", side_effect=lambda: self.now), \
                self.assertLogs("bmo", "DEBUG") as logs:
            self.assertTrue(bot.speak("Hello", bot.timing))
        summary, = [r.getMessage() for r in logs.records if "[LIP_SYNC]" in r.getMessage()]
        fields = dict(pair.split("=") for pair in summary.split()[1:])
        self.assertEqual((fields["turn"], fields["utterance"], fields["status"]), ("7", "1", "done"))
        self.assertEqual(fields["output_rate"], "22050")
        self.assertEqual(fields["writes"], "2")
        for key, value in {
            "reported_latency_ms": 10, "first_submit_ms": 0,
            "first_voiced_pcm_ms": 50, "first_voiced_submit_ms": 50,
            "voiced_offset_in_write_ms": 409000 / 22050,
            "first_envelope_due_ms": 10 + (2048 + 409) * 1000 / 22050,
            "visual_lead_ms": 0.0,
            "first_visual_due_ms": 10 + (2048 + 409) * 1000 / 22050,
            "first_mouth_published_ms": 130, "first_mouth_rendered_ms": 150,
            "mouth_cleared_ms": 150,
            "write_p95_ms": 100, "write_max_ms": 100,
            "max_timeline_ahead_ms": 10 + 4096000 / 22050 - 50,
        }.items():
            self.assertAlmostEqual(float(fields[key]), value, delta=0.01, msg=key)
        self.assertEqual(bot.state_manager.mouth_openness, 0)

    @patch("agent.BMO_DEBUG", True)
    def test_corrected_visual_onset_preserves_write_and_drain(self):
        bot = self.bot
        bot.speech_envelope = SpeechEnvelope(bot.state_manager, visual_lead_ms=186, clock=lambda: self.now)
        bot.turn_timing = TimingTrace(7, started_at=0.0)
        self.stream.latency = 0.18576
        self.assertEqual(self.frame(0.0), 0.0)

        def write(payload):
            self.assertEqual(self.frame(0.0), 0)
            self.assertGreater(self.frame(0.024), 0.6)
            return False

        self.stream.write.side_effect = write
        with self.assertLogs("bmo", "DEBUG") as logs:
            self.assertTrue(bot.speak("Hello!", bot.timing))
        self.stream.write.assert_called_once_with(self.tone)
        self.output.__exit__.assert_called_once()
        self.sd.RawOutputStream.assert_called_once_with(
            samplerate=22050, channels=1, dtype="int16", device=None, latency="low", blocksize=2048,
        )
        self.stream.abort.assert_not_called()
        self.assertIn("first_envelope_due_ms=185.76", logs.output[-1])
        self.assertIn("visual_lead_ms=185.76 first_visual_due_ms=0.00 mouth_cleared_ms=24.00", logs.output[-1])
        self.assertEqual(bot.state_manager.mouth_openness, 0)

    @patch("agent.BMO_DEBUG", True)
    def test_one_summary_per_utterance_and_no_stale_values_after_silence(self):
        self.popen.side_effect = [self.piper(self.tone), self.piper(bytes(4096))]
        self.stream.write.side_effect = [True, False]
        self.bot.turn_timing = TimingTrace(9, started_at=0)
        with self.assertLogs("bmo", "DEBUG") as logs:
            self.assertTrue(self.bot.speak("One", self.bot.timing))
            self.assertTrue(self.bot.speak("Two", self.bot.timing))
        first, second = [r.getMessage() for r in logs.records if "[LIP_SYNC]" in r.getMessage()]
        self.assertIn("turn=9 utterance=1", first)
        self.assertIn("underflows=1", first)
        self.assertIn("turn=9 utterance=2", second)
        self.assertIn("underflows=0", second)
        for key in ("first_voiced_pcm", "first_envelope_due", "first_mouth_published", "first_mouth_rendered"):
            self.assertIn(f"{key}_ms=na", second)

    @patch("agent.BMO_DEBUG", False)
    def test_debug_off_skips_collection_and_summary(self):
        with patch("agent.LipSyncStats") as stats, self.assertLogs("bmo", "DEBUG") as logs:
            self.assertTrue(self.bot.speak("Hello", self.bot.timing))
        stats.assert_not_called()
        self.assertFalse(any("[LIP_SYNC]" in line for line in logs.output))

    def test_one_write_yields_timed_mouth_motion_then_resets_after_drain(self):
        bot = self.bot
        pcm = np.zeros(2048, dtype=np.int16)
        pcm[409:1228] = 6000  # Windows two and three only.
        self.popen.side_effect = [self.piper(pcm.tobytes())]
        observations = []
        timing = Mock()
        timing.mark.side_effect = lambda label, **kw: observations.append(
            (label, bot.state_manager.mouth_openness)
        )

        def write(payload):
            observations.append(("write", self.frame(0.005)))
            observations.append(("silent", self.frame(0.025)))
            observations.append(("voiced", self.frame(0.060)))
            return False

        def drain(*args):
            observations.append(("drain", self.frame(0.100)))
            return False

        self.stream.write.side_effect = write
        self.output.__exit__.side_effect = drain
        self.assertTrue(bot.speak("Hello!", timing))
        self.assertEqual(observations[:4], [
            ("tts_first_pcm", 0), ("tts_audio_submit", 0), ("write", 0), ("silent", 0),
        ])
        self.assertGreater(dict(observations)["voiced"], 0.8)
        self.assertTrue(0 < dict(observations)["drain"] < 0.5)
        self.stream.write.assert_called_once_with(pcm.tobytes())
        self.assertEqual(bot.state_manager.mouth_openness, 0)
        self.assertEqual(self.frame(0.101), 0)

    def test_bytes_and_stream_settings_match_with_and_without_observation(self):
        payload = np.arange(-1100, 1100, dtype=np.int16).tobytes()
        self.popen.side_effect = lambda *args, **kwargs: self.piper(payload)
        bus = self.bot.speech_envelope
        advanced = SpeechEnvelope(self.bot.state_manager, visual_lead_ms=186, clock=lambda: self.now)
        for rate in (22050, 48000):
            self.sd.check_output_settings.side_effect = None if rate == 22050 else ValueError("unsupported")
            writes = []
            for envelope in (None, bus, advanced):
                self.bot.speech_envelope = envelope
                self.stream.write.reset_mock()
                with patch("agent.rms_windows", wraps=rms_windows) as analyze:
                    self.assertTrue(self.bot.speak("Hi!", self.bot.timing))
                self.sd.RawOutputStream.assert_called_with(
                    samplerate=rate, channels=1, dtype="int16", device=None, latency="low", blocksize=2048,
                )
                writes.append([c.args[0] for c in self.stream.write.call_args_list])
                if envelope is None:
                    analyze.assert_not_called()
                else:
                    self.assertEqual([c.args[1] for c in analyze.call_args_list], [rate, rate])
                    self.assertEqual([c.args[0].tobytes() for c in analyze.call_args_list], writes[-1])
            self.assertEqual(writes[0], writes[1])
            self.assertEqual(writes[0], writes[2])
            self.assertEqual([len(chunk) for chunk in writes[0]],
                             [2 * int(n * rate / 22050) for n in (2048, 152)])
            if rate == 22050:
                self.assertEqual(b"".join(writes[0]), payload)

    def test_space_while_write_blocks_immediately_closes_and_invalidates_the_session(self):
        bot = self.bot
        writing, release = threading.Event(), threading.Event()

        def write(payload):
            writing.set()
            release.wait(3)
            return True  # Even a late underflow notification cannot republish.

        self.stream.write.side_effect = write
        with ThreadPoolExecutor(max_workers=1) as worker:
            playing = worker.submit(bot.speak, "Hello", bot.timing)
            try:
                self.assertTrue(writing.wait(2))
                self.assertGreater(self.frame(0.060), 0.8)
                bot.handle_speaking_interrupt()
                self.assertEqual(bot.state_manager.mouth_openness, 0)
                self.assertEqual(self.frame(0.070), 0)
                self.assertFalse(playing.done())
            finally:
                release.set()
            self.assertFalse(playing.result(timeout=2))
        self.stream.abort.assert_called_once()
        bot.interrupted.clear()
        self.assertEqual(self.frame(0.090), 0)
        self.stream.write.side_effect = None
        self.assertTrue(bot.speak("Next turn", bot.timing))

    def test_failed_write_resets_even_after_audio_was_submitted(self):
        levels = []

        def fail(payload):
            levels.append(self.frame(0.05))
            raise OSError("device disconnected")

        self.stream.write.side_effect = fail
        with self.assertLogs("bmo") as logs:
            self.assertFalse(self.bot.speak("Hello", self.bot.timing))
        self.assertTrue(any("tts_failed" in line for line in logs.output))
        self.assertGreater(levels[0], 0)
        self.assertEqual(self.bot.state_manager.mouth_openness, 0)
        self.assertEqual(self.frame(0.06), 0)

    def test_skipped_empty_and_failed_piper_leave_no_motion(self):
        for text, process in (("...", None), ("Hi", self.piper(b"")), ("Hi", OSError("no Piper"))):
            with self.subTest(text=text, process=process):
                self.bot.state_manager.set_mouth_openness(1)
                self.popen.side_effect = [process]
                self.assertFalse(self.bot.speak(text, self.bot.timing))
                self.assertEqual(self.bot.state_manager.mouth_openness, 0)
        self.stream.write.assert_not_called()

    def test_analysis_failure_cannot_change_audio_or_playback_success(self):
        for target in ("agent.rms_windows", "agent.SpeechEnvelope.submit", "agent.SpeechEnvelope.write_done"):
            with self.subTest(target=target):
                self.stream.write.reset_mock()
                self.popen.side_effect = [self.piper(self.tone * 2)]
                with patch(target, side_effect=RuntimeError("observer failed")) as observe:
                    self.assertTrue(self.bot.speak("Hello!", self.bot.timing))
                observe.assert_called_once()
                self.assertEqual([c.args[0] for c in self.stream.write.call_args_list], [self.tone, self.tone])
                self.assertEqual(self.frame(0.060), 0)

    def test_sampler_failure_disables_only_lip_sync(self):
        self.bot.state_manager.set_mouth_openness(0.9)
        with patch.object(self.bot.speech_envelope, "publish_due", side_effect=ValueError()), \
                self.assertLogs("bmo", "ERROR"):
            self.assertEqual(self.frame(0.1), 0)
        self.assertIsNone(self.bot.speech_envelope)
        self.assertTrue(self.bot.speak("Hello!", self.bot.timing))
        self.stream.write.assert_called_once_with(self.tone)
        self.bot.master.after.assert_called_once()

    def test_reset_between_sentences_before_worker_signals_follow_up(self):
        bot = self.bot
        levels = []

        def write(payload):
            levels.append(self.frame(self.now + 0.060))
            return False

        def mark(label, **kwargs):
            if label in ("tts_start", "tts_done"):
                levels.append(bot.state_manager.mouth_openness)

        bot.turn_timing.mark = mark
        self.stream.write.side_effect = write
        bot.queue_tts("First.")
        bot.queue_tts("Second.")
        worker = threading.Thread(target=bot._tts_worker, daemon=True)
        worker.start()
        try:
            with bot.tts_condition:
                self.assertTrue(bot.tts_condition.wait_for(
                    lambda: not bot.tts_queue and not bot.tts_active.is_set(), timeout=2,
                ))
            self.assertTrue(bot._finish_reply("Question", "First. Second."))
            self.assertTrue(bot.playback_ok)
            self.assertEqual(bot.state_manager.mouth_openness, 0.0)
            self.assertEqual(len(levels), 6)
            for start, middle, end in (levels[:3], levels[3:]):
                self.assertEqual((start, end), (0.0, 0.0))
                self.assertGreater(middle, 0.8)
        finally:
            with bot.tts_condition:
                bot.exiting = True
                bot.tts_condition.notify_all()
            worker.join(2)
        self.assertFalse(worker.is_alive())

    @patch("agent.ollama.generate")
    def test_shutdown_clears_pending_motion(self, generate):
        bot = self.bot
        bot.save_chat_history = Mock()
        bot.stop_music_button = Mock()
        session = bot.speech_envelope.begin()
        bot.speech_envelope.submit(session, ((0.1, 1.0),))
        self.assertGreater(self.frame(0.04), 0.8)
        bot.safe_exit()
        self.assertEqual(bot.state_manager.mouth_openness, 0.0)
        self.assertEqual(bot.speech_envelope.publish_due(), 0.0)
