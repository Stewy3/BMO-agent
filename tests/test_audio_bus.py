import math
import unittest

import numpy as np

from core.audio_bus import EnvelopeConfig, LipSyncStats, SpeechEnvelope, rms_windows
from core.state import BotStates, StateManager


class PcmTests(unittest.TestCase):
    def test_piper_chunk_has_five_even_windows_and_no_lost_samples(self):
        pcm = np.arange(-1024, 1024, dtype=np.int16)
        original = pcm.copy()
        windows = rms_windows(pcm, 22050)
        self.assertEqual(len(windows), 5)
        self.assertAlmostEqual(sum(dt for dt, _ in windows), len(pcm) / 22050)
        start = 0
        for seconds, rms in windows:
            frames = round(seconds * 22050)
            self.assertIn(frames, (409, 410))
            expected = pcm[start:start + frames].astype(np.float64) / 32768
            self.assertAlmostEqual(rms, math.sqrt(np.mean(expected ** 2)))
            start += frames
        self.assertEqual(start, len(pcm))
        np.testing.assert_array_equal(pcm, original)

    def test_signed_extremes_bytes_and_normalized_float_are_equivalent(self):
        pcm = np.array([-32768, -16384, 0, 16384, 32767], dtype=np.int16)
        floats = pcm.astype(np.float32) / 32768
        expected = math.sqrt((1 + 0.25 + 0.25 + (32767 / 32768) ** 2) / 5)
        for data in (pcm, pcm.tobytes(), floats, pcm[:, None]):
            with self.subTest(kind=type(data)):
                before = bytes(data)
                (duration, level), = rms_windows(data, 22050)
                self.assertEqual(bytes(data), before)
                self.assertAlmostEqual(duration, 5 / 22050)
                self.assertAlmostEqual(level, expected)
                self.assertIs(type(level), float)
        self.assertEqual(rms_windows(b"\x00\x80", 22050)[0][1], 1.0)

    def test_known_sine_rms_and_partial_tail_at_multiple_rates(self):
        for rate in (22050, 44100, 48000):
            frames = rate // 50
            tone = (0.2 * np.sin(np.arange(frames) * (2 * math.pi * 100 / rate))).astype(np.float32)
            (duration, rms), = rms_windows(tone, rate)
            self.assertAlmostEqual(duration, 0.020)
            self.assertAlmostEqual(rms, 0.2 / math.sqrt(2))
            for size in (1, 13, frames - 1):
                (duration, _), = rms_windows(tone[:size], rate)
                self.assertAlmostEqual(duration, size / rate)

    def test_invalid_samples_do_not_poison_the_envelope_or_modify_input(self):
        pcm = np.array([np.nan, np.inf, -np.inf, 2, -2], np.float32)
        pcm.flags.writeable = False
        before = pcm.tobytes()
        self.assertAlmostEqual(rms_windows(pcm, 22050)[0][1], math.sqrt(2 / 5))
        self.assertEqual(pcm.tobytes(), before)
        for bad in (None, b"", b"\x01", np.array([], np.int16), np.zeros((4, 2), np.int16),
                    np.array(1, dtype=np.int16), np.zeros(4, np.uint8)):
            self.assertEqual(rms_windows(bad, 22050), ())
        for rate in (0, -1, None, math.inf, math.nan):
            self.assertEqual(rms_windows(pcm, rate), ())
        self.assertEqual(rms_windows(pcm, 22050, window_ms=0), ())


class EnvelopeTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.state = StateManager(BotStates.SPEAKING)
        self.bus = SpeechEnvelope(self.state, clock=lambda: self.now)
        self.session = self.bus.begin()

    def at(self, seconds):
        self.now = seconds
        level = self.bus.publish_due()
        self.assertIs(type(level), float)
        self.assertEqual(level, self.state.mouth_openness)
        self.assertTrue(0 <= level <= 1)
        return level

    def test_noise_floor_gain_ceiling_and_exact_silence(self):
        for amplitude, expected in ((0, 0), (0.004, 0), (0.05, 0.352), (0.1, 0.752), (1, 1)):
            session = self.bus.begin()
            samples = np.full(4410, amplitude, np.float32)
            self.bus.submit(session, rms_windows(samples, 22050))
            self.assertAlmostEqual(self.at(self.now + 0.19), expected, places=4)

    def test_elapsed_time_attack_release_and_hard_close(self):
        self.bus.submit(self.session, ((0.100, 1.0), (0.200, 0.0)))
        self.assertEqual(self.at(0), 0)
        self.assertAlmostEqual(self.at(0.015), 1 - math.exp(-1))
        peak = self.at(0.100)
        self.assertAlmostEqual(self.at(0.135), peak * math.exp(-1))
        self.assertEqual(self.at(0.240), 0.0)

    def test_latency_and_adjacent_buffers_do_not_stack_delay(self):
        self.bus.submit(self.session, ((0.040, 0.0),), latency_s=0.030)
        self.bus.write_done(self.session)
        self.now = 0.020
        self.bus.submit(self.session, ((0.040, 1.0),), latency_s=0.030)
        self.assertEqual(self.at(0.025), 0)
        self.assertEqual(self.at(0.065), 0)
        self.assertAlmostEqual(self.at(0.085), 1 - math.exp(-1))
        self.bus.write_done(self.session)
        # No more PCM: decay even if the producer stalls instead of returning EOF.
        self.assertEqual(self.at(0.300), 0)
        self.bus.submit(self.session, ((0.040, 1.0),), latency_s=0.030)
        self.assertEqual(self.at(0.325), 0)
        self.assertAlmostEqual(self.at(0.345), 1 - math.exp(-1))

    def test_different_tick_rates_and_skipped_frames_match(self):
        windows = tuple((0.02, rms) for rms in (0.05, 0.1, 0, 0.12, 0, 0, 0.07, 0.1, 0, 0))
        results = []
        for fps in (30, 60, 120, 0):
            self.now = 0.0
            self.session = self.bus.begin()
            self.bus.submit(self.session, windows)
            for i in range(fps // 6):
                self.at(i / fps)
            results.append(self.at(0.17))
        self.assertGreater(results[0], 0.1)
        self.assertEqual(results, [results[0]] * len(results))

    def test_underflow_reanchors_only_current_write_at_submission(self):
        self.bus.submit(self.session, ((0.1, 0),))
        self.bus.write_done(self.session)
        self.now = 0.04
        self.bus.submit(self.session, ((0.08, 1),), latency_s=0.01)
        self.now = 0.065
        self.bus.write_done(self.session, underflow=True)
        self.assertAlmostEqual(self.at(0.065), 1 - math.exp(-1))

    def test_visual_lead_moves_onset_and_release_without_reanchoring_writes(self):
        baseline = self.bus
        self.bus = SpeechEnvelope(self.state, visual_lead_ms=150, clock=lambda: self.now)
        stats = LipSyncStats()
        sid = self.bus.begin(stats)
        self.now = 2.0
        self.assertEqual(self.at(2.0), 0.0)  # No motion before the first write.
        original = baseline.begin()
        for bus, session in ((baseline, original), (self.bus, sid)):
            bus.submit(session, ((0.020, 0), (0.080, 1)), latency_s=0.18576)
            bus.write_done(session)
        self.now = 2.050
        for bus, session in ((baseline, original), (self.bus, sid)):
            bus.submit(session, ((0.150, 0),), latency_s=0.18576)
            bus.write_done(session)
        self.assertAlmostEqual(stats.first_envelope_due, 2.20576)
        self.assertAlmostEqual(stats.first_visual_due, 2.05576)
        self.assertEqual(self.at(2.055), 0.0)
        for t in (2.070, 2.120, 2.180, 2.290):
            corrected = self.at(t)
            self.now = t + 0.150
            self.assertAlmostEqual(corrected, baseline.publish_due(), msg=t)
        self.now = 2.5
        self.bus.reset(sid)
        self.assertEqual(stats.mouth_cleared, 2.5)
        self.assertEqual(self.at(2.5), 0.0)

    def test_visual_lead_is_bounded_by_safe_range_and_reported_latency(self):
        for requested, latency, applied in (
            (10000, 0.4, 0.2), (186, 0.04, 0.04), (186, 0.0, 0.0),
            (186, float("nan"), 0.0), (-10, 0.18, 0.0), (float("inf"), 0.18, 0.0),
        ):
            with self.subTest(requested=requested, latency=latency):
                stats = LipSyncStats()
                self.now = 0.0
                self.bus = SpeechEnvelope(self.state, visual_lead_ms=requested, clock=lambda: self.now)
                session = self.bus.begin(stats)
                self.bus.submit(session, ((0.1, 1),), latency_s=latency)
                self.assertEqual(stats.visual_lead_s, applied)
                self.assertEqual(self.at(0.0), 0.0)
                self.assertGreater(self.at(stats.first_visual_due + 0.015), 0.6)

    def test_visual_lead_survives_underflow_and_does_not_revive_a_cancelled_session(self):
        self.bus = SpeechEnvelope(self.state, visual_lead_ms=150, clock=lambda: self.now)
        session = self.bus.begin()
        self.bus.submit(session, ((0.1, 0),), latency_s=0.18)
        self.bus.write_done(session)
        self.now = 0.050
        self.bus.submit(session, ((0.1, 1),), latency_s=0.18)
        self.bus.write_done(session, underflow=True)
        self.assertEqual(self.at(0.079), 0.0)
        self.assertAlmostEqual(self.at(0.095), 1 - math.exp(-1))
        self.bus.reset()
        self.bus.write_done(session, underflow=True)
        self.assertEqual(self.at(0.100), 0.0)

    def test_cancel_and_old_worker_cannot_mutate_new_session(self):
        self.bus.submit(self.session, ((0.1, 1),))
        self.assertGreater(self.at(0.05), 0)
        self.bus.reset()
        self.assertEqual(self.state.mouth_openness, 0)
        self.bus.submit(self.session, ((0.10, 1),))
        self.assertEqual(self.at(0.07), 0)
        current = self.bus.begin()
        self.bus.submit(current, ((0.100, 0.05),))
        self.bus.write_done(self.session, underflow=True)
        self.bus.reset(self.session)
        self.assertAlmostEqual(self.at(0.085), 0.352 * (1 - math.exp(-1)))
        self.bus.submit(current, ())
        self.assertEqual(self.at(0.090), 0)

    def test_backlog_is_bounded_and_does_not_replay_expired_motion(self):
        bus = SpeechEnvelope(self.state, config=EnvelopeConfig(max_windows=5), clock=lambda: self.now)
        session = bus.begin()
        for _ in range(100):
            bus.submit(session, ((0.02, 1.0),))
            bus.write_done(session)
        self.assertEqual(len(bus._segments), 5)
        self.now = 1.95
        self.assertAlmostEqual(bus.publish_due(), 1.0)
        self.now = 2.3
        self.assertEqual(bus.publish_due(), 0.0)

    def test_oversized_submission_keeps_tail_on_original_clock(self):
        bus = SpeechEnvelope(self.state, config=EnvelopeConfig(max_windows=5), clock=lambda: self.now)
        session = bus.begin()
        bus.submit(session, ((0.02, 1.0),) * 10)
        bus.write_done(session, underflow=True)
        self.now = 0.08
        self.assertEqual(bus.publish_due(), 0)
        self.now = 0.14
        self.assertGreater(bus.publish_due(), 0.9)

    def test_ui_skips_busy_publisher_without_losing_time(self):
        self.bus.submit(self.session, ((0.100, 1),))
        with self.bus._lock:
            self.assertEqual(self.at(0.03), 0)
        self.assertAlmostEqual(self.at(0.06), 1 - math.exp(-4))
