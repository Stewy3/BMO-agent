import json
import os
import random
import threading
import unittest
from unittest.mock import Mock, mock_open, patch

from agent import BotGUI, CURRENT_CONFIG, FaceStats, TranscriptUpdates, load_config
from core.audio_bus import LipSyncStats
from core.state import BotStates, StateManager
from ui.face_engine import FaceAnimator, FaceEngine, FacePose


class AnimatorTests(unittest.TestCase):
    def setUp(self):
        self.animator = FaceAnimator(random.Random(17))

    def advance(self, dt, state=BotStates.IDLE, **kwargs):
        return self.animator.update(dt, state, "auto", 0, **kwargs)

    def test_auto_expressions_and_explicit_override(self):
        sleepy = self.advance(0.5, BotStates.WARMUP)
        idle = self.advance(0.5)
        listening = self.advance(0.5, BotStates.LISTENING)
        follow_up = self.advance(0.5, BotStates.FOLLOW_UP)
        self.assertLess(sleepy.eye_scale_y, idle.eye_scale_y)
        for pose in (listening, follow_up):
            self.assertGreater(pose.eye_scale_y, idle.eye_scale_y)
            self.assertGreater(pose.lean_scale, idle.lean_scale)
        thinking = self.advance(0.5, BotStates.THINKING)
        self.assertGreater(thinking.gaze_x, 0)
        self.assertLess(thinking.gaze_y, 0)
        self.assertAlmostEqual(thinking.mouth_openness, 0.28, places=2)
        self.assertLess(self.advance(0.5, BotStates.ERROR).smile_amount, 0)
        excited = self.animator.update(0.5, BotStates.IDLE, "excited", 0)
        self.assertGreater(excited.cheek_intensity, 0.9)
        self.assertGreater(excited.mouth_openness, 0.6)
        self.assertLess(self.advance(0.5, BotStates.IDLE).cheek_intensity, 0.05)

    def test_blink_closes_holds_and_reopens_on_random_schedule(self):
        first = self.animator.blink_start
        self.assertTrue(3 <= first <= 6)
        self.assertEqual(self.advance(first - 0.01).blink_amount, 0)
        self.assertTrue(0 < self.advance(0.04).blink_amount < 1)
        self.assertEqual(self.advance(0.05).blink_amount, 1)
        self.assertTrue(0 < self.advance(0.07).blink_amount < 1)
        self.assertEqual(self.advance(0.06).blink_amount, 0)
        self.assertTrue(3 <= self.animator.blink_start - first <= 6)

    def test_idle_breathing_and_glances_are_bounded(self):
        poses = [self.advance(1/30) for _ in range(600)]
        self.assertTrue(any(abs(p.gaze_x) > 5 for p in poses))
        self.assertTrue(all(abs(p.gaze_x) <= 20 and abs(p.gaze_y) <= 8 for p in poses))
        self.assertTrue(all(abs(p.bob_offset) <= 3 for p in poses))
        self.assertGreater(max(p.bob_offset for p in poses), 2)
        self.assertLess(min(p.bob_offset for p in poses), -2)

    def test_transitions_smoothly_converge_independent_of_frame_rate(self):
        def transition(fps):
            anim = FaceAnimator(random.Random(3))
            anim.update(1, BotStates.IDLE, "auto", 0)
            poses = [anim.update(1/fps, BotStates.THINKING, "auto", 0.9)
                     for _ in range(fps // 3)]
            self.assertTrue(0 < poses[0].gaze_x < poses[-1].gaze_x < 19)
            self.assertTrue(0 < poses[0].mouth_openness < poses[-1].mouth_openness <= 0.9)
            return poses[-1]

        slow, medium, fast = transition(30), transition(45), transition(60)
        for key in ("gaze_x", "eye_scale_y", "mouth_openness", "bob_offset"):
            self.assertAlmostEqual(getattr(slow, key), getattr(medium, key))
            self.assertAlmostEqual(getattr(medium, key), getattr(fast, key))

    def test_speaking_uses_only_live_openness_without_second_smoothing(self):
        self.advance(1, BotStates.THINKING)
        for expression in ("auto", "excited", "thoughtful"):
            for level in (0.0, 0.0, 0.25, 0.95, 0.03, 0.0):
                pose = self.animator.update(1/60, BotStates.SPEAKING, expression, level)
                self.assertEqual(pose.mouth_openness, level)
        self.assertGreater(self.animator.pose.brow_tilt, 0)

    def test_no_speech_carryover_after_interruption_or_follow_up(self):
        for state in (BotStates.IDLE, BotStates.FOLLOW_UP, BotStates.LISTENING):
            self.animator.update(1/60, BotStates.SPEAKING, "auto", 1.0)
            pose = self.animator.update(1/60, state, "auto", 1.0)
            self.assertEqual(pose.mouth_openness, 0.0)


class CanvasStub:
    """Track Tk commands without requiring a graphical session."""

    def __init__(self):
        self.items = {}
        self.draws = 0

    def configure(self, **options):
        self.options = options

    def create_oval(self, *points, **options):
        item = len(self.items) + 1
        self.items[item] = dict(options, coords=points, state="normal")
        return item

    create_line = create_polygon = create_oval

    def itemconfigure(self, item, **options):
        self.draws += 1
        self.items[item].update(options)

    def coords(self, item, *points):
        self.draws += 1
        self.items[item]["coords"] = points


class RendererTests(unittest.TestCase):
    def setUp(self):
        self.canvas = CanvasStub()
        self.face = FaceEngine(self.canvas)

    def test_items_are_reused_and_identical_pose_does_not_redraw(self):
        initial = set(self.canvas.items)
        self.assertTrue(self.face.render(FacePose()))
        calls = self.canvas.draws
        self.assertFalse(self.face.render(FacePose()))
        self.assertEqual(self.canvas.draws, calls)
        self.assertFalse(self.face.render(FacePose(blink_amount=1)))
        self.assertTrue(self.face.render(FacePose(mouth_openness=0.5)))
        anim = FaceAnimator(random.Random(7))
        for i in range(300):
            self.face.render(anim.update(1/30, BotStates.SPEAKING, "happy", (i % 10) / 9,
                                         hud_visible=i > 150))
        self.assertEqual(set(self.canvas.items), initial)
        self.assertEqual(self.canvas.options["bg"], "#98D8C8")
        self.assertEqual(self.canvas.items[self.face.mouth]["fill"], "#14261E")

    def test_mouth_profiles_and_accents(self):
        widths = []
        for opening in (0, 0.28, 0.60, 1):
            self.face.render(FacePose(mouth_openness=opening))
            x = self.canvas.items[self.face.mouth]["coords"][::2]
            widths.append(max(x) - min(x))
            for item, threshold in ((self.face.tongue, 0.52), (self.face.teeth, 0.72)):
                self.assertEqual(self.canvas.items[item]["state"],
                                 "normal" if opening > threshold else "hidden")
        closed, small, medium, wide = widths
        self.assertLess(small, closed)
        self.assertTrue(small < medium < wide)

    def test_blink_cheeks_error_and_hud_clearance(self):
        items = self.canvas.items
        self.face.render(FacePose())
        smile = items[self.face.mouth]["coords"]
        self.face.render(FacePose(smile_amount=-1, blink_amount=1))
        self.assertNotEqual(items[self.face.mouth]["coords"], smile)
        self.assertTrue(all(items[g]["state"] == "hidden" for g in self.face.glints))
        self.face.render(FacePose(hud_fraction=1, mouth_openness=1, cheek_intensity=1))
        self.assertTrue(all(items[g]["state"] == "normal" for g in self.face.glints))
        self.assertTrue(all(items[c]["fill"] == "#F28B9C" for c in self.face.cheeks))
        self.assertLess(max(items[self.face.mouth]["coords"][1::2]), 240)


class FaceIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.bot = bot = BotGUI.__new__(BotGUI)
        bot.master = Mock()
        bot.exiting = False
        bot.state_manager = StateManager(BotStates.IDLE)
        bot.transcript_updates = TranscriptUpdates()
        bot.background_label = Mock()
        bot.tts_active = threading.Event()
        bot.interrupted = threading.Event()
        bot.animations = {"idle": ["idle.png"], "singing": ["a.png", "b.png"]}
        bot.current_frame_index = 0
        self.enterContext(patch.dict(CURRENT_CONFIG, procedural_face=True))
        # These scheduler tests provide a fixed number of clock samples.
        self.enterContext(patch("agent.BMO_DEBUG", False))
        self.canvas = self.enterContext(patch("agent.tk.Canvas"))
        self.engine = self.enterContext(patch("ui.face_engine.FaceEngine"))

    @patch("agent.os.path.exists", return_value=True)
    def test_config_defaults_to_true_and_honors_only_booleans(self, exists):
        for config, expected in (({}, True), ({"procedural_face": True}, True),
                                 ({"procedural_face": False}, False),
                                 ({"procedural_face": "false"}, True),
                                 ({"procedural_face": None}, True)):
            with patch("builtins.open", mock_open(read_data=json.dumps(config))):
                self.assertIs(load_config()["procedural_face"], expected)

    def test_lip_sync_advance_default_and_environment_override(self):
        bot = self.bot
        for value, expected in ((None, 0.186), ("0", 0), ("500", 0.200), ("bad", 0.186), ("nan", 0.186)):
            with self.subTest(value=value), patch.dict(os.environ):
                os.environ.pop("BMO_LIP_SYNC_LEAD_MS", None)
                if value is not None:
                    os.environ["BMO_LIP_SYNC_LEAD_MS"] = value
                bot._init_face_engine()
                bus = bot.speech_envelope
                stats = LipSyncStats()
                session = bus.begin(stats)
                bus.submit(session, ((0.1, 0.8),), latency_s=0.25)
                self.assertEqual(stats.visual_lead_s, expected)

    def test_canvas_below_hud_and_one_callback_per_tick(self):
        bot = self.bot
        bot._init_face_engine()
        self.canvas.assert_called_once_with(bot.background_label, takefocus=False)
        self.canvas.return_value.bind.assert_called_once_with("<Button-1>", bot.toggle_hud_visibility)
        bot.state_manager.set_state(BotStates.SPEAKING)
        bot.tts_active.set()
        bot.face_animator = Mock()
        with patch("agent.time.perf_counter", side_effect=[1.0, 1.003]):
            bot.update_animation()
        # 60 FPS leaves about 14 ms after a 3 ms render.
        bot.master.after.assert_called_once_with(14, bot.update_animation)
        self.assertEqual(bot.face_animator.update.call_args.args[3], 0.0)
        bot.interrupted.set()
        bot.update_animation()
        self.assertEqual(bot.face_animator.update.call_args.args[3], 0.0)
        self.assertEqual(bot.master.after.call_count, 2)
        bot.exiting = True
        bot.update_animation()
        self.assertEqual(bot.master.after.call_count, 2)
        self.assertEqual(bot.state_manager.mouth_openness, 0)

    def test_frame_timer_carries_rounding_and_skips_missed_frames(self):
        bot = self.bot
        bot._init_face_engine()
        with patch("agent.time.perf_counter", side_effect=[
            1.0, 1.0, 1.017, 1.017, 1.033, 1.033, 1.250, 1.250,
        ]):
            for _ in range(4):
                bot.update_animation()
        delays = [c.args[0] for c in bot.master.after.call_args_list]
        self.assertEqual(delays, [17, 16, 17, 17])

    def test_debug_aggregates_frame_cost_stalls_and_transcript_delay_by_state(self):
        bot = self.bot
        bot.turn_timing = Mock(turn_id=3, started_at=0)
        bot.response_text = Mock()
        with patch("agent.BMO_DEBUG", True):
            bot._init_face_engine()
        bot.face_engine.render.return_value = True
        with self.assertLogs("bmo", "DEBUG") as logs:
            with patch("agent.time.perf_counter", side_effect=[1, 1.001, 1.003, 1.003]):
                bot.update_animation()
            bot.master.after.assert_called_once_with(14, bot.update_animation)
            with patch("agent.time.perf_counter", side_effect=[1.004, 1.012, 1.014]):
                bot._stream_to_text("Hello")
                bot.master.after.call_args.args[1]()
            for start in (1.017, 1.034, 1.122):
                with patch("agent.time.perf_counter", side_effect=[
                    start, start + 0.001, start + 0.003, start + 0.003,
                ]):
                    bot.update_animation()
            self.assertFalse(logs.records)
            bot.state_manager.set_state(BotStates.THINKING)
            with patch("agent.time.perf_counter", return_value=1.139):
                bot.update_animation()
        summary, = [r.getMessage() for r in logs.records]
        self.assertIn("[FACE_STATS] turn=3 state=idle hud=0 frames=4", summary)
        self.assertIn("frame_p50_ms=17.00 frame_p95_ms=88.00 frame_max_ms=88.00", summary)
        self.assertIn("missed_frames=4", summary)
        self.assertIn("pose_p95_ms=1.000 render_p95_ms=2.000", summary)
        self.assertIn("mouth_updates=4", summary)
        self.assertIn("text_updates=1 text_wait_p95_ms=8.00", summary)
        self.assertIn("text_work_p95_ms=2.00", summary)
        bot.response_text.insert.assert_called_once_with("end", "Hello")

    def test_text_before_first_speaking_frame_is_not_charged_to_idle(self):
        bot = self.bot
        bot.turn_timing = Mock(turn_id=8, started_at=0)
        bot.response_text = Mock()
        with patch("agent.BMO_DEBUG", True):
            bot._init_face_engine()
        bot.face_engine.render.return_value = True
        with self.assertLogs("bmo", "DEBUG") as logs:
            bot.update_animation()
            bot.update_animation()
            bot.state_manager.set_state(BotStates.SPEAKING)
            bot._stream_to_text("private text")
            bot.master.after.call_args.args[1]()
            bot.update_animation()
            bot.face_stats.flush()
        idle, speaking = logs.output
        self.assertIn("state=idle", idle)
        self.assertIn("text_updates=0", idle)
        self.assertIn("state=speaking", speaking)
        self.assertIn("text_updates=1", speaking)
        self.assertNotIn("private text", speaking)

    def test_debug_reporting_window_and_singing_do_not_change_scheduling(self):
        bot = self.bot
        bot.turn_timing = Mock(turn_id=5, started_at=0)
        with patch("agent.BMO_DEBUG", True):
            bot._init_face_engine()
        bot.face_engine.render.return_value = False
        with self.assertLogs("bmo", "DEBUG") as logs:
            for tick in range(303):
                with patch("agent.time.perf_counter", return_value=tick / 60):
                    bot.update_animation()
            bot.state_manager.set_state(BotStates.SINGING)
            bot.update_animation()
        self.assertEqual(len(logs.records), 2)
        self.assertIn("fps=60.0", logs.output[0])
        self.assertIn("mouth_updates=0", logs.output[0])
        self.assertEqual(bot.master.after.call_count, 304)
        bot.master.after.assert_called_with(100, bot.update_animation)

    def test_tap_repositions_face_and_preserves_controls_and_snapshot(self):
        bot = self.bot
        bot._init_face_engine()
        bot.response_text = Mock()
        bot.response_text.winfo_ismapped.side_effect = [False, True]
        bot.status_label = Mock()
        bot.exit_button = Mock()
        bot.stop_music_button = Mock()
        bot.state_manager.set_expression("happy")
        bot.state_manager.set_mouth_openness(0.75)
        bot.face_animator = Mock()
        tap = self.canvas.return_value.bind.call_args.args[1]
        tap()
        bot.update_animation()
        args, options = bot.face_animator.update.call_args
        self.assertEqual(args[1:], (BotStates.IDLE, "happy", 0.75))
        self.assertTrue(options["hud_visible"])
        tap()
        bot.update_animation()
        self.assertFalse(bot.face_animator.update.call_args.kwargs["hud_visible"])
        for widget in (bot.response_text, bot.status_label, bot.exit_button):
            widget.place.assert_called_once()
            widget.place_forget.assert_called_once()
        self.assertFalse(bot.stop_music_button.mock_calls)

    def test_debug_keeps_three_worst_stalls_and_records_unattributed_time(self):
        stats = FaceStats()
        key = (1, BotStates.IDLE, False)
        end = 0.0
        stats.frame(key, 0, 0.001, 0.002, 0, False, turn_elapsed=end)
        for gap in (0.25, 0.18, 0.4, 0.1):
            stats.text_update(key, 0.01, 0.05)
            end += gap
            stats.frame(key, gap, 0.001, 0.002, 5, False, turn_elapsed=end)
        with self.assertLogs("bmo", "DEBUG") as logs:
            stats.flush()
        self.assertIn("[FACE_STALL] turn=1 state=idle hud=0 count=4", logs.output[1])
        self.assertIn("worst=830.00,400.00,1.00,2.00,50.00,347.00;", logs.output[1])
        self.assertEqual(len(logs.output[1].split("worst=")[1].split(";")), 3)

    def test_singing_uses_png_then_restores_the_same_canvas(self):
        bot = self.bot
        bot._init_face_engine()
        bot.update_animation()
        bot.state_manager.set_state(BotStates.SINGING)
        bot.update_animation()
        self.canvas.return_value.place_forget.assert_called_once()
        bot.background_label.config.assert_called_once_with(image="b.png")
        bot.master.after.assert_called_with(100, bot.update_animation)
        bot.state_manager.set_state(BotStates.IDLE)
        bot.update_animation()
        self.assertEqual(self.canvas.return_value.place.call_count, 2)
        self.assertEqual(self.engine.return_value.render.call_count, 2)
        self.assertEqual(self.canvas.call_count, 1)

    def test_disabled_mode_never_builds_canvas(self):
        CURRENT_CONFIG["procedural_face"] = False
        self.bot._init_face_engine()
        self.bot.update_animation()
        self.canvas.assert_not_called()
        self.assertIsNone(self.bot.speech_envelope)
        self.bot.background_label.config.assert_called_once_with(image="idle.png")
        self.bot.master.after.assert_called_once_with(500, self.bot.update_animation)

    def test_initialization_failure_uses_png(self):
        self.engine.side_effect = RuntimeError("no renderer")
        with self.assertLogs("bmo", "ERROR"):
            self.bot._init_face_engine()
        self.bot.update_animation()
        self.canvas.return_value.destroy.assert_called_once()
        self.bot.background_label.config.assert_called_once_with(image="idle.png")

    def test_render_failure_disables_canvas_once(self):
        self.bot._init_face_engine()
        self.engine.return_value.render.side_effect = RuntimeError("draw failed")
        with self.assertLogs("bmo", "ERROR"):
            self.bot.update_animation()
        self.bot.update_animation()
        self.canvas.return_value.destroy.assert_called_once()
        self.assertEqual(self.bot.background_label.config.call_count, 2)
        self.assertEqual(self.bot.master.after.call_count, 2)
