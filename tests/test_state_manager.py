import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, call, patch

from agent import BotGUI
from core.state import BotStates, FaceExpressions, StateManager


class StateManagerTests(unittest.TestCase):
    def test_initial_state_and_independent_instances(self):
        first = StateManager()
        second = StateManager(BotStates.IDLE)
        self.assertEqual(first.current_state, BotStates.WARMUP)
        first.set_state(BotStates.LISTENING)
        self.assertTrue(second.is_state(BotStates.IDLE))
        self.assertFalse(second.is_state(BotStates.LISTENING))

    def test_face_names_and_duplicate_transitions(self):
        manager = StateManager()
        for name in ("idle", "follow_up", "listening", "thinking", "speaking", "singing",
                     "error", "capturing", "warmup"):
            with self.subTest(name=name):
                state = getattr(BotStates, name.upper())
                self.assertTrue(manager.set_state(state))
                self.assertEqual(manager.current_state, name)
                self.assertFalse(manager.set_state(state))

    def test_face_inputs_are_independent_of_operational_state(self):
        manager = StateManager()
        self.assertEqual(manager.face_snapshot(), (BotStates.WARMUP, FaceExpressions.AUTO, 0.0))
        manager.set_expression(FaceExpressions.EXCITED)
        manager.set_mouth_openness(0.42)
        self.assertEqual(manager.current_state, BotStates.WARMUP)
        manager.set_state(BotStates.LISTENING)
        self.assertEqual(manager.face_snapshot(), (BotStates.LISTENING, "excited", 0.42))
        self.assertEqual(StateManager().mouth_openness, 0.0)

    def test_clamp_mouth_openness_and_reject_invalid_values(self):
        manager = StateManager()
        for raw, expected in ((-2, 0.0), (0.56, 0.56), (1, 1.0), (2.1, 1.0),
                              (float("nan"), 0.0), (float("inf"), 0.0),
                              (-float("inf"), 0.0), (None, 0.0), ("bad", 0.0)):
            with self.subTest(raw=raw):
                manager.set_mouth_openness(raw)
                self.assertIsInstance(manager.mouth_openness, float)
                self.assertEqual(manager.mouth_openness, expected)

    def test_unknown_expression_reverts_to_auto(self):
        manager = StateManager()
        for expression in FaceExpressions.VALID:
            manager.set_expression(expression)
            self.assertEqual(manager.expression, expression)
        for invalid in ("nonsense", "", None, []):
            manager.set_expression(invalid)
            self.assertEqual(manager.expression, FaceExpressions.AUTO)

    def test_face_snapshots_during_concurrent_updates(self):
        manager = StateManager(BotStates.IDLE)
        start = threading.Barrier(4, timeout=5)

        def exercise(index):
            start.wait()
            for n in range(500):
                if index == 0:
                    manager.set_state((BotStates.IDLE, BotStates.SPEAKING)[n % 2])
                elif index == 1:
                    manager.set_expression(FaceExpressions.VALID[n % len(FaceExpressions.VALID)])
                elif index == 2:
                    manager.set_mouth_openness((n % 15 - 2) / 10)
                else:
                    state, expression, opening = manager.face_snapshot()
                    self.assertIn(state, (BotStates.IDLE, BotStates.SPEAKING))
                    self.assertIn(expression, FaceExpressions.VALID)
                    self.assertTrue(0 <= opening <= 1)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(exercise, range(4)))

    def test_concurrent_writers_report_one_change_per_transition(self):
        manager = StateManager(BotStates.IDLE)
        workers = 8
        start = threading.Barrier(workers, timeout=5)

        def transition(target):
            start.wait()
            changed = manager.set_state(target)
            return changed, manager.current_state

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for target in (BotStates.LISTENING, BotStates.THINKING, BotStates.IDLE):
                results = list(pool.map(transition, [target] * workers))
                self.assertEqual(sum(changed for changed, _ in results), 1)
                self.assertEqual({state for _, state in results}, {target})


class GUIStateTests(unittest.TestCase):
    def setUp(self):
        self.bot = bot = BotGUI.__new__(BotGUI)
        bot.state_manager = StateManager(BotStates.IDLE)
        bot.face_engine = None
        bot.current_frame_index = 3
        bot.exiting = False
        bot.turn_timing = Mock()
        bot.master = Mock()
        bot.status_var = Mock()
        bot.stop_music_button = Mock()
        bot.overlay_label = Mock()

    def run_callback(self):
        delay, callback = self.bot.master.after.call_args.args
        self.assertEqual(delay, 0)
        callback()

    def test_worker_request_only_changes_state_when_tk_applies_it(self):
        bot = self.bot
        with ThreadPoolExecutor(max_workers=1) as worker:
            worker.submit(bot.set_state, BotStates.LISTENING, "Listening").result(timeout=2)
        self.assertEqual(bot.current_state, BotStates.IDLE)
        self.assertEqual(bot.current_frame_index, 3)
        bot.status_var.set.assert_not_called()
        self.run_callback()
        self.assertEqual(bot.current_state, BotStates.LISTENING)
        self.assertEqual(bot.current_frame_index, 0)
        bot.status_var.set.assert_called_once_with("Listening")

    @patch("agent.random.randint", return_value=2)
    def test_animation_frame_selection_and_delays(self, randint):
        bot = self.bot
        bot.background_label = Mock()
        for state, delay, frame in ((BotStates.SPEAKING, 50, 2),
                                    (BotStates.SINGING, 100, 1),
                                    (BotStates.IDLE, 500, 1)):
            with self.subTest(state=state):
                bot.animations = {state: ["first", "second", "third"]}
                bot.set_state(state)
                self.run_callback()
                bot.update_animation()
                bot.background_label.config.assert_called_with(image=bot.animations[state][frame])
                bot.master.after.assert_called_with(delay, bot.update_animation)
        randint.assert_called_once_with(1, 2)

    def test_status_only_change_logs_without_restarting_animation(self):
        bot = self.bot
        bot.status_var.get.return_value = "Ready"
        for message in ("Ready", "Waiting..."):
            bot.set_state(BotStates.IDLE, message)
            self.run_callback()
        self.assertEqual(bot.current_frame_index, 3)
        self.assertEqual(bot.status_var.set.call_args_list, [call("Ready"), call("Waiting...")])
        bot.turn_timing.mark.assert_called_once_with("state=idle", extra="Waiting...")

    def test_replaced_song_and_shutdown_drop_pending_transitions(self):
        bot = self.bot
        bot.music_playback = object()
        bot.set_state(BotStates.SINGING, "Playing music...", music=bot.music_playback)
        bot.music_playback = object()
        self.run_callback()
        self.assertEqual(bot.current_state, BotStates.IDLE)
        bot.stop_music_button.place.assert_not_called()

        bot.set_state(BotStates.THINKING, "Thinking...")
        bot.exiting = True
        self.run_callback()
        self.assertEqual(bot.current_state, BotStates.IDLE)
        bot.status_var.set.assert_not_called()
        bot.turn_timing.mark.assert_not_called()
