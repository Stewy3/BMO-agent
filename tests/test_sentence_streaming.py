import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

from agent import BotGUI, BotStates, SentenceBuffer, VisibleText
from core.state import StateManager


class SentenceTests(unittest.TestCase):
    def test_partial_multiple_and_final_unpunctuated_sentences(self):
        buf = SentenceBuffer()
        self.assertEqual(buf.feed("BMO thinks"), [])
        self.assertEqual(buf.feed(" that's exciting! What"), ["BMO thinks that's exciting!"])
        self.assertEqual(buf.feed(" next? Let's go.\nMore"), ["What next?", "Let's go."])
        self.assertEqual(buf.flush(), ["More"])
        self.assertEqual(buf.flush(), [])

    def test_numbers_titles_and_punctuation_across_tokens(self):
        buf = SentenceBuffer()
        self.assertEqual(buf.feed("Dr."), [])
        self.assertEqual(buf.feed(" Robot counted 3."), [])
        self.assertEqual(buf.feed("14 pies! Really?!\n"), ["Dr. Robot counted 3.14 pies!", "Really?!"])
        self.assertEqual(buf.feed("   ...\n"), [])
        self.assertEqual(buf.flush(), [])

    def test_think_tags_split_at_every_character(self):
        text = "Hi!<think>private. Why?</think> Hello.<think>not finished"
        visible = VisibleText()
        self.assertEqual("".join(visible.feed(c) for c in text), "Hi! Hello.")


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.bot = bot = BotGUI.__new__(BotGUI)
        bot.turn_id = 0
        bot.begin_turn("WAKE", None)
        bot.exiting = False
        bot.interrupted = threading.Event()
        bot.thinking_sound_active = threading.Event()
        bot._run_thinking_sound_loop = Mock()
        bot.set_state = Mock()
        bot.append_to_text = Mock()
        bot._stream_to_text = Mock()
        bot.permanent_memory = []
        bot.session_memory = []
        bot.tts_condition = threading.Condition()
        bot.tts_queue = []
        bot.tts_active = threading.Event()
        bot.speak = Mock(return_value=True)
        self.chat = self.enterContext(patch("agent.ollama.chat"))
        self.worker = threading.Thread(target=bot._tts_worker, daemon=True)
        self.worker.start()
        self.addCleanup(self.stop_worker)

    def stop_worker(self):
        with self.bot.tts_condition:
            self.bot.exiting = True
            self.bot.tts_condition.notify_all()
        self.worker.join(2)
        self.assertFalse(self.worker.is_alive())

    def test_piper_starts_during_generation_and_follow_up_waits_for_drain(self):
        bot = self.bot
        speaking, release, generating = threading.Event(), threading.Event(), threading.Event()

        def speak(sentence, timing):
            speaking.set()
            return release.wait(3)

        def chunks():
            yield {"message": {"thinking": "hidden", "content": ""}}
            yield {"message": {"content": "<thi"}}
            yield {"message": {"content": "nk>secret sentence!</think>"}}
            self.assertFalse(any(c.args[0] == BotStates.SPEAKING for c in bot.set_state.call_args_list))
            yield {"message": {"content": "Hi! Next"}}
            self.assertTrue(speaking.wait(2))
            generating.set()
            yield {"message": {"content": " one."}}

        bot.speak.side_effect = speak
        self.chat.return_value = chunks()
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(bot.chat_and_respond, "Hello")
            try:
                self.assertTrue(generating.wait(2))
                self.assertFalse(result.done())
                self.assertFalse(bot.session_memory)
                bot.speak.assert_called_once_with("Hi!", bot.timing)
            finally:
                release.set()
            self.assertTrue(result.result(timeout=2))
        self.assertEqual([c.args[0] for c in bot.speak.call_args_list], ["Hi!", "Next one."])
        self.assertEqual(bot.session_memory[-1]["content"], "Hi! Next one.")
        self.assertEqual(self.chat.call_args.kwargs["keep_alive"], -1)

    def test_no_speech_or_memory_for_interrupted_tail_or_reasoning(self):
        def stream():
            yield {"message": {"content": "Unfinished"}}
            self.bot.interrupted.set()

        self.chat.return_value = stream()
        self.assertFalse(self.bot.chat_and_respond("Hello"))
        self.bot.interrupted.clear()
        self.chat.return_value = iter([{"message": {"thinking": "private"}}])
        self.assertFalse(self.bot.chat_and_respond("Hello"))
        self.bot.speak.assert_not_called()
        self.assertFalse(self.bot.session_memory)

    def test_space_during_blocked_ollama_read_discards_late_reply(self):
        bot = self.bot
        bot.state_manager = StateManager(BotStates.THINKING)
        bot.music_lock = threading.Lock()
        bot.music_playback = bot.current_audio_process = None
        bot.recording_active = threading.Event()
        bot.ptt_event = threading.Event()
        blocked, release, finished = threading.Event(), threading.Event(), threading.Event()

        def slow_stream():
            blocked.set()
            release.wait(3)
            try:
                yield {"message": {"content": "Too late!"}}
            finally:
                finished.set()

        self.chat.return_value = slow_stream()
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(bot.chat_and_respond, "First question")
            try:
                self.assertTrue(blocked.wait(2))
                bot.handle_speaking_interrupt()
                self.assertFalse(result.result(timeout=1))
                bot.interrupted.clear()
                bot.begin_turn("WAKE", None)
                self.chat.return_value = iter([{"message": {"content": "New answer."}}])
                self.assertTrue(bot.chat_and_respond("Second question"))
            finally:
                release.set()
        self.assertTrue(finished.wait(2))
        bot.speak.assert_called_once_with("New answer.", bot.timing)
        self.assertEqual(len(bot.session_memory), 2)

    def test_split_tool_json_uses_summary_never_speaks_json_or_reasoning(self):
        self.chat.side_effect = [
            iter({"message": {"content": chunk}} for chunk in ('{', '"act', 'ion":"get_time"}')),
            {"message": {"content": "<think>Do not say this!</think>Time for fun."}},
        ]
        self.assertTrue(self.bot.chat_and_respond("How late is it?"))
        self.bot.speak.assert_called_once_with("Time for fun.", self.bot.timing)

    def test_failed_first_utterance_does_not_open_window_or_save_incomplete_reply(self):
        self.bot.speak.side_effect = [False, True]
        self.chat.return_value = iter([{"message": {"content": "First. Second."}}])
        self.assertFalse(self.bot.chat_and_respond("Hello"))
        self.assertEqual(self.bot.speak.call_count, 2)
        self.assertFalse(self.bot.session_memory)

    def test_fast_action_and_vision_return_one_completed_reply_each(self):
        bot = self.bot
        self.assertTrue(bot.chat_and_respond("What time is it?"))
        self.chat.assert_not_called()
        bot.begin_turn("FOLLOW_UP", None)
        bot.capture_image = Mock(return_value="photo.jpg")
        self.chat.return_value = iter([{"message": {"content": "A desk"}}])
        self.assertTrue(bot.chat_and_respond("Look around"))
        self.chat.assert_called_once()
        self.assertEqual(self.chat.call_args.kwargs["keep_alive"], 0)
        self.assertEqual(len(bot.session_memory), 4)
        self.assertEqual(bot.session_memory[-2:], [
            {"role": "user", "content": "Look around"}, {"role": "assistant", "content": "A desk"},
        ])

    def test_space_during_camera_fallback_prevents_follow_up_and_memory(self):
        bot = self.bot
        bot.capture_image = Mock(return_value=None)
        bot.state_manager = StateManager(BotStates.SPEAKING)
        bot.music_lock = threading.Lock()
        bot.music_playback = None
        bot.current_audio_process = Mock()
        bot.recording_active = threading.Event()
        bot.ptt_event = threading.Event()
        speaking = threading.Event()

        def speak(sentence, timing):
            speaking.set()
            return not bot.interrupted.wait(3)

        bot.speak.side_effect = speak
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(bot.chat_and_respond, "Take a photo.")
            self.assertTrue(speaking.wait(2))
            self.assertFalse(result.done())
            bot.handle_speaking_interrupt()
            self.assertFalse(result.result(timeout=2))
        bot.current_audio_process.terminate.assert_called_once()
        bot.speak.assert_called_once()
        self.assertIn("camera", bot.speak.call_args.args[0])
        self.assertFalse(bot.session_memory)
        self.chat.assert_not_called()
