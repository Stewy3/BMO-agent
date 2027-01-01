import subprocess
import threading
import unittest
from unittest.mock import Mock, patch

from agent import BotGUI, BotStates, TEXT_MODEL, VISION_MODEL, has_camera_intent


def stream(*chunks):
    return iter({"message": {"content": chunk}} for chunk in chunks)


class CameraRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.bot = bot = BotGUI.__new__(BotGUI)
        bot.turn_id = 0
        bot.begin_turn("FOLLOW_UP", None)
        bot.interrupted = threading.Event()
        bot.exiting = False
        bot.thinking_sound_active = threading.Event()
        bot._run_thinking_sound_loop = Mock()
        bot.permanent_memory = [{"role": "system", "content": "Normal tool instructions"}]
        bot.session_memory = []
        bot.set_state = Mock()
        bot.append_to_text = Mock()
        bot._stream_to_text = Mock()
        bot.queue_tts = Mock()
        bot.wait_for_tts = Mock()
        bot.playback_ok = True
        self.chat = self.enterContext(patch("agent.ollama.chat"))
        self.camera = self.enterContext(patch("agent.subprocess.run", side_effect=FileNotFoundError()))

    def test_camera_intent_requires_a_direct_physical_request(self):
        for phrase in ("Take a picture.", "What do you see?", "Can you look at my desk?",
                       "What's in front of you?", "Can you see what I'm holding?",
                       "BMO, please take a photo of me!", "Look around.", "Capture an image."):
            with self.subTest(phrase=phrase):
                self.assertTrue(has_camera_intent(phrase))
        for phrase in ("I want to travel through the forest.", "Imagine we're in a castle.",
                       "What would a dragon look like?", "Tell me about the mountains.",
                       "Don't take a picture.", "Imagine you look around.",
                       "What do you see in your dreams?", "Can you see what I mean?"):
            with self.subTest(phrase=phrase):
                self.assertFalse(has_camera_intent(phrase))

    def test_forest_reply_retries_once_without_dispatch_and_preserves_context(self):
        bot = self.bot
        text = "I want to travel through the forest."
        question = {"role": "assistant", "content": "Where would you like to go?"}
        bot.session_memory = [question]
        bot.execute_action_and_get_result = Mock()
        self.chat.side_effect = [
            stream('{"action":"capture_image","value":"take a photo"}'),
            stream("<think>hidden</think>Let's go! ", "What should we bring?"),
        ]
        with self.assertLogs("bmo") as logs:
            self.assertTrue(bot.chat_and_respond(text))
        bot.execute_action_and_get_result.assert_not_called()
        self.camera.assert_not_called()
        self.assertEqual(self.chat.call_count, 2)
        retry = self.chat.call_args.kwargs
        self.assertEqual(retry["model"], TEXT_MODEL)
        self.assertTrue(retry["stream"])
        self.assertIn("Do not use tools", retry["messages"][0]["content"])
        self.assertEqual(retry["messages"][1:], [question, {"role": "user", "content": text}])
        self.assertEqual(bot.permanent_memory[0]["content"], "Normal tool instructions")
        self.assertEqual([c.args[0] for c in bot.queue_tts.call_args_list],
                         ["Let's go!", "What should we bring?"])
        self.assertEqual(bot.session_memory, [
            question, {"role": "user", "content": text},
            {"role": "assistant", "content": "Let's go! What should we bring?"},
        ])
        for marker in ("tool_intent_rejected", "tool_retry_start", "tool_retry_done"):
            self.assertEqual(sum(f"turn=1 {marker} " in line for line in logs.output), 1)

    def test_aliases_and_repeated_or_changed_tool_on_retry_never_execute(self):
        bot = self.bot
        bot.execute_action_and_get_result = Mock()
        for alias, second in (("look", "capture_image"), (" SEE ", "play_music")):
            with self.subTest(alias=alias):
                self.chat.reset_mock()
                bot.queue_tts.reset_mock()
                self.chat.side_effect = [
                    stream('{"action":"' + alias + '"}'),
                    stream('{"act', 'ion":"' + second + '"}'),
                ]
                self.assertTrue(bot.chat_and_respond("Imagine we're in a castle."))
                self.assertEqual(self.chat.call_count, 2)
                bot.execute_action_and_get_result.assert_not_called()
                self.camera.assert_not_called()
                bot.queue_tts.assert_called_once()
                self.assertIn("tell me", bot.queue_tts.call_args.args[0])

    def test_negated_fast_phrase_cannot_trigger_capture(self):
        self.chat.return_value = stream("Okay!")
        self.assertTrue(self.bot.chat_and_respond("Please don't take a picture."))
        self.camera.assert_not_called()
        self.chat.assert_called_once()

    def test_cancelled_retry_does_not_speak_fallback_or_save_history(self):
        def interrupted():
            self.bot.interrupted.set()
            yield {"message": {"content": "Late reply!"}}

        self.chat.side_effect = [stream('{"action":"capture_image"}'), interrupted()]
        with self.assertLogs("bmo") as logs:
            self.assertFalse(self.bot.chat_and_respond("Tell me about the mountains."))
        self.assertTrue(any("tool_retry_done" in line for line in logs.output))
        self.camera.assert_not_called()
        self.bot.queue_tts.assert_not_called()
        self.assertFalse(self.bot.session_memory)

    def test_missing_camera_on_fast_path_speaks_without_ollama(self):
        bot = self.bot
        with self.assertLogs("bmo") as logs:
            self.assertTrue(bot.chat_and_respond("What do you see?"))
        self.camera.assert_called_once()
        self.chat.assert_not_called()
        self.assertEqual([c.args[0] for c in bot.set_state.call_args_list],
                         [BotStates.THINKING, BotStates.CAPTURING, BotStates.SPEAKING])
        for marker in ("camera_failed", "camera_fallback"):
            self.assertTrue(any(marker in line for line in logs.output))
        bot.queue_tts.assert_called_once()
        bot.wait_for_tts.assert_called_once()
        self.assertIn("camera", bot.queue_tts.call_args.args[0])
        self.assertEqual(len(bot.session_memory), 2)

    def test_subprocess_failure_on_model_path_no_vision_or_summary(self):
        self.camera.side_effect = subprocess.CalledProcessError(255, "rpicam-still")
        self.chat.return_value = stream('{"action":"look"}')
        self.assertTrue(self.bot.chat_and_respond("Can you look at my desk?"))
        self.camera.assert_called_once()
        self.chat.assert_called_once()
        self.bot.queue_tts.assert_called_once()

    def test_explicit_model_request_hands_off_to_vision_once(self):
        bot = self.bot
        bot.capture_image = Mock(return_value="photo.jpg")
        self.chat.side_effect = [stream('{"action":"see"}'), stream("A pencil!")]
        self.assertTrue(bot.chat_and_respond("Can you see what I'm holding?"))
        bot.capture_image.assert_called_once()
        self.assertEqual([c.kwargs["model"] for c in self.chat.call_args_list], [TEXT_MODEL, VISION_MODEL])
        self.assertEqual(self.chat.call_args.kwargs["keep_alive"], 0)
        self.assertEqual(self.chat.call_args.kwargs["messages"][0]["images"], ["photo.jpg"])
        bot.queue_tts.assert_called_once_with("A pencil!")
        self.assertEqual(len(bot.session_memory), 2)

    def test_vision_tool_response_cannot_recapture(self):
        self.bot.capture_image = Mock(return_value="photo.jpg")
        self.chat.return_value = stream('{"action":"capture_image"}')
        self.assertTrue(self.bot.chat_and_respond("Look around."))
        self.bot.capture_image.assert_called_once()
        self.chat.assert_called_once()
        self.bot.queue_tts.assert_called_once()
        self.assertNotIn("capture_image", self.bot.queue_tts.call_args.args[0])

    def test_cancel_or_shutdown_during_capture_never_speaks(self):
        bot = self.bot
        for cancel in (bot.interrupted.set, lambda: setattr(bot, "exiting", True)):
            bot.interrupted.clear()
            bot.capture_image = Mock(side_effect=cancel)
            self.assertFalse(bot.chat_and_respond("Take a picture"))
        bot.queue_tts.assert_not_called()
        self.chat.assert_not_called()
        self.assertFalse(bot.session_memory)
