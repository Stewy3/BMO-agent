import json
import threading
import unittest
from unittest.mock import Mock, mock_open, patch

from agent import BotGUI, CURRENT_CONFIG, DEFAULT_CONFIG, SYSTEM_PROMPT, load_config


class ConversationTests(unittest.TestCase):
    def setUp(self):
        self.bot = bot = BotGUI.__new__(BotGUI)
        bot.exiting = False
        bot.permanent_memory = [{"role": "system", "content": SYSTEM_PROMPT}]
        bot.session_memory = []
        bot.interrupted = threading.Event()
        bot.playback_ok = True
        bot.wait_for_tts = Mock()

    @patch("agent.os.path.exists", return_value=True)
    def test_config_defaults_invalid_timeout_and_disable(self, exists):
        for value, expected in ((None, 6), (False, 6), (-1, 6), ("six", 6), (0, 0), (4.5, 4.5)):
            raw = json.dumps({"follow_up_timeout_sec": value, "system_prompt": None})
            with patch("builtins.open", mock_open(read_data=raw)):
                config = load_config()
            self.assertEqual(config["follow_up_timeout_sec"], expected)
            for key in ("system_prompt", "system_prompt_extras"):
                self.assertEqual(config[key], DEFAULT_CONFIG[key])
        with patch("builtins.open", mock_open(read_data="{}")):
            self.assertEqual(load_config()["follow_up_timeout_sec"], 6.0)

    @patch("agent.os.path.exists", return_value=True)
    def test_saved_prompt_is_refreshed_without_removing_messages(self, exists):
        messages = [{"role": "user", "content": "Let's go!"},
                    {"role": "assistant", "content": "Forest or ocean?"}]
        old = [{"role": "system", "content": "Old personality"}] + messages
        with patch("builtins.open", mock_open(read_data=json.dumps(old))) as file:
            history = self.bot.load_chat_history()
            file().write.assert_not_called()
        self.assertEqual(history[0], {"role": "system", "content": SYSTEM_PROMPT})
        self.assertIn(CURRENT_CONFIG["system_prompt_extras"], SYSTEM_PROMPT)
        self.assertIn('"action": "play_music"', SYSTEM_PROMPT)
        self.assertEqual(history[1:], messages)

    def test_bounded_history_keeps_complete_recent_pairs_and_system_message(self):
        bot = self.bot
        for i in range(8):
            bot._finish_reply(f"Question {i}", f"Answer {i}")
        self.assertEqual(len(bot.session_memory), 10)
        self.assertEqual(bot._history()[1], {"role": "user", "content": "Question 3"})
        self.assertEqual(bot._history()[-1], {"role": "assistant", "content": "Answer 7"})
        with patch("builtins.open", mock_open()) as file:
            bot.save_chat_history()
            saved = json.loads("".join(c.args[0] for c in file().write.call_args_list))
        self.assertEqual(saved, bot._history())
        self.assertEqual(saved[0]["role"], "system")

    @patch("agent.ollama.chat")
    def test_follow_up_receives_previous_request_and_question_once(self, chat):
        bot = self.bot
        bot.thinking_sound_active = threading.Event()
        bot._run_thinking_sound_loop = Mock()
        bot.set_state = bot.mark = bot.append_to_text = bot._stream_to_text = Mock()
        bot.queue_tts = Mock()
        bot.turn_timing = Mock()
        bot._finish_reply("Let's go somewhere", "Forest or ocean?")
        chat.return_value = iter([{"message": {"content": "Pack a compass!"}}])
        self.assertTrue(bot.chat_and_respond("Forest"))
        self.assertEqual(chat.call_args.kwargs["messages"][1:], [
            {"role": "user", "content": "Let's go somewhere"},
            {"role": "assistant", "content": "Forest or ocean?"},
            {"role": "user", "content": "Forest"},
        ])
