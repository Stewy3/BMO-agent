import threading
import unittest
from collections import deque
from unittest.mock import Mock, call

from agent import BotGUI, TranscriptUpdates


class TranscriptBatchTests(unittest.TestCase):
    def setUp(self):
        self.bot = bot = BotGUI.__new__(BotGUI)
        bot.exiting = False
        bot.transcript_updates = TranscriptUpdates()
        bot.master = Mock()
        bot.response_text = Mock()
        self.callbacks = deque()
        bot.master.after.side_effect = lambda delay, fn: self.callbacks.append((delay, fn))

    def drain_one(self):
        _, fn = self.callbacks.popleft()
        fn()

    def test_tokens_share_one_timer_and_preserve_headers_whitespace_and_end(self):
        bot = self.bot
        bot._stream_to_text("first")
        for token in (" ", "response", ".", "\n"):
            bot._stream_to_text(token)
        bot.append_to_text("YOU: Another?")
        bot.append_to_text("BOT: ", newline=False)
        bot._stream_to_text("Yes.")
        bot.append_to_text("")

        self.assertEqual(len(self.callbacks), 1)
        self.assertEqual(self.callbacks[0][0], 40)
        self.drain_one()
        bot.response_text.insert.assert_called_once_with("end", "first response.\nYOU: Another?\nBOT: Yes.\n")
        self.assertEqual(bot.response_text.config.call_args_list, [call(state="normal"), call(state="disabled")])
        bot.response_text.see.assert_called_once_with("end")
        self.assertFalse(bot.transcript_updates.scheduled)

    def test_large_backlog_yields_between_bounded_batches_without_losing_text(self):
        bot = self.bot
        text = "é" * 2047 + "こんにちは" + "z" * 5000
        bot._stream_to_text(text)
        bot.append_to_text("")
        while self.callbacks:
            self.assertEqual(len(self.callbacks), 1)
            self.drain_one()
        chunks = [c.args[1] for c in bot.response_text.insert.call_args_list]
        self.assertEqual("".join(chunks), text + "\n")
        self.assertTrue(all(0 < len(chunk) <= 2048 for chunk in chunks))

    def test_worker_can_enqueue_during_draw_without_creating_a_second_timer(self):
        bot = self.bot
        bot._stream_to_text("first")

        def append_during_insert(*args):
            worker = threading.Thread(target=bot._stream_to_text, args=(" next",), daemon=True)
            worker.start()
            worker.join(timeout=1)
            self.assertFalse(worker.is_alive(), "The Tk insert must not hold the queue lock")
            self.assertFalse(self.callbacks)

        bot.response_text.insert.side_effect = append_during_insert
        self.drain_one()
        bot.response_text.insert.side_effect = None
        self.assertEqual(len(self.callbacks), 1)
        self.drain_one()
        self.assertEqual(bot.response_text.insert.call_args_list, [call("end", "first"), call("end", " next")])

    def test_shutdown_discards_pending_draw_and_does_not_schedule_another(self):
        self.bot._stream_to_text("pending")
        self.bot.exiting = True
        self.bot._stream_to_text("late")
        self.drain_one()
        self.bot.response_text.insert.assert_not_called()
        self.assertFalse(self.callbacks)
        self.assertFalse(self.bot.transcript_updates.pending)
