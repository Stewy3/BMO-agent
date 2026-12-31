import io
import re
import subprocess
import threading
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from agent import BotGUI, BotStates, TimingTrace, VISION_MODEL
from core.state import StateManager


class TimingTests(unittest.TestCase):
    def make_bot(self):
        bot = BotGUI.__new__(BotGUI)
        bot.turn_id = 0
        bot.turn_timing = None
        bot.idle_timing = TimingTrace(0)
        bot.state_manager = StateManager(BotStates.THINKING)
        bot.session_memory = []
        bot.permanent_memory = []
        bot.interrupted = threading.Event()
        bot.thinking_sound_active = threading.Event()
        bot.tts_active = threading.Event()
        bot.tts_queue = []
        bot.tts_queue_lock = threading.Lock()
        bot.current_audio_process = None
        bot.set_state = Mock()
        bot.append_to_text = Mock()
        bot._stream_to_text = Mock()
        bot.wait_for_tts = Mock()
        return bot

    def markers(self, logs, turn_id=1):
        pattern = rf"\[TIME\] turn={turn_id} (\S+) "
        return [match[1] for line in logs.output if (match := re.search(pattern, line))]

    def test_elapsed_uses_trigger_and_delta_uses_previous_marker(self):
        trace = TimingTrace(turn_id=4, started_at=10)
        with patch("agent.time.perf_counter", side_effect=[10.02, 10.77]), self.assertLogs("bmo") as logs:
            trace.mark("trigger")
            trace.mark("record_opened")
        self.assertIn("turn=4 trigger +0.020s dt=0.020s", logs.output[0])
        self.assertIn("turn=4 record_opened +0.770s dt=0.750s", logs.output[1])

    @patch("agent.time.sleep")
    @patch("agent.choose_input_samplerate", return_value=16000)
    @patch("agent.sd")
    def test_adaptive_silence_detection_does_not_log_in_audio_callback(self, sd, _rate, _sleep):
        bot = self.make_bot()
        bot.save_audio_buffer = Mock(return_value="input.wav")
        silence = np.zeros((800, 1), dtype=np.float32)

        with self.assertLogs("bmo") as logs:
            def deliver_chunk(_ms):
                callback = sd.InputStream.call_args.kwargs["callback"]
                log_count = len(logs.records)
                callback(silence, len(silence), None, None)
                self.assertEqual(len(logs.records), log_count)

            sd.sleep.side_effect = deliver_chunk
            bot.begin_turn("WAKE", 10)
            self.assertEqual(bot.record_voice_adaptive(), "input.wav")

        self.assertEqual(self.markers(logs)[-2:], ["record_opened", "record_closed"])
        self.assertIn("stop=silence close_after_detection=", logs.output[-1])

    @patch("agent.threading.Thread")
    @patch("agent.subprocess.run")
    @patch("agent.ollama.chat")
    def test_whisper_to_fast_action_without_llm(self, chat, run, _thread):
        bot = self.make_bot()
        bot.record_voice_ptt = Mock(return_value="input.wav")
        run.return_value = subprocess.CompletedProcess([], 0, stdout="[00:00] What time is it?\n")
        with self.assertLogs("bmo") as logs:
            bot.begin_turn("PTT", 10)
            bot.run_turn("PTT")
        self.assertEqual(self.markers(logs), [
            "trigger", "whisper_start", "whisper_done", "fast_action",
            "action_start", "action_done", "tts_queued",
        ])
        self.assertIs(bot.tts_queue[0][1], bot.turn_timing)
        chat.assert_not_called()

    @patch("agent.threading.Thread")
    @patch("agent.ollama.chat")
    def test_camera_fast_action_routes_once_before_vision(self, chat, _thread):
        bot = self.make_bot()
        bot.capture_image = Mock(return_value="photo.jpg")
        chat.return_value = iter([{"message": {"content": "A desk!"}}])
        with self.assertLogs("bmo") as logs:
            bot.begin_turn("WAKE", 10)
            bot.chat_and_respond("What do you see?")
        self.assertEqual(self.markers(logs)[:5], [
            "trigger", "fast_action", "action_start", "action_done", "llm_start",
        ])
        bot.capture_image.assert_called_once_with()
        chat.assert_called_once()
        self.assertEqual(chat.call_args.kwargs["model"], VISION_MODEL)
        self.assertEqual(chat.call_args.kwargs["messages"], [
            {"role": "user", "content": "What do you see?", "images": ["photo.jpg"]},
        ])
        self.assertEqual([text for text, _ in bot.tts_queue], ["A desk!"])

    @patch("agent.threading.Thread")
    @patch("agent.ollama.chat")
    def test_stream_logs_first_content_once_and_queues_speech(self, chat, _thread):
        chat.return_value = iter([
            {"message": {"content": "", "thinking": "Reasoning"}},
            {"message": {"content": "", "thinking": " continues"}},
            {"message": {"content": "Hi!"}},
            {"message": {"content": " Hello."}},
        ])
        bot = self.make_bot()
        with self.assertLogs("bmo") as logs:
            bot.begin_turn("WAKE", 10)
            bot.chat_and_respond("Hello")
        self.assertEqual(self.markers(logs), [
            "trigger", "llm_start", "llm_first_reasoning", "llm_first_content",
            "tts_queued", "tts_queued", "llm_done",
        ])
        self.assertEqual([text for text, _ in bot.tts_queue], ["Hi!", "Hello."])

    @patch("agent.threading.Thread")
    @patch("agent.ollama.chat")
    def test_model_action_summary_has_separate_markers(self, chat, _thread):
        chat.side_effect = [
            iter([{"message": {"content": '{"action": "get_time", "value": "now"}'}}]),
            {"message": {"content": "It is time for adventure!"}},
        ]
        bot = self.make_bot()
        with self.assertLogs("bmo") as logs:
            bot.begin_turn("CLI", 10)
            bot.chat_and_respond("Do you know the hour?")
        self.assertEqual(self.markers(logs), [
            "trigger", "llm_start", "llm_first_content", "llm_done", "action_start",
            "action_done", "llm_summary_start", "llm_summary_done", "tts_queued",
        ])

    @patch("agent.time.sleep")
    @patch("agent.sd")
    @patch("agent.subprocess.Popen")
    def test_piper_markers_keep_original_turn_and_precede_first_write(self, popen, sd, sleep):
        class WorkerIdle(Exception):
            pass

        sleep.side_effect = [None, WorkerIdle()]
        process = popen.return_value
        process.stdin = io.BytesIO()
        process.stdout = io.BytesIO(b"\x01\x00" * 2048)
        stream = MagicMock()
        sd.RawOutputStream.return_value.__enter__.return_value = stream
        bot = self.make_bot()

        with self.assertLogs("bmo") as logs, self.assertRaises(WorkerIdle):
            def on_write(data):
                last_marker = logs.records[-1].getMessage()
                self.assertIn("turn=1 tts_audio_submit", last_marker)
                self.assertEqual(len(data), 4096)

            stream.write.side_effect = on_write
            bot.begin_turn("PTT", 10)
            bot.queue_tts("Hi!")
            # A queued or in-flight response must not be attributed to a later turn.
            bot.begin_turn("WAKE", 11)
            bot._tts_worker()

        self.assertEqual(self.markers(logs), [
            "trigger", "tts_queued", "tts_start", "tts_first_pcm", "tts_audio_submit", "tts_done",
        ])
        self.assertEqual(self.markers(logs, 2), ["trigger"])
        self.assertFalse(bot.tts_active.is_set())
        self.assertEqual(sd.RawOutputStream.call_args.kwargs["samplerate"], 22050)
