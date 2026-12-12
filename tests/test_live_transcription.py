import subprocess
import threading
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from queue import Queue
from unittest.mock import Mock, patch

import numpy as np

from agent import BotGUI, BotStates, TimingTrace
from speech_transcription import LiveWhisper, parse_whisper_output


class LiveWhisperTests(unittest.TestCase):
    def test_parser_keeps_every_segment_and_skips_blank_audio(self):
        output = (
            "[00:00:00.000 --> 00:00:02.000] What time is it?\n"
            "[00:00:02.000 --> 00:00:04.000] And will it rain?\n"
            "[00:00:04.000 --> 00:00:05.000] [BLANK_AUDIO]\n"
        )
        self.assertEqual(parse_whisper_output(output), "What time is it? And will it rain?")

    @patch("speech_transcription.ThreadPoolExecutor")
    def test_drafts_do_not_queue_and_require_new_speech(self, executor):
        first, second = Future(), Future()
        submit = executor.return_value.submit
        submit.side_effect = [first, second]

        with LiveWhisper(16000) as decoder:
            decoder.advance([], 1000, 1000)
            decoder.advance([], 14400, 0)
            submit.assert_not_called()
            decoder.advance(["first chunk"], 14400, 14400)
            decoder.advance(["first chunk", "more audio"], 48000, 48000)
            submit.assert_called_once()
            self.assertEqual(submit.call_args.args[1:], (("first chunk",), 14400))

            first.set_result("What time")
            self.assertEqual(
                decoder.advance(["first chunk", "more audio"], 48000, 48000), "What time",
            )
            self.assertEqual(submit.call_args.args[1:], (("first chunk", "more audio"), 48000))

            second.set_result("What time is it?")
            self.assertEqual(decoder.advance([], 64000, 48000), "What time is it?")
            self.assertEqual(submit.call_count, 2)

    @patch("speech_transcription.subprocess.Popen")
    def test_closing_live_decoder_cancels_the_in_flight_process(self, popen):
        started = threading.Event()
        killed = threading.Event()
        process = popen.return_value
        process.kill.side_effect = killed.set
        process.returncode = -9

        def communicate(*args, **kwargs):
            started.set()
            self.assertTrue(killed.wait(2), "Preview process was not cancelled")
            return b"", b""

        process.communicate.side_effect = communicate
        with LiveWhisper(16000) as decoder:
            decoder.advance([np.zeros((14400, 1), dtype=np.float32)], 14400, 14400)
            self.assertTrue(started.wait(2))
        process.kill.assert_called_once()
        self.assertTrue(decoder._future.done())


class TranscriptBox:
    """Enough of Tk Text to assert what is displayed and what stays editable."""

    def __init__(self):
        self.text = "BOT: Hello!\n"
        self.draft = ()
        self.state = "disabled"

    def tag_ranges(self, tag):
        return self.draft

    def config(self, state):
        self.state = state

    def delete(self, start, end):
        assert self.state == "normal"
        self.text = self.text[:start] + self.text[end:]
        self.draft = ()

    def insert(self, index, line, tags):
        assert self.state == "normal"
        start = len(self.text) if index == "end-1c" else index
        self.text = self.text[:start] + line + self.text[start:]
        if tags:
            self.draft = (start, start + len(line))

    def see(self, index):
        pass


class WakeTranscriptTests(unittest.TestCase):
    def make_bot(self):
        bot = BotGUI.__new__(BotGUI)
        bot.exiting = False
        bot.interrupted = threading.Event()
        bot.ptt_event = threading.Event()
        bot.turn_id = 0
        bot.turn_timing = None
        bot.idle_timing = TimingTrace(0)
        bot.master = Mock()
        bot.master.after.side_effect = lambda _ms, func, *args: func(*args)
        bot.master.after_idle.side_effect = lambda func: func()
        bot.response_text = TranscriptBox()
        bot.set_state = Mock()
        bot.set_hud_visible = Mock()
        bot.transcribe_audio = Mock(return_value="What time is it?")
        bot.chat_and_respond = Mock()
        return bot

    @patch("agent.LiveWhisper")
    @patch("agent.sd")
    @patch("agent.select.select", return_value=([], [], []))
    @patch("agent.choose_input_samplerate", return_value=44100)
    def test_wake_keeps_the_mic_and_shows_drafts_before_final_decode(self, _rate, _select, sd, live):
        bot = self.make_bot()
        bot.oww_model = Mock(prediction_buffer={"bmo": [0.9]})
        mic = sd.InputStream.return_value
        mic.samplerate = 44100
        wake_frame = np.full((3528, 1), 4000, dtype=np.int16)
        speech_frame = np.full((2205, 1), 1000, dtype=np.int16)
        silence = np.zeros_like(speech_frame)
        mic.read.side_effect = [(wake_frame, False)] + [(speech_frame, False)] * 40 + [(silence, False)] * 30

        decoder = live.return_value.__enter__.return_value
        drafts = {2205 * 18: "What", 2205 * 33: "What time"}
        decoder.advance.side_effect = lambda _chunks, frames, _voice: drafts.get(frames, "")

        def save(chunks, filename, rate):
            mic.close.assert_called_once()
            self.assertEqual(rate, 44100)
            self.assertEqual(len(chunks), 70)
            np.testing.assert_array_equal(chunks[0], speech_frame.astype(np.float32) / 32768)
            self.assertEqual(bot.response_text.text, "BOT: Hello!\nYOU: What time\n")
            bot.chat_and_respond.assert_not_called()
            return filename

        bot.save_audio_buffer = Mock(side_effect=save)
        source, started_at, mic_owner = bot.detect_wake_word_or_ptt()
        self.addCleanup(mic_owner[1].close)
        mic.close.assert_not_called()
        self.assertEqual(source, "WAKE")
        bot.begin_turn(source, started_at)
        bot.run_turn(source, mic_owner)

        sd.InputStream.assert_called_once()
        bot.set_hud_visible.assert_called_once_with(True)
        self.assertEqual(bot.response_text.text, "BOT: Hello!\nYOU: What time is it?\n")
        self.assertEqual(bot.response_text.state, "disabled")
        self.assertEqual(bot.response_text.draft, ())
        bot.chat_and_respond.assert_called_once_with("What time is it?", img_path=None)

    def test_router_waits_for_final_text_to_reach_tk_idle(self):
        bot = self.make_bot()
        bot.record_voice_adaptive = Mock(return_value="input.wav")
        redraw = Queue()
        bot.master.after_idle.side_effect = redraw.put

        finished_rendering = None
        with ThreadPoolExecutor(max_workers=1) as worker:
            turn = worker.submit(bot.run_turn, "WAKE")
            try:
                finished_rendering = redraw.get(timeout=2)
                self.assertEqual(bot.response_text.text, "BOT: Hello!\nYOU: What time is it?\n")
                bot.chat_and_respond.assert_not_called()
            finally:
                if finished_rendering is not None:
                    finished_rendering()
                else:
                    bot.exiting = True
            turn.result(timeout=2)
        bot.chat_and_respond.assert_called_once_with("What time is it?", img_path=None)

    def test_empty_final_clears_draft_and_never_routes_it(self):
        bot = self.make_bot()
        bot.update_voice_transcript("Reset memory")
        bot.record_voice_adaptive = Mock(return_value="input.wav")
        bot.transcribe_audio.return_value = ""
        bot.run_turn("WAKE")

        self.assertEqual(bot.response_text.text, "BOT: Hello!\n")
        bot.set_state.assert_called_with(BotStates.IDLE, "Transcription empty.")
        bot.chat_and_respond.assert_not_called()

    @patch("agent.LiveWhisper")
    def test_failed_preview_still_runs_final_transcription(self, live):
        bot = self.make_bot()
        mic = Mock(samplerate=16000)
        mic.read.side_effect = (
            [(np.full((800, 1), 1000, dtype=np.int16), False)] * 20
            + [(np.zeros((800, 1), dtype=np.int16), False)] * 30
        )
        decoder = live.return_value.__enter__.return_value
        decoder.advance.side_effect = subprocess.TimeoutExpired("whisper-cli", 5)
        bot.save_audio_buffer = Mock(return_value="input.wav")

        with ExitStack() as owner, self.assertLogs("bmo") as logs:
            owner.callback(mic.close)
            bot.run_turn("WAKE", (mic, owner))

        decoder.advance.assert_called_once()
        mic.close.assert_called_once()
        self.assertTrue(any("whisper_preview_failed" in entry for entry in logs.output))
        bot.transcribe_audio.assert_called_once_with("input.wav")
        bot.chat_and_respond.assert_called_once_with("What time is it?", img_path=None)
