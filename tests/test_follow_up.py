import threading
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from agent import BotGUI, BotStates, CURRENT_CONFIG, TimingTrace, is_exit_phrase
from core.state import StateManager


class FollowUpTests(unittest.TestCase):
    def setUp(self):
        self.bot = bot = BotGUI.__new__(BotGUI)
        bot.exiting = False
        bot.master = Mock()
        bot.master.after.side_effect = lambda delay, fn, *args: fn(*args)
        bot.state_manager = StateManager(BotStates.SPEAKING)
        bot.status_var = Mock()
        bot.stop_music_button = Mock()
        bot.overlay_label = Mock()
        bot.set_hud_visible = Mock()
        bot.update_voice_transcript = Mock(return_value=True)
        bot.idle_timing = TimingTrace(0)
        bot.turn_id = 0
        bot.turn_timing = None
        bot.music_lock = threading.Lock()
        bot.music_playback = None
        bot.current_audio_process = None
        bot.tts_condition = threading.Condition()
        bot.tts_queue = []
        bot.tts_active = threading.Event()
        bot.recording_active = threading.Event()
        bot.ptt_event = threading.Event()
        bot.interrupted = threading.Event()
        bot.thinking_sound_active = threading.Event()
        bot.oww_model = Mock()
        bot.wake_vad = Mock()
        bot.wake_vad.predict.side_effect = lambda pcm, frame_size: float(pcm.mean() > 500)
        bot.save_audio_buffer = Mock(return_value="input.wav")
        bot.transcribe_audio = Mock(return_value="A forest one!")
        bot._play_ack = Mock()
        bot.chat_and_respond = Mock(return_value=True)
        self.enterContext(patch("agent.choose_input_samplerate", return_value=16000))
        self.sd = self.enterContext(patch("agent.sd"))
        self.mic = self.sd.InputStream.return_value
        self.mic.samplerate = 16000
        self.decoder = self.enterContext(patch("agent.LiveWhisper"))
        self.decoder.return_value.__enter__.return_value.advance.return_value = ""

    def test_exit_phrases_are_whole_utterances(self):
        for phrase in ("Thanks, BMO!", "thank you, Beemo", "That’s ALL.", "That's it!",
                       "bye", "Good bye.", "STOP!", "never mind", "Thanks B.M.O.",
                       "Thanks Beemo. I'm done talking.", "Thank you, BMO, that's all.",
                       "Okay, that's it for now.", "Thanks buddy, see you later.",
                       "Alright BMO, goodbye.", "Thanks for being here.",
                       "I'm finished", "I am done", "Talk to you later!",
                       "That's all for now", "OK, Bee-mo, I'm done."):
            with self.subTest(phrase=phrase):
                self.assertTrue(is_exit_phrase(phrase))
        for text in ("Thanks, but what about tomorrow?", "Stop the music.",
                     "What does goodbye mean?", "Don't stop", "",
                     "Thanks, but I have another question.", "I'm done with my homework.",
                     "Thanks BMO, can you tell me the time?", "I don't want to stop talking.",
                     "Okay BMO", "Thanks for being here, can you help me?"):
            with self.subTest(text=text):
                self.assertFalse(is_exit_phrase(text))

    def test_six_second_silence_renews_vad_not_mic_or_whisper(self):
        bot = self.bot
        self.mic.read.return_value = (np.zeros((480, 1), dtype=np.int16), False)
        with self.assertLogs("bmo") as logs:
            self.assertIsNone(bot.listen_for_follow_up(6))
        self.assertEqual(self.mic.read.call_count, 200)
        self.assertEqual(bot.wake_vad.reset_states.call_count, 2)
        self.sd.InputStream.assert_called_once()
        self.mic.close.assert_called_once()
        self.decoder.assert_not_called()
        bot._play_ack.assert_not_called()
        bot.transcribe_audio.assert_not_called()
        self.assertTrue(any("follow_up_timeout" in line for line in logs.output))

    def test_onset_in_final_frame_keeps_mic_and_completes_after_deadline(self):
        bot = self.bot
        silence = np.zeros((480, 1), dtype=np.int16)
        onset = np.full_like(silence, 1000)
        speech = np.full((800, 1), 2000, dtype=np.int16)
        self.mic.read.side_effect = (
            [(silence, False)] * 199 + [(onset, False)] * 3 +
            [(speech, False)] * 20 + [(np.zeros_like(speech), False)] * 17
        )
        source, started_at, wake_input = bot.listen_for_follow_up(6)
        self.addCleanup(wake_input[1].close)
        self.assertEqual(source, "FOLLOW_UP")
        self.assertEqual(bot.current_state, BotStates.FOLLOW_UP)
        self.mic.close.assert_not_called()
        bot.begin_turn(source, started_at)
        with self.assertLogs("bmo") as logs:
            self.assertTrue(bot.run_turn(source, wake_input))
        self.assertTrue(any("stop=silence detector=silero" in line for line in logs.output))
        self.sd.InputStream.assert_called_once()
        self.mic.close.assert_called_once()
        self.assertEqual(bot.wake_vad.reset_states.call_count, 2)
        chunks = bot.save_audio_buffer.call_args.args[0]
        self.assertEqual(len(chunks), 12 + 20 + 17)
        np.testing.assert_array_equal(chunks[9], onset / 32768)
        self.assertFalse(bot.save_audio_buffer.call_args.kwargs["acknowledge"])
        bot._play_ack.assert_called_once()
        bot.chat_and_respond.assert_called_once_with("A forest one!", img_path=None)
        bot.oww_model.predict.assert_not_called()

    def test_volume_fallback_and_exit_do_not_route_or_ack(self):
        bot = self.bot
        bot.wake_vad = None
        self.mic.read.side_effect = [(np.full((480, 1), 1200, np.int16), False)] + [
            (np.zeros((800, 1), np.int16), False)
        ] * 16
        bot.transcribe_audio.return_value = "Thanks, BMO!"
        source, started_at, wake_input = bot.listen_for_follow_up(2)
        self.addCleanup(wake_input[1].close)
        bot.begin_turn(source, started_at)
        self.assertFalse(bot.run_turn(source, wake_input))
        self.assertEqual(bot.current_state, BotStates.IDLE)
        bot._play_ack.assert_not_called()
        bot.chat_and_respond.assert_not_called()

    def test_exit_phrase_on_initial_wake_is_still_routed(self):
        bot = self.bot
        bot.record_voice_adaptive = Mock(return_value="input.wav")
        bot.transcribe_audio.return_value = "Thanks"
        bot.run_turn("WAKE")
        bot.chat_and_respond.assert_called_once_with("Thanks", img_path=None)

    def test_compound_exit_in_follow_up_skips_ack_speech_and_history(self):
        bot = self.bot
        bot.session_memory = [{"role": "assistant", "content": "Ready?"}]
        bot.record_voice_adaptive = Mock(return_value="input.wav")
        bot.transcribe_audio.return_value = "Thanks Beemo. I'm done talking."
        bot.begin_turn("FOLLOW_UP", None)
        with self.assertLogs("bmo") as logs:
            self.assertFalse(bot.run_turn("FOLLOW_UP"))
        self.assertTrue(any("turn=1 follow_up_exit" in line for line in logs.output))
        bot._play_ack.assert_not_called()
        bot.chat_and_respond.assert_not_called()
        self.assertFalse(bot.tts_queue)
        self.assertEqual(bot.session_memory, [{"role": "assistant", "content": "Ready?"}])
        self.assertEqual(bot.current_state, BotStates.IDLE)

    def test_space_closes_window_and_cancels_recording(self):
        bot = self.bot

        def interrupt(size):
            bot.handle_speaking_interrupt()
            return np.zeros((size, 1), np.int16), False

        self.mic.read.side_effect = interrupt
        self.assertIsNone(bot.listen_for_follow_up(6))
        self.mic.close.assert_called_once()
        self.assertEqual(bot.current_state, BotStates.IDLE)
        self.assertTrue(bot.interrupted.is_set())
        bot.interrupted.clear()
        bot.wake_vad = None
        self.mic.read.side_effect = None
        self.mic.read.return_value = (np.full((480, 1), 1000, np.int16), False)
        source, _, wake_input = bot.listen_for_follow_up(6)
        self.mic.read.side_effect = interrupt
        self.assertFalse(bot.run_turn(source, wake_input))
        self.assertEqual(self.mic.close.call_count, 2)
        bot.save_audio_buffer.assert_not_called()
        bot.chat_and_respond.assert_not_called()

    def test_disabled_or_failed_playback_cannot_open_mic(self):
        bot = self.bot
        for bot.playback_ok in (None, False):
            self.assertFalse(bot._finish_reply())
        bot.playback_ok = True
        with patch.dict(CURRENT_CONFIG, follow_up_timeout_sec=0):
            self.assertFalse(bot._finish_reply())
            self.assertIsNone(bot.listen_for_follow_up(0))
        self.sd.InputStream.assert_not_called()

    @patch("agent.threading.Thread")
    @patch("agent.load_silero")
    def test_worker_chains_follow_ups_then_accepts_next_trigger_after_space(self, load, thread):
        bot = self.bot
        bot.warm_up_logic = Mock()
        bot.listen_for_follow_up = Mock(side_effect=[
            ("FOLLOW_UP", 2, None), ("FOLLOW_UP", 3, None),
        ])
        bot.detect_wake_word_or_ptt = Mock(side_effect=[("WAKE", 1, None), ("WAKE", 4, None)])

        def respond(source, mic):
            if bot.turn_id == 3:
                bot.handle_speaking_interrupt()
            if bot.turn_id == 4:
                bot.exiting = True
            return True

        bot.run_turn = Mock(side_effect=respond)
        with self.assertLogs("bmo") as logs:
            bot.safe_main_execution()
        self.assertEqual(bot.run_turn.call_args_list, [
            call("WAKE", None), call("FOLLOW_UP", None), call("FOLLOW_UP", None), call("WAKE", None),
        ])
        self.assertFalse(bot.interrupted.is_set())
        self.assertEqual(sum("turn_end" in line for line in logs.output), 4)
        self.assertEqual(sum("source=FOLLOW_UP" in line for line in logs.output), 2)
