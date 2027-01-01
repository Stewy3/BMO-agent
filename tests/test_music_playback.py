import queue
import tempfile
import threading
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import sounddevice as sd

from agent import BotGUI, BotStates, TimingTrace
from core.state import StateManager


class MusicPlaybackTests(unittest.TestCase):
    def setUp(self):
        self.bot = bot = BotGUI.__new__(BotGUI)
        bot.exiting = False
        bot.state_manager = StateManager(BotStates.IDLE)
        bot.idle_timing = TimingTrace(0)
        bot.turn_timing = TimingTrace(1)
        bot.music_lock = threading.Lock()
        bot.music_playback = None
        bot.thinking_audio_lock = threading.Lock()
        bot.thinking_sound_active = threading.Event()
        bot.interrupted = threading.Event()
        bot.tts_condition = threading.Condition()
        bot.tts_queue = []
        bot.tts_active = threading.Event()
        bot.recording_active = threading.Event()
        bot.ptt_event = threading.Event()
        bot.current_audio_process = None
        bot.permanent_memory = []
        bot.session_memory = []
        bot.save_chat_history = Mock()
        bot.stop_music_button = Mock()
        bot.response_text = Mock()
        bot.status_label = Mock()
        bot.exit_button = Mock()
        bot.overlay_label = Mock()
        bot.status_var = Mock()
        bot.master = Mock()

        self.ui = queue.Queue()
        bot.master.after.side_effect = lambda _delay, fn, *args: self.ui.put((fn, args))

        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.song = Path(directory) / "song.wav"
        self.audio = np.array([[10, 20], [30, 40], [50, 60]], dtype="<i2")
        with wave.open(str(self.song), "wb") as wav:
            wav.setparams((2, 2, 8000, 0, "NONE", "not compressed"))
            wav.writeframes(self.audio.tobytes())
        bot.get_random_sound = Mock(side_effect=lambda path: str(self.song) if "music" in path else None)

        self.sound = self.enterContext(patch("agent.sd", wraps=sd))
        self.sound.CallbackStop = sd.CallbackStop
        self.sound.PortAudioError = sd.PortAudioError
        self.sound.stop = Mock()
        self.sound.check_output_settings = Mock()
        self.sound.OutputStream = Mock(side_effect=self.open_stream)
        self.ollama = self.enterContext(patch("agent.ollama"))
        self.started = threading.Event()
        self.streams = []
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(self.executor.shutdown)
        self.addCleanup(lambda: self.streams and setattr(self.streams[-1], "active", False))

    def open_stream(self, **kwargs):
        stream = Mock(active=False, callback=kwargs["callback"])
        self.streams.append(stream)

        def start():
            stream.active = True
            self.started.set()

        stream.start.side_effect = start
        return stream

    def drain_ui(self):
        while not self.ui.empty():
            fn, args = self.ui.get_nowait()
            fn(*args)

    def start_song(self, text=None):
        self.started.clear()
        if text is None:
            future = self.executor.submit(self.bot.execute_action_and_get_result, {"action": "play_music"})
        else:
            future = self.executor.submit(self.bot.chat_and_respond, text)
        self.assertTrue(self.started.wait(timeout=2), "music stream did not start")
        self.drain_ui()
        self.assertEqual(self.bot.current_state, BotStates.SINGING)
        return future, self.streams[-1]

    def test_hidden_hud_button_stops_and_next_turn_is_not_skipped(self):
        bot = self.bot
        with self.assertLogs("bmo", "INFO") as logs:
            future, stream = self.start_song("Play some music")
            bot.set_hud_visible(False)
            bot.response_text.place_forget.assert_called_once()
            bot.stop_music_button.place.assert_called_once()
            bot.stop_music_button.place_forget.reset_mock()
            command = bot.stop_music_button.configure.call_args.kwargs["command"]
            command()
            bot.handle_speaking_interrupt()  # Duplicate; must not set the generic interrupt.
            future.result(timeout=2)
            self.drain_ui()

        self.ollama.chat.assert_not_called()
        stream.abort.assert_called_once()
        stream.close.assert_called_once()
        self.assertEqual(bot.current_state, BotStates.IDLE)
        bot.stop_music_button.place_forget.assert_called()
        self.assertFalse(bot.interrupted.is_set())
        stop = [line for line in logs.output if "music_stop_requested" in line]
        self.assertEqual(len(stop), 1)
        self.assertIn("turn=1 music_stop_requested", stop[0])
        self.assertIn("source=button", stop[0])
        self.assertTrue(any("turn=1 music_done" in line and "reason=stopped" in line for line in logs.output))

        bot.record_voice_adaptive = Mock(return_value="input.wav")
        bot.transcribe_audio = Mock(return_value="What time is it?")
        # Exercise the next wake turn without waiting for a real Tk redraw.
        bot.update_voice_transcript = Mock(return_value=True)
        with patch.object(bot, "chat_and_respond") as chat:
            bot.run_turn("WAKE")
            chat.assert_called_once_with("What time is it?", img_path=None)

    def test_space_stops_model_routed_song_and_stale_button_cannot_stop_next_song(self):
        self.ollama.chat.return_value = iter([
            {"message": {"content": '{"action": "play_music", "value": "random"}'}},
        ])
        with self.assertLogs("bmo", "INFO") as logs:
            future, stream = self.start_song("Can you sing?")
            old_command = self.bot.stop_music_button.configure.call_args.kwargs["command"]
            self.assertEqual(self.bot.handle_speaking_interrupt(), "break")
            future.result(timeout=2)
        self.assertTrue(any("music_stop_requested" in line and "source=space" in line for line in logs.output))
        stream.abort.assert_called_once()
        self.ollama.chat.assert_called_once()  # No tool summary or extra request after stopping.

        future, stream = self.start_song()
        old_command()
        self.assertFalse(self.bot.music_playback.cancelled.is_set())
        self.bot.handle_speaking_interrupt()
        self.assertEqual(future.result(timeout=2), "ACTION_COMPLETE_NO_TTS")
        stream.abort.assert_called_once()
        stream.close.assert_called_once()

    def test_natural_completion_preserves_stereo_and_drains_final_buffer(self):
        with self.assertLogs("bmo", "INFO") as logs:
            future, stream = self.start_song()
            first = np.empty((2, 2), dtype=np.int16)
            stream.callback(first, len(first), None, None)
            np.testing.assert_array_equal(first, self.audio[:2])
            last = np.empty((2, 2), dtype=np.int16)
            with self.assertRaises(sd.CallbackStop):
                stream.callback(last, len(last), None, None)
            np.testing.assert_array_equal(last, [[50, 60], [0, 0]])
            self.assertFalse(future.done())
            stream.active = False
            self.assertEqual(future.result(timeout=2), "ACTION_COMPLETE_NO_TTS")

        stream.abort.assert_not_called()
        stream.close.assert_called_once()
        self.drain_ui()
        self.assertEqual(self.bot.current_state, BotStates.IDLE)
        self.assertTrue(any("music_done" in line and "reason=finished" in line for line in logs.output))

    def test_stop_aborts_even_during_final_buffer_drain(self):
        future, stream = self.start_song()
        buffer = np.empty((len(self.audio), 2), dtype=np.int16)
        with self.assertRaises(sd.CallbackStop):
            stream.callback(buffer, len(buffer), None, None)
        # PortAudio is still active until the submitted audio is played.
        self.bot.handle_speaking_interrupt()
        self.assertEqual(future.result(timeout=2), "ACTION_COMPLETE_NO_TTS")
        stream.abort.assert_called_once()
        stream.close.assert_called_once()

    def test_rate_fallback_and_shutdown_abort_and_close(self):
        self.sound.check_output_settings.side_effect = sd.PortAudioError("unsupported rate")
        self.sound.query_devices = Mock(return_value={"default_samplerate": 16000})
        with self.assertLogs("bmo", "INFO") as logs:
            future, stream = self.start_song()
            self.bot.safe_exit()
            self.assertEqual(future.result(timeout=2), "ACTION_COMPLETE_NO_TTS")
        self.assertEqual(self.sound.OutputStream.call_args.kwargs["samplerate"], 16000)
        self.assertEqual(self.sound.OutputStream.call_args.kwargs["channels"], 2)
        stream.abort.assert_called_once()
        stream.close.assert_called_once()
        self.bot.stop_music_button.place_forget.assert_called()
        self.bot.master.quit.assert_called_once()
        self.assertTrue(any("music_stop_requested" in line and "source=shutdown" in line for line in logs.output))

    def test_stream_start_failure_closes_and_returns_to_idle(self):
        stream = Mock()
        stream.start.side_effect = sd.PortAudioError("bad output device")
        self.sound.OutputStream.side_effect = None
        self.sound.OutputStream.return_value = stream
        with self.assertLogs("bmo", "INFO") as logs:
            self.assertEqual(self.bot.execute_action_and_get_result({"action": "play_music"}), "ACTION_COMPLETE_NO_TTS")
        stream.close.assert_called_once()
        self.drain_ui()
        self.bot.stop_music_button.place.assert_not_called()
        self.assertIsNone(self.bot.music_playback)
        self.assertEqual(self.bot.current_state, BotStates.IDLE)
        self.assertTrue(any("music_done" in line and "reason=error" in line for line in logs.output))

    def test_space_still_interrupts_tts(self):
        bot = self.bot
        bot.state_manager.set_state(BotStates.SPEAKING)
        bot.tts_queue.append(("Hi!", bot.timing))
        bot.current_audio_process = Mock()

        bot.handle_speaking_interrupt()

        bot.current_audio_process.terminate.assert_called_once()
        self.assertTrue(bot.interrupted.is_set())
        self.assertFalse(bot.tts_queue)
