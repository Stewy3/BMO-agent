import unittest
from unittest.mock import Mock, patch

import fast_actions
from fast_actions import detect_fast_action
from skills.base_skill import BaseSkill


class FastActionTests(unittest.TestCase):
    def test_existing_phrases_and_defaults(self):
        cases = (
            ("play_music", "random", (
                "play music", "play some music", "play a song", "play random song",
                "play a random song", "put on music", "put on some music",
                "let's listen to music", "lets listen to some music",
            )),
            ("get_time", "now", (
                "what time is it", "what's the time", "whats the time",
                "current time", "tell me the time",
            )),
            ("capture_image", "environment", (
                "take a photo", "take picture", "capture a photo", "capture picture",
                "capture image", "what do you see", "look around",
            )),
        )
        for action, value, phrases in cases:
            for phrase in phrases:
                with self.subTest(phrase=phrase):
                    result = detect_fast_action(f"  BMO, {phrase.upper()}!  ")
                    self.assertEqual(result, {"action": action, "value": value})

    def test_no_match_preserves_word_boundaries_and_spacing(self):
        for text in ("", "  ", "Hello", "search the web", "can you sing?",
                     "display music", "play  music", "look aroundish", "take a photograph"):
            with self.subTest(text=text):
                self.assertIsNone(detect_fast_action(text))

    def test_registry_order_takes_priority_over_phrase_position(self):
        self.assertEqual(
            detect_fast_action("Look around, tell me the time and play a song"),
            {"action": "play_music", "value": "random"},
        )
        self.assertEqual(
            detect_fast_action("Take a photo and tell me the time"),
            {"action": "get_time", "value": "now"},
        )

    def test_only_first_matching_plugin_executes_with_normalized_text(self):
        skipped, match, later = (Mock(spec=BaseSkill) for _ in range(3))
        skipped.can_handle.return_value = False
        match.can_handle.return_value = True
        match.execute.return_value = {"action": "get_time", "value": "now"}
        with patch.object(fast_actions, "SKILLS", (skipped, match, later)):
            self.assertEqual(detect_fast_action("  TeST  "), match.execute.return_value)
        skipped.execute.assert_not_called()
        match.can_handle.assert_called_once_with("test")
        match.execute.assert_called_once_with("test")
        later.can_handle.assert_not_called()
