import re

from skills.base_skill import ActionResult, BaseSkill


ACTION_PATTERNS = {

    "play_music": [
        r"\bplay (some )?music\b",
        r"\bplay (a )?(random )?song\b",
        r"\bput on (some )?music\b",
        r"\blet'?s listen to (some )?music\b",
    ],

    "get_time": [
        r"\bwhat time is it\b",
        r"\bwhat'?s the time\b",
        r"\bcurrent time\b",
        r"\btell me the time\b",
    ],

    "capture_image": [
        r"\btake (a )?(photo|picture)\b",
        r"\bcapture (a )?(photo|picture|image)\b",
        r"\bwhat do you see\b",
        r"\blook around\b",
    ]
}

DEFAULT_VALUES = {
    "play_music": "random",
    "get_time": "now",
    "capture_image": "environment"
}


class _PatternSkill(BaseSkill):
    action: str

    def can_handle(self, text: str) -> bool:
        return any(re.search(pattern, text) for pattern in ACTION_PATTERNS[self.action])

    def execute(self, text: str) -> ActionResult:
        return {"action": self.action, "value": DEFAULT_VALUES[self.action]}


class PlayMusicSkill(_PatternSkill):
    action = "play_music"


class GetTimeSkill(_PatternSkill):
    action = "get_time"


class CaptureImageSkill(_PatternSkill):
    action = "capture_image"


# First match wins, even if a lower-priority phrase appears earlier in the text.
SKILLS: tuple[BaseSkill, ...] = (
    PlayMusicSkill(),
    GetTimeSkill(),
    CaptureImageSkill(),
)


def detect_fast_action(text: str) -> ActionResult | None:
    text = text.lower().strip()
    for skill in SKILLS:
        if skill.can_handle(text):
            return skill.execute(text)
    return None