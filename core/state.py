"""BMO's shared state, independent of the UI and audio workers."""

import math
from threading import Lock


class BotStates:
    IDLE = "idle"
    FOLLOW_UP = "follow_up"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    SINGING = "singing"
    ERROR = "error"
    CAPTURING = "capturing"
    WARMUP = "warmup"


class FaceExpressions:
    AUTO = "auto"
    NEUTRAL = "neutral"
    HAPPY = "happy"
    CURIOUS = "curious"
    EXCITED = "excited"
    THOUGHTFUL = "thoughtful"
    WORRIED = "worried"
    SLEEPY = "sleepy"

    VALID = (AUTO, NEUTRAL, HAPPY, CURIOUS, EXCITED, THOUGHTFUL, WORRIED, SLEEPY)


class StateManager:
    def __init__(self, initial_state: str = BotStates.WARMUP) -> None:
        self._lock = Lock()
        self._state = initial_state
        self._expression = FaceExpressions.AUTO
        self._mouth_openness = 0.0

    @property
    def current_state(self) -> str:
        with self._lock:
            return self._state

    def set_state(self, state: str) -> bool:
        """Atomically apply the state and report whether it changed."""
        with self._lock:
            if self._state == state:
                return False
            self._state = state
            return True

    def is_state(self, state: str) -> bool:
        return self.current_state == state

    @property
    def mouth_openness(self) -> float:
        with self._lock:
            return self._mouth_openness

    def set_mouth_openness(self, value: float) -> None:
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            value = 0.0
        with self._lock:
            self._mouth_openness = min(1.0, max(0.0, float(value)))

    @property
    def expression(self) -> str:
        with self._lock:
            return self._expression

    def set_expression(self, expression: str) -> None:
        if not isinstance(expression, str) or expression not in FaceExpressions.VALID:
            expression = FaceExpressions.AUTO
        with self._lock:
            self._expression = expression

    def face_snapshot(self) -> tuple[str, str, float]:
        """Read one coherent frame's inputs without holding the lock while drawing."""
        with self._lock:
            return self._state, self._expression, self._mouth_openness
