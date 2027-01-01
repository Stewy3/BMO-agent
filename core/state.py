"""BMO's shared state, independent of the UI and audio workers."""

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


class StateManager:
    def __init__(self, initial_state: str = BotStates.WARMUP) -> None:
        self._lock = Lock()
        self._state = initial_state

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
