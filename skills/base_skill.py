"""Interface for fast actions. The agent remains responsible for side effects."""

from abc import ABC, abstractmethod
from typing import TypedDict


class ActionResult(TypedDict):
    action: str
    value: str


class BaseSkill(ABC):
    @abstractmethod
    def can_handle(self, text: str) -> bool:
        """Match the router's lowercased, stripped input."""

    @abstractmethod
    def execute(self, text: str) -> ActionResult:
        """Return an action request for the existing agent executor."""
