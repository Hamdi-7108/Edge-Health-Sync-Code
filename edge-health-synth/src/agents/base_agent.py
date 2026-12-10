from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar


@dataclass(frozen=True)
class AgentRunResult:
    """Small structured result returned by lightweight agent facades when useful."""

    agent_name: str
    status: str
    outputs: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class BaseAgent:
    """Minimal shared contract for the local agent-assisted system layer."""

    name: ClassVar[str] = "base_agent"
    description: ClassVar[str] = "Lightweight local agent facade."

    def run(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(f"{self.__class__.__name__} must implement run().")

    def summarize(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "agent": self.__class__.__name__,
            "description": self.description,
        }
