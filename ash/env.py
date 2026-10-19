from __future__ import annotations

from typing import Any, Protocol


class Env(Protocol):
    rounds: int
    local_epochs: int
    roles: tuple[str, ...]
    prompts: dict[str, str]
    used: dict[str, int]
    rejected: int

    def observe(self, agent: str) -> dict: ...

    def action_schema(self, agent: str) -> dict: ...

    def act(self, agent: str, action: Any) -> bool: ...

    def score(self) -> float: ...

    def breakdown(self) -> dict: ...
