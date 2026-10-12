from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from ash.kg import Snapshottable


class SharingMode(str, Enum):
    none = "none"
    global_alignment = "global_alignment"
    text_notes = "text_notes"


@dataclass
class SharingConfig:
    mode: SharingMode = SharingMode.global_alignment
    retrieve_k: int = 8


class Sharing(Protocol):

    def record(self, role: str, round_id: int, observation: dict,
               action: dict | None, outcome: float) -> None: ...

    def sync(self) -> dict: ...

    def recall(self, terms: Collection[str], k: int) -> str: ...

    def stores(self) -> dict[str, Snapshottable]: ...


class NoSharing:

    def record(self, role: str, round_id: int, observation: dict,
               action: dict | None, outcome: float) -> None:
        return None

    def sync(self) -> dict:
        return {"shared": 0}

    def recall(self, terms: Collection[str], k: int) -> str:
        return ""

    def stores(self) -> dict[str, Snapshottable]:
        return {}
