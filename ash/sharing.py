from __future__ import annotations

import json
from collections.abc import Collection
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from ash.kg import Snapshottable


def payload_bytes(payload) -> int:
    return len(json.dumps(payload, separators=(",", ":"), default=_plain))


def _plain(value):
    tolist = getattr(value, "tolist", None)
    if tolist is None:
        raise TypeError(f"cannot measure {type(value).__name__}")
    return tolist()


class SharingMode(StrEnum):
    none = "none"
    global_alignment = "global_alignment"
    text_notes = "text_notes"
    facts_text = "facts_text"
    facts_newest = "facts_newest"
    rag_baseline = "rag_baseline"


@dataclass
class SharingConfig:
    mode: SharingMode = SharingMode.global_alignment
    retrieve_k: int = 8
    writer: str = "llm"
    note_chars: int = 60
    query_self: bool = True


class Sharing(Protocol):

    def record(self, role: str, round_id: int, observation: dict,
               action: dict | None) -> None: ...

    def sync(self) -> dict: ...

    def recall(self, role: str, terms: Collection[str], k: int) -> str: ...

    def stores(self) -> dict[str, Snapshottable]: ...


class NoSharing:

    def record(self, role: str, round_id: int, observation: dict,
               action: dict | None) -> None:
        return None

    def sync(self) -> dict:
        return {"shared": 0, "upload": {}}

    def recall(self, role: str, terms: Collection[str], k: int) -> str:
        return ""

    def stores(self) -> dict[str, Snapshottable]:
        return {}
