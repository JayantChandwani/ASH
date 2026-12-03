from __future__ import annotations

import json
from collections.abc import Collection
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from ash.kg import Snapshottable


def payload_bytes(payload) -> int:
    return len(json.dumps(payload, separators=(",", ":"), default=_plain))


def fit(items: Collection[str], budget: int) -> str:
    if budget <= 0:
        return ""
    kept: list[str] = []
    for item in items:
        if len("\n".join(kept + [item])) <= budget:
            kept.append(item)
            continue
        room = budget - (len("\n".join(kept)) + 1 if kept else 0)
        if room > 0:
            kept.append(item[:room])
        break
    return "\n".join(kept)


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
    mem0_style = "mem0_style"
    zep_style = "zep_style"


@dataclass
class SharingConfig:
    mode: SharingMode = SharingMode.global_alignment
    retrieve_k: int = 8
    writer: str = "llm"
    note_chars: int = 60
    budget_chars: int = 0
    query_self: bool = True


class Sharing(Protocol):

    def record(self, role: str, round_id: int, observation: dict,
               action: dict | None) -> None: ...

    def sync(self) -> dict: ...

    def recall_items(self, role: str, terms: Collection[str], k: int) -> list[str]: ...

    def recall(self, role: str, terms: Collection[str], k: int) -> str: ...

    def stores(self) -> dict[str, Snapshottable]: ...


class NoSharing:

    def record(self, role: str, round_id: int, observation: dict,
               action: dict | None) -> None:
        return None

    def sync(self) -> dict:
        return {"shared": 0, "upload": {}}

    def recall_items(self, role: str, terms: Collection[str], k: int) -> list[str]:
        return []

    def recall(self, role: str, terms: Collection[str], k: int) -> str:
        return "\n".join(self.recall_items(role, terms, k))

    def stores(self) -> dict[str, Snapshottable]:
        return {}


def demo():
    assert fit([], 500) == ""
    assert fit(["abc"], 0) == "", "budget 0 means no budget"
    assert fit(["abc", "def"], 7) == "abc\ndef", "whole items in order while they fit"
    assert fit(["abc", "def"], 6) == "abc\nde", "the first item that does not fit is cut"
    assert fit(["abc"], 100) == "abc", "a roomy budget changes nothing"
    assert len(fit(["x" * 50, "y" * 50, "z" * 50], 120)) == 120, "the budget is used exactly"
    for budget in (1, 5, 17, 60, 200):
        for items in ([], ["abc"], ["a" * 40, "b" * 40, "c" * 40]):
            assert len(fit(items, budget)) <= budget, (items, budget)
    assert SharingConfig().budget_chars == 0, "no budget unless asked"
    assert SharingConfig().retrieve_k == 8, "the existing defaults are untouched"

    from ash.runner import recall_for

    class Stub:
        def recall_items(self, role, terms, k):
            return ["a" * 40, "b" * 40, "c" * 40]

        def recall(self, role, terms, k):
            return "\n".join(self.recall_items(role, terms, k))

        def record(self, role, round_id, observation, action):
            return None

        def sync(self):
            return {}

        def stores(self):
            return {}

    stub = Stub()
    assert recall_for(stub, "r", [], 8, 0) == stub.recall("r", [], 8), \
        "budget 0 takes today's path and changes nothing"
    assert len(recall_for(stub, "r", [], 8, 500)) == len(stub.recall("r", [], 8)), \
        "a roomy budget shows every item"
    bounded = recall_for(stub, "r", [], 8, 50)
    assert len(bounded) <= 50, bounded
    assert bounded.startswith("a" * 40) and len(bounded) == 50, bounded

    class Barren:
        def recall_items(self, role, terms, k):
            return []

        def recall(self, role, terms, k):
            return ""

        def record(self, role, round_id, observation, action):
            return None

        def sync(self):
            return {}

        def stores(self):
            return {}

    assert recall_for(Barren(), "r", [], 8, 500) == "", "nothing ranked, nothing shown"
    print("sharing demo ok: one character budget for every arm, whole items in rank order, "
          "the overflowing item cut to what is left")


if __name__ == "__main__":
    demo()
