"""Plumbing shared by the memory-baseline arms.

Mem0-style and Zep-style receive the same uploads, print facts the same way and count
tokens the same way, so that lives here instead of in either arm.
"""
from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, fields
from typing import Any

from ash.kg import Triple
from ash.prompts import PROMPTS_DIR


@dataclass(frozen=True)
class Upload:
    source: str
    fact: Triple
    round_seen: int


def fact_text(fact: Triple) -> str:
    return f"({fact.subject}, {fact.predicate}, {fact.object})"


def prompt_body(name: str) -> str:
    text = (PROMPTS_DIR / name).read_text()
    _, _, body = text.partition("\n---\n")
    return body.strip()


def count_tokens(llm: Any, messages: list[dict], reply: str) -> int:
    counter = getattr(llm, "prompt_tokens", None)
    if counter is None:
        blob = "".join(str(m.get("content", "")) for m in messages) + reply
        return len(blob) // 4
    return counter(messages) + counter([{"role": "assistant", "content": reply}])


class FactClient:

    def __init__(self, name: str) -> None:
        self.name = name
        self.facts: list[Upload] = []
        self._sent = 0

    def record(self, added: Collection[Triple], round_seen: int) -> None:
        self.facts.extend(Upload(self.name, t, round_seen) for t in added)

    def send(self) -> dict:
        fresh = self.facts[self._sent:]
        self._sent = len(self.facts)
        return {"source": self.name,
                "facts": [[u.fact.subject, u.fact.predicate, u.fact.object, u.round_seen]
                          for u in fresh]}

    def snapshot(self) -> dict:
        return {"nodes": [], "edges": []}


def uploads_from(payloads: dict[str, dict]) -> list[Upload]:
    return [Upload(payload["source"], Triple(*item[:3]), item[3])
            for payload in payloads.values() for item in payload["facts"]]


def demo():
    mug = Triple("mug 1", "inReceptacle", "desk 1")
    upload = Upload("scout", mug, 2)
    assert fact_text(mug) == "(mug 1, inReceptacle, desk 1)"
    assert upload.fact is mug and upload.round_seen == 2
    assert [f.name for f in fields(Upload)] == ["source", "fact", "round_seen"], \
        "an upload carries who saw what, and when"

    messages = [{"role": "system", "content": "abcd"}, {"role": "user", "content": "efgh"}]
    assert count_tokens(object(), messages, "ijkl") == 3, "no counter, so four chars a token"

    class Counter:
        def prompt_tokens(self, batch):
            return sum(len(str(m["content"])) for m in batch)

    assert count_tokens(Counter(), messages, "ijkl") == 12, "a real counter is used as given"
    body = prompt_body("mem0_update.txt")
    assert body.startswith("You are"), "the attribution header is stripped"
    assert "Apache License" not in body
    assert prompt_body("zep_invalidate.txt").strip() != ""
    print("memory demo ok: one upload type, one fact rendering, one token count for both arms")


if __name__ == "__main__":
    demo()
