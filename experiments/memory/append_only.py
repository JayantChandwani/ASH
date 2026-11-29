from __future__ import annotations

from ash.kg import Triple
from experiments.memory import Upload


class AppendOnlyMemory:

    def __init__(self) -> None:
        self.facts: set[Triple] = set()
        self.calls = 0
        self.tokens = 0

    def apply(self, round_id: int, uploads: list[Upload]) -> None:
        self.facts.update(upload.fact for upload in uploads)

    def triples(self) -> set[Triple]:
        return set(self.facts)

    def disputed(self) -> set[tuple[str, str]]:
        return set()


def demo():
    mug_desk = Triple("mug 1", "inReceptacle", "desk 1")
    mug_held = Triple("mug 1", "holds", "executor")
    mug_fridge = Triple("mug 1", "inReceptacle", "fridge 1")

    memory = AppendOnlyMemory()
    memory.apply(0, [Upload("scout", mug_desk, 0)])
    memory.apply(1, [Upload("executor", mug_held, 1)])
    memory.apply(2, [Upload("executor", mug_fridge, 2)])
    assert memory.triples() == {mug_desk, mug_held, mug_fridge}, \
        "the worked example: on the desk, held, and in the fridge all at once"
    assert memory.calls == 0 and memory.tokens == 0
    assert memory.disputed() == set(), "it never notices a conflict to report"

    memory.apply(3, [Upload("scout", mug_desk, 3)])
    assert len(memory.triples()) == 3, "a fact uploaded twice is still one fact"
    print("append_only demo ok: keeps every fact ever uploaded, which is stale by design")


if __name__ == "__main__":
    demo()
