from __future__ import annotations

from ash.kg import Triple
from experiments.memory import Upload


class UntypedOverwriteMemory:

    def __init__(self) -> None:
        self.seen: dict[Triple, int] = {}
        self.calls = 0
        self.tokens = 0

    def apply(self, round_id: int, uploads: list[Upload]) -> None:
        for upload in uploads:
            self._store(upload.fact, upload.round_seen)

    def _store(self, fact: Triple, round_seen: int) -> None:
        same = [t for t in self.seen
                if t != fact and t.subject == fact.subject and t.predicate == fact.predicate]
        if any(self.seen[t] > round_seen for t in same):
            return
        for other in same:
            if self.seen[other] < round_seen:
                del self.seen[other]
        self.seen[fact] = max(self.seen.get(fact, round_seen), round_seen)

    def triples(self) -> set[Triple]:
        return set(self.seen)

    def disputed(self) -> set[tuple[str, str]]:
        return set()


def demo():
    mug_desk = Triple("mug 1", "inReceptacle", "desk 1")
    mug_held = Triple("mug 1", "holds", "executor")
    mug_fridge = Triple("mug 1", "inReceptacle", "fridge 1")

    memory = UntypedOverwriteMemory()
    memory.apply(0, [Upload("scout", mug_desk, 0)])
    memory.apply(1, [Upload("executor", mug_held, 1)])
    memory.apply(2, [Upload("executor", mug_fridge, 2)])
    assert memory.triples() == {mug_held, mug_fridge}, \
        "the fridge replaced the desk, but holds is a different relation so it stayed"
    assert memory.calls == 0 and memory.tokens == 0

    tie = UntypedOverwriteMemory()
    tie.apply(0, [Upload("scout", mug_desk, 0), Upload("executor", mug_fridge, 0)])
    assert tie.triples() == {mug_desk, mug_fridge}, "seen in one round: both stay"

    reversed_order = UntypedOverwriteMemory()
    reversed_order.apply(0, [Upload("executor", mug_fridge, 2)])
    reversed_order.apply(1, [Upload("scout", mug_desk, 0)])
    assert reversed_order.triples() == {mug_fridge}, "an older round never replaces a newer"

    three = UntypedOverwriteMemory()
    three.apply(0, [Upload("scout", mug_desk, 0)])
    three.apply(1, [Upload("executor", Triple("mug 1", "inReceptacle", "shelf 1"), 1)])
    three.apply(2, [Upload("executor", mug_fridge, 2)])
    assert three.triples() == {mug_fridge}, "only one value per subject and relation"
    print("untyped_overwrite demo ok: newest per subject and relation, blind to shared slots")


if __name__ == "__main__":
    demo()
