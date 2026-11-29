from __future__ import annotations

from typing import Any

from ash.global_alignment.client import AlignmentClient
from ash.global_alignment.server import AlignmentConfig, AlignmentServer
from ash.kg import KGStore, Triple
from experiments.memory import Upload


def _refuse(names: list[str]) -> Any:
    raise AssertionError("exact names never call the embedder")


class OursMemory:

    def __init__(self, relations: tuple) -> None:
        self.relations = tuple(relations)
        self.server = AlignmentServer(AlignmentConfig(attach_distance=0.0),
                                      relations=self.relations)
        self.clients: dict[str, AlignmentClient] = {}
        self.calls = 0
        self.tokens = 0

    def _client(self, source: str) -> AlignmentClient:
        if source not in self.clients:
            self.clients[source] = AlignmentClient(
                source, KGStore(), _refuse, relations=self.relations, exact_names=True)
        return self.clients[source]

    def apply(self, round_id: int, uploads: list[Upload]) -> None:
        for upload in uploads:
            self._client(upload.source).record([upload.fact], [], upload.round_seen)
        self.server.aggregate([client.send() for client in self.clients.values()])

    def triples(self) -> set[Triple]:
        return {Triple(s, r, o) for s, r, o in self.server.labeled_triples()}

    def disputed(self) -> set[tuple[str, str]]:
        return set(self.server.disputed())


def demo():
    from ash.global_alignment.relations import load

    relations = load("alfworld")
    mug_desk = Triple("mug 1", "inReceptacle", "desk 1")
    mug_held = Triple("mug 1", "holds", "executor")
    mug_fridge = Triple("mug 1", "inReceptacle", "fridge 1")

    memory = OursMemory(relations)
    memory.apply(0, [Upload("scout", mug_desk, 0)])
    assert memory.triples() == {mug_desk}
    memory.apply(1, [Upload("executor", mug_held, 1)])
    assert memory.triples() == {mug_held}, "a shared slot: held replaces on the desk"
    memory.apply(2, [Upload("executor", mug_fridge, 2)])
    assert memory.triples() == {mug_fridge}, "in the fridge, nothing else"
    assert memory.disputed() == set(), "no dispute, one value wins outright"
    assert memory.calls == 0 and memory.tokens == 0, "no model is involved"

    late = OursMemory(relations)
    for round_id in range(3):
        late.apply(round_id, [])
    late.apply(3, [Upload("executor", mug_fridge, 2)])
    assert late.triples() == {mug_fridge}
    late.apply(4, [Upload("scout", mug_desk, 0)])
    assert late.triples() == {mug_fridge}, "an old report never beats a newer one"

    tie = OursMemory(relations)
    tie.apply(0, [Upload("scout", mug_desk, 0), Upload("executor", mug_fridge, 0)])
    assert tie.triples() == {mug_desk, mug_fridge}, "seen in one round: both stay"
    assert tie.disputed() == {("mug 1", "inReceptacle")}, tie.disputed()

    quiet = OursMemory(relations)
    quiet.apply(0, [])
    assert quiet.triples() == set(), "an empty round changes nothing"
    print("ours demo ok: the real server settles the worked example to one value, an older "
          "report loses, and a same-round pair is a dispute")


if __name__ == "__main__":
    demo()
