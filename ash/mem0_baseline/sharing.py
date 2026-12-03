from __future__ import annotations

from collections.abc import Collection
from typing import Any, cast

from ash.extractor import Extractor
from ash.global_alignment.dense import DenseRetriever
from ash.kg import KGStore, Snapshottable, Triple
from ash.mem0_baseline.memory import Mem0StyleMemory
from ash.memory import FactClient, uploads_from
from ash.sharing import payload_bytes


class Mem0StyleSharing:

    def __init__(self, roles: Collection[str], extractor: Extractor, llm: Any,
                 encode_fn: Any):
        self.extractor = extractor
        self.encode_fn = encode_fn
        self.memory = Mem0StyleMemory(llm, encode_fn)
        self.clients = {role: FactClient(role) for role in roles}
        self.dense_cache: dict = {}
        self.retrievers: dict[str, DenseRetriever] = {}
        self.rounds = 0

    def record(self, role: str, round_id: int, observation: dict,
               action: dict | None) -> None:
        delta = self.extractor.observe(role, round_id, observation, action=action)
        self.clients[role].record(delta.added, delta.round)

    def sync(self) -> dict:
        payloads = {role: client.send() for role, client in self.clients.items()}
        self.rounds += 1
        self.memory.apply(self.rounds, uploads_from(payloads))
        self.retrievers = {role: self._retriever(role) for role in self.clients}
        return {"shared": len(self.memory.items), "memory_calls": self.memory.calls,
                "local": {role: len(c.facts) for role, c in self.clients.items()},
                "upload": {role: payload_bytes(p) for role, p in payloads.items()},
                "unkept": self.memory.unkept}

    def _retriever(self, role: str) -> DenseRetriever:
        facts = [fact for key, (fact, _) in self.memory.items.items()
                 if self.memory.sources.get(key, set()) - {role}]
        return DenseRetriever(KGStore(facts), self.encode_fn, self.dense_cache)

    def recall_items(self, role: str, terms: Collection[str], k: int) -> list[str]:
        retriever = self.retrievers.get(role)
        if retriever is None or k <= 0:
            return []
        return [str(fact) for fact in retriever.retrieve(terms, k=k)]

    def recall(self, role: str, terms: Collection[str], k: int) -> str:
        return "\n".join(self.recall_items(role, terms, k))

    def stores(self) -> dict[str, Snapshottable]:
        return {"global": self.memory, **self.clients}


def demo():
    import json

    import torch

    words = ("mug", "pen", "desk", "fridge", "executor")

    def encode(texts: list[str]) -> dict:
        return {text: torch.tensor([float(text.count(w)) for w in words] + [1.0])
                for text in texts}

    class Scripted:
        def __init__(self, replies: list[str]) -> None:
            self.replies = list(replies)
            self.prompts: list[str] = []

        def chat(self, messages, temperature=None, schema=None) -> str:
            self.prompts.append(messages[-1]["content"])
            return self.replies.pop(0)

    class Delta:
        def __init__(self, added: list[Triple], round_seen: int) -> None:
            self.added = added
            self.round = round_seen

    class ScriptedExtractor:
        def __init__(self, plan: list[list[Triple]]) -> None:
            self.plan = list(plan)

        def observe(self, role, round_id, observation, action=None) -> Delta:
            return Delta(self.plan.pop(0), round_id)

    mug_desk = Triple("mug 1", "inReceptacle", "desk 1")
    mug_held = Triple("mug 1", "holds", "executor")
    mug_fridge = Triple("mug 1", "inReceptacle", "fridge 1")
    def new(text: str) -> str:
        return json.dumps({"memory": [{"id": "new", "text": text, "event": "ADD"}]})

    model = Scripted([new("d"), new("h"),
                      json.dumps({"memory": [{"id": "m0", "text": "f", "event": "DELETE"}]}),
                      json.dumps({"memory": [{"id": "m1", "text": "f", "event": "UPDATE"}]})])
    extractor = ScriptedExtractor([[mug_desk], [mug_held], [mug_fridge], [mug_fridge]])
    sharing = Mem0StyleSharing(["scout", "executor"], cast(Extractor, extractor),
                               model, encode)

    for round_id in range(4):
        sharing.record("scout" if round_id == 0 else "executor", round_id,
                       {"observation": f"round {round_id}"}, None)
        sharing.sync()

    assert sharing.memory.triples() == {mug_fridge}, \
        "the worked example ends as the offline test says: the fridge alone"
    assert sharing.memory.calls == 4, "one model call per new fact"
    assert model.prompts[0].startswith("Current memory")
    assert "id=m0 round=0" in model.prompts[1]

    scout_only = Triple("pen 1", "inReceptacle", "desk 1")
    both = Triple("mug 1", "holds", "executor")
    quiet = Scripted([new("p"), new("h")])
    echo = ScriptedExtractor([[scout_only], [both]])
    pair = Mem0StyleSharing(["scout", "executor"], cast(Extractor, echo), quiet,
                            encode)
    pair.record("scout", 0, {"observation": "a"}, None)
    pair.sync()
    pair.record("executor", 1, {"observation": "b"}, None)
    pair.sync()

    assert pair.memory.triples() == {scout_only, both}
    assert str(scout_only) not in pair.recall_items("scout", ["pen"], 8), \
        "an agent never gets back a fact only it added"
    assert pair.recall_items("scout", ["pen"], 8) == [str(both)], \
        "dense always ranks something, so the scout gets the executor's fact instead"
    assert pair.recall_items("executor", ["pen"], 8) == [str(scout_only)], \
        "the other agent does see it"
    assert pair.stores()["global"] is pair.memory

    print("mem0_baseline demo ok: the worked example ends correct, one call per new fact, "
          "and no agent is shown its own facts alone")


if __name__ == "__main__":
    demo()
