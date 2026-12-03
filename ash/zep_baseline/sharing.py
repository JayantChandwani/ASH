from __future__ import annotations

from collections.abc import Collection
from typing import Any, cast

from ash.extractor import Extractor
from ash.global_alignment.bm25 import BM25FactRetriever
from ash.global_alignment.dense import DenseRetriever
from ash.global_alignment.hybrid import FusedRetriever
from ash.kg import KGStore, Snapshottable, Triple
from ash.memory import FactClient, uploads_from
from ash.retrieval import Retriever
from ash.sharing import payload_bytes
from ash.zep_baseline.memory import ZepStyleMemory


class ZepStyleSharing:

    def __init__(self, roles: Collection[str], extractor: Extractor, llm: Any,
                 encode_fn: Any):
        self.extractor = extractor
        self.encode_fn = encode_fn
        self.memory = ZepStyleMemory(llm)
        self.clients = {role: FactClient(role) for role in roles}
        self.dense_cache: dict = {}
        self.retrievers: dict[str, Retriever[Triple]] = {}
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
        return {"shared": len(self.memory.valid()), "memory_calls": self.memory.calls,
                "invalidated": self.memory.invalidated,
                "local": {role: len(c.facts) for role, c in self.clients.items()},
                "upload": {role: payload_bytes(p) for role, p in payloads.items()}}

    def _retriever(self, role: str) -> Retriever[Triple]:
        facts = [fact for key, fact in self.memory.valid().items()
                 if self.memory.sources.get(key, set()) - {role}]
        if not facts:
            return FusedRetriever([])
        store = KGStore(facts)
        return FusedRetriever([BM25FactRetriever(store),
                               DenseRetriever(store, self.encode_fn, self.dense_cache)])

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

        def chat(self, messages, temperature=None, schema=None) -> str:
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

    model = Scripted([json.dumps({"contradicted_facts": ["z0"]}),
                      json.dumps({"contradicted_facts": ["z0", "z1"]})])
    sharing = ZepStyleSharing(["scout", "executor"],
                              cast(Extractor, ScriptedExtractor(
                                  [[mug_desk], [mug_held], [mug_fridge]])),
                              model, encode)
    sharing.record("scout", 0, {"observation": "a"}, None)
    sharing.sync()
    sharing.record("executor", 1, {"observation": "b"}, None)
    sharing.sync()
    sharing.record("executor", 2, {"observation": "c"}, None)
    stats = sharing.sync()

    assert sharing.memory.triples() == {mug_fridge}, "the fridge alone is still valid"
    assert sharing.memory.items["z0"]["invalid_at"] == 1, \
        "the desk fact is invalid from round 1, when held contradicted it, and not gone"
    assert sharing.memory.items["z1"]["invalid_at"] == 2, "held is invalid from round 2"
    assert stats["shared"] == 1 and stats["memory_calls"] == 2
    assert stats["invalidated"] == 2

    seen = sharing.recall_items("scout", ["desk", "mug"], 8)
    assert str(mug_desk) not in seen, "an invalidated fact is never searchable again"
    assert seen == [str(mug_fridge)], "the scout sees the executor's valid fridge fact"

    late = Scripted([json.dumps({"contradicted_facts": ["z0"]})])
    backwards = ZepStyleSharing(["scout", "executor"],
                                cast(Extractor, ScriptedExtractor([[mug_fridge], [mug_desk]])),
                                late, encode)
    backwards.record("executor", 2, {"observation": "a"}, None)
    backwards.sync()
    backwards.record("scout", 0, {"observation": "b"}, None)
    backwards.sync()
    assert backwards.memory.triples() == {mug_fridge}, \
        "a late, older report is the one invalidated"
    assert backwards.memory.items["z1"]["invalid_at"] == 2

    pen = Triple("pen 1", "inReceptacle", "desk 1")
    quiet = Scripted([json.dumps({"contradicted_facts": []}),
                      json.dumps({"contradicted_facts": []})])
    both = ZepStyleSharing(["scout", "executor"],
                           cast(Extractor, ScriptedExtractor([[mug_fridge], [pen]])),
                           quiet, encode)
    both.record("scout", 0, {"observation": "a"}, None)
    both.sync()
    both.record("executor", 1, {"observation": "b"}, None)
    both.sync()
    assert both.recall_items("scout", ["mug"], 8) == [str(pen)], \
        "a scout sees the executor's fact but never its own"
    assert both.recall_items("executor", ["pen", "mug"], 8) == [str(mug_fridge)]
    assert both.stores()["global"] is both.memory

    print("zep_baseline sharing demo ok: only valid facts are searchable, an invalid one "
          "never returns, a late older report is the one expired, and no echo")


if __name__ == "__main__":
    demo()
