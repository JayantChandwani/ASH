from __future__ import annotations

from collections.abc import Collection

from ash.extractor import Extractor
from ash.global_alignment.relations import RELATIONS, conflict_group
from ash.kg import Snapshottable, Triple
from ash.sharing import payload_bytes
from ash.text_notes.bm25 import BM25Retriever
from ash.text_notes.store import Note, NoteStore


class FactsClient:

    def __init__(self, name: str):
        self.name = name
        self.facts: list[tuple[Triple, int]] = []
        self._sent = 0

    def record(self, added: Collection[Triple], round_seen: int) -> None:
        self.facts.extend((t, round_seen) for t in added)

    def send(self) -> dict:
        fresh = self.facts[self._sent:]
        self._sent = len(self.facts)
        return {"source": self.name,
                "facts": [[t.subject, t.predicate, t.object, seen] for t, seen in fresh]}

    def snapshot(self) -> dict:
        return NoteStore([Note(str(t), self.name) for t, _ in self.facts]).snapshot()


class FactsServer:

    def __init__(self, relations: tuple | None = None, newest: bool = False):
        self.relations = tuple(relations) if relations else RELATIONS
        self.newest = newest
        self.facts: dict[Triple, dict[str, int]] = {}
        self.round = 0
        self.overruled = 0
        self.stale_ignored = 0

    def aggregate(self, payloads: list[dict]) -> None:
        self.round += 1
        for payload in payloads:
            source = payload.get("source", "?")
            for item in payload.get("facts", []):
                subject, predicate, obj = item[:3]
                claimed = item[3] if len(item) > 3 else None
                self.assert_fact(source, Triple(subject, predicate, obj), claimed)

    def assert_fact(self, source: str, fact: Triple, claimed: int | None = None) -> None:
        just_closed = self.round - 1
        seen = just_closed if claimed is None else max(0, min(claimed, just_closed))
        if self.newest:
            group = conflict_group(self.relations, fact.predicate)
            rivals = [t for t in self.facts if t != fact and t.subject == fact.subject
                      and t.predicate in group]
            if any(max(self.facts[rival].values()) > seen for rival in rivals):
                self.stale_ignored += 1
                return
            for rival in rivals:
                self._displace(source, rival, seen)
        self.facts.setdefault(fact, {})[source] = seen

    def _displace(self, source: str, rival: Triple, seen: int) -> None:
        support = self.facts[rival]
        support.pop(source, None)
        if not support:
            del self.facts[rival]
        elif max(support.values()) < seen:
            self.overruled += 1
            del self.facts[rival]

    def notes(self) -> NoteStore:
        return NoteStore([Note(str(t), source) for t, support in self.facts.items()
                          for source in support])

    def snapshot(self) -> dict:
        nodes = [{"id": f"fact_{i}", "label": str(t)[:40], "text": str(t),
                  "triple": [t.subject, t.predicate, t.object], "support": support}
                 for i, (t, support) in enumerate(self.facts.items())]
        return {"nodes": nodes, "edges": []}


class FactsTextSharing:

    def __init__(self, roles: Collection[str], extractor: Extractor,
                 relations: tuple | None = None, newest: bool = False):
        self.extractor = extractor
        self.clients = {role: FactsClient(role) for role in roles}
        self.server = FactsServer(relations, newest=newest)
        self.retriever: BM25Retriever | None = None

    def record(self, role: str, round_id: int, observation: dict,
               action: dict | None) -> None:
        delta = self.extractor.observe(role, round_id, observation, action=action)
        self.clients[role].record(delta.added, delta.round)

    def sync(self) -> dict:
        payloads = {role: client.send() for role, client in self.clients.items()}
        self.server.aggregate(list(payloads.values()))
        self.retriever = BM25Retriever(self.server.notes())
        return {"shared": len(self.server.facts),
                "local": {role: len(c.facts) for role, c in self.clients.items()},
                "upload": {role: payload_bytes(p) for role, p in payloads.items()},
                "overruled": self.server.overruled}

    def recall_items(self, role: str, terms: Collection[str], k: int) -> list[str]:
        if self.retriever is None:
            return []
        return list(dict.fromkeys(
            n.text for n in self.retriever.retrieve(terms, k=k, exclude_source=role)))

    def recall(self, role: str, terms: Collection[str], k: int) -> str:
        return "\n".join(self.recall_items(role, terms, k))

    def stores(self) -> dict[str, Snapshottable]:
        return {"global": self.server, **self.clients}


def demo():
    from ash.global_alignment.relations import load

    def read(observation: dict) -> list[Triple]:
        return [Triple(*fact) for fact in observation["facts"]]

    relations = load("alfworld")
    mug_desk = ("mug 1", "inReceptacle", "desk 1")
    mug_shelf = ("mug 1", "inReceptacle", "shelf 1")

    def run(newest: bool) -> FactsTextSharing:
        sharing = FactsTextSharing(["scout", "executor"], Extractor(read, relations=relations),
                                   relations=relations, newest=newest)
        assert sharing.recall("executor", ["mug 1"], 4) == "", "nothing before the first sync"
        sharing.record("scout", 0, {"facts": [mug_desk]}, None)
        stats = sharing.sync()
        assert stats["shared"] == 1 and stats["upload"]["scout"] > stats["upload"]["executor"]
        assert sharing.recall("executor", ["mug 1"], 4) == "(mug 1, inReceptacle, desk 1)", \
            "facts arrive as plain lines, without the sender's name"
        assert sharing.recall("scout", ["mug 1"], 4) == "", "no echo"
        sharing.record("executor", 1, {"facts": [mug_shelf]}, None)
        sharing.sync()
        return sharing

    kept = run(newest=False)
    assert set(kept.recall("scout", ["mug 1"], 4).splitlines()) == {
        "(mug 1, inReceptacle, shelf 1)"}, "the scout only gets what the executor shared"
    assert len(kept.server.facts) == 2, "arm C never removes a fact: the old place stays"

    newest = run(newest=True)
    assert list(newest.server.facts) == [Triple(*mug_shelf)], \
        "arm D: a newer value replaces the old one in the same slot"
    assert newest.server.overruled == 1
    assert newest.recall("executor", ["mug 1"], 4) == "", "the executor's own fact is no echo"

    tie = FactsTextSharing(["scout", "executor"], Extractor(read, relations=relations),
                           relations=relations, newest=True)
    tie.record("scout", 0, {"facts": [mug_desk]}, None)
    tie.record("executor", 0, {"facts": [mug_shelf]}, None)
    tie.sync()
    assert len(tie.server.facts) == 2, "two values in the same round both stay, as on our server"
    snap = tie.stores()["global"].snapshot()
    assert {tuple(n["triple"]) for n in snap["nodes"]} == {mug_desk, mug_shelf}
    assert set(tie.stores()) == {"global", "scout", "executor"}
    print("facts_text demo ok: typed facts written as lines and searched with bm25; "
          "arm C keeps every value, arm D keeps the newest per slot, no echo")


if __name__ == "__main__":
    demo()
