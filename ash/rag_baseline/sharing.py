from __future__ import annotations

from collections.abc import Collection

from ash.kg import Snapshottable
from ash.rag_baseline.server import RAGConfig, RAGServer
from ash.sharing import payload_bytes
from ash.text_notes.client import NotesClient
from ash.text_notes.sharing import Writer, json_text
from ash.text_notes.store import Note, NoteStore


class RAGBaselineSharing:

    def __init__(self, roles: Collection[str], cfg: RAGConfig | None = None, engine=None,
                 write: Writer | None = None):
        self.local = {role: NoteStore() for role in roles}
        self.clients = {role: NotesClient(role, self.local[role]) for role in roles}
        self.server = RAGServer(cfg, engine=engine)
        self.write = write or json_text

    def record(self, role: str, round_id: int, observation: dict,
               action: dict | None) -> None:
        self.local[role].append_if_new(Note(self.write(observation), role))

    def sync(self) -> dict:
        payloads = {role: client.send() for role, client in self.clients.items()}
        self.server.aggregate(list(payloads.values()))
        return {"shared": len(self.server.store),
                "local": {role: len(store) for role, store in self.local.items()},
                "upload": {role: payload_bytes(p) for role, p in payloads.items()}}

    def recall_items(self, role: str, terms: Collection[str], k: int) -> list[str]:
        return list(self.server.retrieve(terms, k=k, exclude_source=role))

    def recall(self, role: str, terms: Collection[str], k: int) -> str:
        return "\n".join(self.recall_items(role, terms, k))

    def stores(self) -> dict[str, Snapshottable]:
        return {"global": self.server, **self.local}


def demo():
    from types import SimpleNamespace

    class FakeEngine:

        def __init__(self):
            self.docs: list[str] = []

        def index(self, docs):
            self.docs.extend(docs)

        def retrieve(self, queries, num_to_retrieve=None):
            words = queries[0].split()
            hits = [d for d in self.docs if any(w in d for w in words)][: num_to_retrieve or 8]
            return [SimpleNamespace(docs=hits, doc_scores=[1.0] * len(hits))]

    sharing = RAGBaselineSharing(["scout", "committer"], engine=FakeEngine())
    assert sharing.recall("committer", ["n0"], 4) == "", "nothing indexed yet"

    view = {"agent": "scout", "inspected": {"n0": ["n1"]}}
    sharing.record("scout", 0, view, None)
    sharing.record("scout", 0, view, None)
    sharing.record("committer", 0, {"agent": "committer", "answers": {"n2": "Yes"}}, None)
    assert len(sharing.local["scout"]) == 1, "an unchanged observation is stored once"

    stats = sharing.sync()
    assert stats["shared"] == 2 and stats["local"] == {"scout": 1, "committer": 1}, stats
    assert all(size > 0 for size in stats["upload"].values()), stats

    assert "n1" in sharing.recall("committer", ["n0"], 4)
    assert sharing.recall("scout", ["n0"], 4) == "", "no echo: the scout's own upload"
    assert sharing.recall("scout", ["n2"], 4) != "", "the other agent's upload still arrives"
    assert sharing.recall("committer", ["n2"], 4) == "", "no echo: the committer's own upload"

    for i in range(6):
        sharing.record("committer", 0, {"agent": "committer", "answers": {f"m{i}": "Yes"}}, None)
    sharing.sync()
    many = sharing.recall("scout", ["committer"], 3).splitlines()
    assert len(many) == 3, many

    assert sharing.sync()["shared"] > 2, "a second sync indexes nothing new"
    assert set(sharing.stores()) == {"global", "scout", "committer"}
    print("rag baseline demo ok: observations go up as text, indexed once, clients query the server")


if __name__ == "__main__":
    demo()
