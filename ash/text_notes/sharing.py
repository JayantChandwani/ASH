from __future__ import annotations

from collections.abc import Collection

from ash.kg import Snapshottable
from ash.text_notes.bm25 import BM25Retriever
from ash.text_notes.client import NotesClient
from ash.text_notes.server import NotesServer
from ash.text_notes.store import NoteStore, raw_note


class TextNotesSharing:

    def __init__(self, roles: Collection[str]):
        self.local = {role: NoteStore() for role in roles}
        self.clients = {role: NotesClient(role, self.local[role]) for role in roles}
        self.server = NotesServer()
        self.retriever: BM25Retriever | None = None

    def record(self, role: str, round_id: int, observation: dict,
               action: dict | None, outcome: float) -> None:
        note = raw_note(observation)
        store = self.local[role]
        if not len(store) or store.items[-1] != note:
            store.add([note])

    def sync(self) -> dict:
        self.server.aggregate([client.send() for client in self.clients.values()])
        self.retriever = BM25Retriever(self.server.store)
        return {"shared": len(self.server.store),
                "local": {role: len(store) for role, store in self.local.items()}}

    def recall(self, terms: Collection[str], k: int) -> str:
        if self.retriever is None:
            return ""
        return "\n".join(str(n) for n in self.retriever.retrieve(terms, k=k))

    def stores(self) -> dict[str, Snapshottable]:
        return {"global": self.server, **self.local}


def demo():
    sharing = TextNotesSharing(["scout", "committer"])
    assert sharing.recall(["n0"], 4) == "", "nothing before the first sync"
    view = {"agent": "scout", "inspected": {"n0": ["n1"]}}
    sharing.record("scout", 0, view, None, 0.0)
    sharing.record("scout", 0, view, None, 0.0)
    sharing.record("committer", 0, {"agent": "committer", "answers": {"n2": "Yes"}}, None, 0.0)
    assert len(sharing.local["scout"]) == 1, "an unchanged observation is not stored twice"

    stats = sharing.sync()
    assert stats == {"shared": 2, "local": {"scout": 1, "committer": 1}}, stats
    assert "n1" in sharing.recall(["n0"], 4) and "[scout]" in sharing.recall(["n0"], 4)
    assert sharing.recall(["n2"], 4).startswith("[committer]")
    assert set(sharing.stores()) == {"global", "scout", "committer"}
    assert sharing.sync()["shared"] == 2, "a second sync sends nothing new"
    print("text_notes sharing demo ok: raw observations stored once, pooled on sync, searchable")


if __name__ == "__main__":
    demo()
