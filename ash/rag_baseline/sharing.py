from __future__ import annotations

from collections.abc import Callable, Collection

from ash.kg import Snapshottable
from ash.rag_baseline.server import RAGConfig, RAGServer
from ash.sharing import payload_bytes
from ash.text_notes.client import NotesClient
from ash.text_notes.store import Note, NoteStore, raw_note


def _json_text(observation: dict) -> str:
    return raw_note(observation).text


class RAGBaselineSharing:

    def __init__(self, roles: Collection[str], cfg: RAGConfig | None = None, engine=None,
                 write: Callable[[dict], str] | None = None):
        self.local = {role: NoteStore() for role in roles}
        self.clients = {role: NotesClient(role, self.local[role]) for role in roles}
        self.server = RAGServer(cfg, engine=engine)
        self.write = write or _json_text

    def record(self, role: str, round_id: int, observation: dict,
               action: dict | None) -> None:
        text = self.write(observation)
        if not text:
            return
        store = self.local[role]
        if not len(store) or store.items[-1] != Note(text, role):
            store.add([Note(text, role)])

    def sync(self) -> dict:
        payloads = {role: client.send() for role, client in self.clients.items()}
        self.server.aggregate(list(payloads.values()))
        return {"shared": len(self.server.store),
                "local": {role: len(store) for role, store in self.local.items()},
                "upload": {role: payload_bytes(p) for role, p in payloads.items()},
                "download": dict.fromkeys(self.clients, 0)}

    def recall(self, terms: Collection[str], k: int) -> str:
        return "\n".join(self.server.retrieve(terms, k=k))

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
    assert sharing.recall(["n0"], 4) == "", "nothing indexed yet"

    view = {"agent": "scout", "inspected": {"n0": ["n1"]}}
    sharing.record("scout", 0, view, None)
    sharing.record("scout", 0, view, None)
    sharing.record("committer", 0, {"agent": "committer", "answers": {"n2": "Yes"}}, None)
    assert len(sharing.local["scout"]) == 1, "an unchanged observation is stored once"

    stats = sharing.sync()
    assert stats["shared"] == 2 and stats["local"] == {"scout": 1, "committer": 1}, stats
    assert stats["download"] == {"scout": 0, "committer": 0}, "the rag arm has no downlink"
    assert all(size > 0 for size in stats["upload"].values()), stats

    assert "n1" in sharing.recall(["n0"], 4)
    assert sharing.sync()["shared"] == 2, "a second sync indexes nothing new"
    assert set(sharing.stores()) == {"global", "scout", "committer"}
    print("rag baseline demo ok: observations go up as text, indexed once, clients query the server")


if __name__ == "__main__":
    demo()
