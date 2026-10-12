from __future__ import annotations

from ash.fl.server import FLServer
from ash.text_notes.store import Note, NoteStore


class NotesServer(FLServer):

    def __init__(self):
        self.store = NoteStore()
        self._seen: set[tuple[str, str]] = set()

    def aggregate(self, contributions: list[dict]) -> dict:
        for payload in contributions:
            source = payload.get("source", "?")
            for text in payload.get("notes", []):
                if (source, text) not in self._seen:
                    self._seen.add((source, text))
                    self.store.add([Note(text, source)])
        return self.broadcast()

    def broadcast(self) -> dict:
        return {"notes": len(self.store)}

    def snapshot(self) -> dict:
        return self.store.snapshot()


def demo():
    from ash.text_notes.bm25 import BM25Retriever
    from ash.text_notes.client import NotesClient
    from ash.text_notes.store import raw_note

    scout = NotesClient("scout", NoteStore())
    committer = NotesClient("committer", NoteStore())
    server = NotesServer()

    scout.store.add([Note("n0 is connected to n1")])
    committer.store.add([raw_note({"agent": "committer", "answers": {"n0": "Yes"}})])
    assert server.aggregate([scout.send(), committer.send()]) == {"notes": 2}
    assert scout.send() == {"source": "scout", "notes": []}, "only new notes are sent"

    scout.store.add([Note("n0 is connected to n1"), Note("n2 is connected to n3")])
    assert server.aggregate([scout.send(), committer.send()]) == {"notes": 3}, \
        "a note already sent by the same client is not stored twice"

    assert [n.source for n in server.store.items] == ["scout", "committer", "scout"]
    hits = BM25Retriever(server.store).retrieve(["n0"], k=2)
    assert {h.source for h in hits} == {"scout", "committer"}, "raw and written notes are both searchable"
    assert len(server.snapshot()["nodes"]) == 3
    print("notes fl demo ok: only new notes go up, server pools and dedupes, shared store is searchable")


if __name__ == "__main__":
    demo()
