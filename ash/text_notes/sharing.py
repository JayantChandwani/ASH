from __future__ import annotations

from collections.abc import Callable, Collection

from ash.kg import Snapshottable
from ash.sharing import payload_bytes
from ash.text_notes.bm25 import BM25Retriever
from ash.text_notes.client import NotesClient
from ash.text_notes.server import NotesServer
from ash.text_notes.store import Note, NoteStore, raw_note
from ash.text_notes.writer import NotesWriter

Writer = Callable[[dict], str]


def json_text(observation: dict) -> str:
    return raw_note(observation).text


class TextNotesSharing:

    def __init__(self, roles: Collection[str], write: Writer | None = None,
                 notes: NotesWriter | None = None):
        self.write = write or json_text
        self.notes = notes
        self.local = {role: NoteStore() for role in roles}
        self.clients = {role: NotesClient(role, self.local[role]) for role in roles}
        self.server = NotesServer()
        self.retriever: BM25Retriever | None = None

    def record(self, role: str, round_id: int, observation: dict,
               action: dict | None) -> None:
        if self.notes is None:
            self.local[role].append_if_new(Note(self.write(observation), role))
            return
        for text in self.notes.observe(role, round_id, observation, action):
            self.local[role].append_if_new(Note(text, role))

    def sync(self) -> dict:
        payloads = {role: client.send() for role, client in self.clients.items()}
        self.server.aggregate(list(payloads.values()))
        self.retriever = BM25Retriever(self.server.store)
        stats = {"shared": len(self.server.store),
                 "local": {role: len(store) for role, store in self.local.items()},
                 "upload": {role: payload_bytes(p) for role, p in payloads.items()}}
        if self.notes is not None:
            stats["too_long"] = self.notes.too_long
        return stats

    def recall_items(self, role: str, terms: Collection[str], k: int) -> list[str]:
        if self.retriever is None:
            return []
        return [str(n) for n in self.retriever.retrieve(terms, k=k, exclude_source=role)]

    def recall(self, role: str, terms: Collection[str], k: int) -> str:
        return "\n".join(self.recall_items(role, terms, k))

    def stores(self) -> dict[str, Snapshottable]:
        return {"global": self.server, **self.local}


def demo():
    from ash.envs.agentsnet.extractor import write_observation

    sharing = TextNotesSharing(["scout", "committer"], write=write_observation)
    assert sharing.recall("committer", ["n0"], 4) == "", "nothing before the first sync"
    view = {"agent": "scout", "inspected": {"n0": ["n1"]}, "score": 0.5}
    sharing.record("scout", 0, view, None)
    sharing.record("scout", 0, view, None)
    sharing.record("committer", 0, {"agent": "committer", "answers": {"n2": "Yes"}}, None)
    assert len(sharing.local["scout"]) == 1, "an unchanged observation is not stored twice"

    stats = sharing.sync()
    assert stats["shared"] == 2 and stats["local"] == {"scout": 1, "committer": 1}, stats
    assert all(size > 0 for size in stats["upload"].values()), stats
    assert "n1" in sharing.recall("committer", ["n0"], 4)
    assert "[scout]" in sharing.recall("committer", ["n0"], 4)
    assert sharing.recall("scout", ["n0"], 4).startswith("[committer]"), \
        "a note only the scout wrote never comes back to the scout; it gets the newest other note"
    assert "0.5" not in sharing.recall("committer", ["n0"], 4), \
        "the scout's score never reaches the server"
    assert sharing.recall("scout", ["n2"], 4).startswith("[committer]")
    assert "answered" not in sharing.recall("committer", ["n2"], 4), \
        "the committer's own note is no echo"
    assert set(sharing.stores()) == {"global", "scout", "committer"}
    assert sharing.sync()["shared"] == 2, "a second sync sends nothing new"

    for i in range(6):
        sharing.record("committer", 0, {"agent": "committer", "answers": {f"m{i}": "Yes"}}, None)
    sharing.sync()
    many = sharing.recall("scout", ["committer", "answered"], 3).splitlines()
    assert len(many) == 3, many
    from ash.llm_providers import LiteLLMProvider

    class Scripted(LiteLLMProvider):
        def __init__(self):
            self.calls = 0

        def chat(self, messages, temperature=None, schema=None):
            self.calls += 1
            return '{"notes": ["n0 neighbours n1"]}'

    llm = Scripted()
    written = TextNotesSharing(["scout", "committer"], notes=NotesWriter(llm))
    written.record("scout", 0, view, None)
    written.record("scout", 0, view, None)
    written.sync()
    assert llm.calls == 2, "the llm writer is called on every step, as the extractor"
    assert written.recall("committer", ["n0"], 4) == "[scout] n0 neighbours n1", \
        "llm notes are pooled and searched the same way as environment text"
    print("text_notes sharing demo ok: environment text or llm notes stored once, pooled on "
          "sync, searchable with bm25, no score leak")


if __name__ == "__main__":
    demo()
