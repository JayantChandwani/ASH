from __future__ import annotations

import json
from dataclasses import dataclass

from ash.kg import KnowledgeStore


@dataclass(frozen=True)
class Note:

    text: str
    source: str = ""

    def __str__(self) -> str:
        return f"[{self.source}] {self.text}" if self.source else self.text


def raw_note(observation: dict) -> Note:
    return Note(json.dumps(observation, sort_keys=True), str(observation.get("agent", "")))


class NoteStore(KnowledgeStore[Note]):

    def coerce(self, item: Note | str) -> Note:
        return item if isinstance(item, Note) else Note(item)

    def append_if_new(self, note: Note) -> bool:
        if not note.text or (self._items and self._items[-1] == note):
            return False
        self.add([note])
        return True

    def snapshot(self) -> dict:
        return {"nodes": [{"id": f"note_{i}", "label": n.text[:40], "text": n.text,
                           "source": n.source} for i, n in enumerate(self._items)],
                "edges": []}

    def __str__(self) -> str:
        lines = [f"{type(self).__name__}: {len(self._items)} notes"]
        lines += [f"  {n}" for n in self._items]
        return "\n".join(lines)


def demo():
    store = NoteStore(["plain text"])
    store.add([Note("n0 is connected to n1", "scout")])
    assert len(store) == 2 and store.items[0] == Note("plain text")
    assert str(store.items[1]) == "[scout] n0 is connected to n1"
    assert str(store).splitlines() == ["NoteStore: 2 notes", "  plain text",
                                       "  [scout] n0 is connected to n1"]

    snap = store.snapshot()
    assert snap["edges"] == [] and [n["id"] for n in snap["nodes"]] == ["note_0", "note_1"]
    assert snap["nodes"][1]["source"] == "scout" and snap["nodes"][1]["text"] == "n0 is connected to n1"
    json.dumps(snap)

    assert not store.append_if_new(Note("n0 is connected to n1", "scout")), \
        "the same note twice in a row is stored once"
    assert not store.append_if_new(Note("", "scout")), "an empty note is not stored"
    assert store.append_if_new(Note("n2 is connected to n3", "scout")) and len(store) == 3

    raw = raw_note({"agent": "committer", "nodes": ["n0"], "score": 0.5})
    assert raw.source == "committer" and json.loads(raw.text)["score"] == 0.5
    print("note store demo ok: add, items, str, snapshot, raw notes")


if __name__ == "__main__":
    demo()
