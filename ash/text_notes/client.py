from __future__ import annotations

from typing import Any

from ash.fl.client import FLClient
from ash.text_notes.store import NoteStore


class NotesClient(FLClient):

    def __init__(self, name: str, store: NoteStore):
        self.name = name
        self.store = store
        self._sent = 0

    def fit(self, *args: Any, **kwargs: Any) -> list[float]:
        return []

    def send(self) -> dict:
        fresh = self.store.items[self._sent:]
        self._sent += len(fresh)
        return {"source": self.name, "notes": [n.text for n in fresh]}

    def receive(self, message: Any) -> None:
        return None
