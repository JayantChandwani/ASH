from __future__ import annotations

from collections.abc import Callable, Iterable

import torch

from ash.fl.client import FLClient
from ash.global_alignment.relations import RELATIONS
from ash.kg import KGStore, Triple
from ash.logger import get_logger

log = get_logger(__name__)

Encoder = Callable[[list[str]], dict[str, torch.Tensor]]


class AlignmentClient(FLClient):

    def __init__(self, name: str, store: KGStore, encode_fn: Encoder,
                 relations: tuple | None = None, exact_names: bool = False):
        self.name = name
        self.store = store
        self.encode_fn = encode_fn
        self.exact_names = exact_names
        self.relations = tuple(relations) if relations else RELATIONS
        self.relation_index = {r.name: i for i, r in enumerate(self.relations)}
        self._embeddings: dict[str, torch.Tensor] = {}
        self._pending: set[tuple[str, str, str]] = {t.key() for t in store.triples}
        self._sent_words: set[str] = set()

    def fit(self, *args, **kwargs) -> list[float]:
        return []

    def receive(self, message: dict) -> None:
        return None

    def record(self, added: Iterable[Triple], replaced: Iterable[Triple]) -> None:
        added, replaced = list(added), list(replaced)
        self.store.remove(replaced)
        self.store.add(added)
        self._pending.difference_update(t.key() for t in replaced)
        self._pending.update(t.key() for t in added)

    def send(self) -> dict:
        words = [e for e in self.store.entities if e not in self._sent_words]
        self._sent_words.update(words)
        current = {t.key() for t in self.store.triples}
        asserted = [(s, self.relation_index[p], o) for s, p, o in sorted(self._pending)
                    if p in self.relation_index and (s, p, o) in current]
        self._pending.clear()
        log.debug("%s send: %d new words, %d asserted", self.name, len(words), len(asserted))
        return {"source": self.name,
                "entities": [(w, None if self.exact_names else self._embed(w)) for w in words],
                "asserted": asserted}

    def _embed(self, name: str) -> torch.Tensor:
        if name not in self._embeddings:
            self._embeddings[name] = self.encode_fn([name])[name]
        return self._embeddings[name]
