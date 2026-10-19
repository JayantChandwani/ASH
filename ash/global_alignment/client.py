from __future__ import annotations

from collections.abc import Callable, Iterable

import torch

from ash.fl.client import FLClient
from ash.global_alignment.relations import RELATIONS
from ash.kg import KGStore, Triple
from ash.logger import get_logger

log = get_logger(__name__)

_REL_INDEX = {r.name: i for i, r in enumerate(RELATIONS)}


class AlignmentClient(FLClient):

    def __init__(self, name: str, store: KGStore,
                 encode_fn: Callable[[list[str]], dict[str, torch.Tensor]]):
        self.name = name
        self.store = store
        self.encode_fn = encode_fn
        self._enc_cache: dict[str, torch.Tensor] = {}
        self.prototypes: torch.Tensor | None = None  # broadcast copy, frozen
        self.labels: list[str] = []
        self.glosses: list[str] = []
        self.relation_matrices: dict[int, torch.Tensor] = {}
        self._asserted: set[tuple[str, str, str]] = {t.key() for t in store.triples}
        self._retracted: set[tuple[str, str, str]] = set()
        self._sent_words: set[str] = set()

    def _encode(self, name: str) -> torch.Tensor:
        if name not in self._enc_cache:
            self._enc_cache[name] = self.encode_fn([name])[name]
        return self._enc_cache[name]

    def fit(self, *args, **kwargs) -> list[float]:
        return []

    def _gloss(self, name: str) -> str:
        roles = ([f"subject of {t.predicate}" for t in self.store.triples
                  if t.subject == name]
                 + [f"object of {t.predicate}" for t in self.store.triples
                    if t.object == name])
        return f"{name} ({'; '.join(roles)})" if roles else name

    def record(self, added: Iterable[Triple], removed: Iterable[Triple]) -> None:
        removed, added = list(removed), list(added)
        self.store.remove(removed)
        self.store.add(added)
        for t in removed:
            if t.key() in self._asserted:
                self._asserted.discard(t.key())
            else:
                self._retracted.add(t.key())
        for t in added:
            if t.key() in self._retracted:
                self._retracted.discard(t.key())
            else:
                self._asserted.add(t.key())

    def send(self) -> dict:
        fresh = [e for e in self.store.entities if e not in self._sent_words]
        self._sent_words.update(fresh)
        entities = [(e, self._encode(e), self._gloss(e)) for e in fresh]
        asserted = [(s, _REL_INDEX[p], o)
                    for s, p, o in sorted(self._asserted) if p in _REL_INDEX]
        retracted = [(s, _REL_INDEX[p], o)
                     for s, p, o in sorted(self._retracted) if p in _REL_INDEX]
        log.debug("%s send: %d new words, %d asserted, %d retracted",
                  self.name, len(entities), len(asserted), len(retracted))
        self._asserted.clear()
        self._retracted.clear()
        return {"source": self.name, "entities": entities,
                "asserted": asserted, "retracted": retracted}

    def receive(self, message: dict) -> None:
        self.prototypes = message["prototypes"].detach().clone()
        self.labels = list(message["labels"])
        self.glosses = list(message["glosses"])
        self.relation_matrices = {r: G.detach().clone()
                                  for r, G in message["relation_matrices"].items()}

    def render(self, slot: int) -> str | None:
        if self.prototypes is None or not (0 <= slot < len(self.labels)):
            return None
        target = self.prototypes[slot]
        best, best_d = None, float("inf")
        for e in self.store.entities:
            v = self._encode(e)
            d = float(1 - (v @ target) / (torch.norm(v) * torch.norm(target) + 1e-9))
            if d < best_d:
                best, best_d = e, d
        return best
