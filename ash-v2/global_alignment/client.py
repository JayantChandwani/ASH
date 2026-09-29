"""Federated alignment client: words + embeddings up, labels down.

No trainable weights. The client embeds its entities (frozen injected
encoder), ships them with local words + glosses, and renders the server's
slots back into local vocabulary. Consensus lives in the server's
ConceptStore, not in per-client heads.
"""
from __future__ import annotations

from collections.abc import Callable

import torch

from ash.fl.client import FLClient
from ash.global_alignment.relations import RELATIONS
from ash.kg import KGStore
from ash.logger import get_logger

log = get_logger(__name__)

_REL_INDEX = {r: i for i, r in enumerate(RELATIONS)}


class AlignmentClient(FLClient):
    """One agent's alignment client (extract locally, ground globally)."""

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

    def _encode(self, name: str) -> torch.Tensor:
        if name not in self._enc_cache:
            self._enc_cache[name] = self.encode_fn([name])[name]
        return self._enc_cache[name]

    def fit(self, *args, **kwargs) -> list[float]:
        """No-op (FLClient compat): extraction populates the store, grounding
        happens server-side. Returns no losses."""
        return []

    def _gloss(self, name: str) -> str:
        """Role summary from local triples (free, no LLM call)."""
        roles = ([f"subject of {t.predicate}" for t in self.store.triples
                  if t.subject == name]
                 + [f"object of {t.predicate}" for t in self.store.triples
                    if t.object == name])
        return f"{name} ({'; '.join(roles)})" if roles else name

    def send(self) -> dict:
        """Entities (name + embedding + gloss) and triples (names + rel idx)."""
        entities = [(e, self._encode(e), self._gloss(e))
                    for e in self.store.entities]
        triples = [(t.subject, _REL_INDEX[t.predicate], t.object)
                   for t in self.store.triples if t.predicate in _REL_INDEX]
        log.debug("%s send: %d entities, %d/%d triples mappable",
                  self.name, len(entities), len(triples), len(self.store.triples))
        return {"source": self.name, "entities": entities, "triples": triples}

    def receive(self, frame: dict) -> None:
        """Adopt the server frame (prototypes + labels + matrices, frozen)."""
        self.prototypes = frame["prototypes"].detach().clone()
        self.labels = list(frame["labels"])
        self.glosses = list(frame["glosses"])
        self.relation_matrices = {r: G.detach().clone()
                                  for r, G in frame["relation_matrices"].items()}

    def render(self, slot: int) -> str | None:
        """Slot -> nearest local word (None when the concept is novel here)."""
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
