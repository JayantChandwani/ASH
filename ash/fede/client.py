"""Federated client: thin FL wrapper around a client's KnowledgeGraph.

All knowledge state (entities, triples, TransE) lives in the ``kg``. The
client only performs the federated round steps. Relations and triples never
leave; the uplink payload is ``kg.entity_rows()`` — owned entity vectors only.
"""
from __future__ import annotations

import torch

from ash.knowledge import KnowledgeGraph
from ash.hemac.strategy import LEXICON


class FedClient:
    """One agent's federated client."""

    def __init__(self, name: str, kg: KnowledgeGraph):
        self.name = name
        self.kg = kg

    @property
    def concepts(self) -> list[str]:
        """Entities this client owns (server registry input)."""
        return self.kg.entities

    def pull(self, E_g, registry, R_lex=None) -> None:
        self.kg.pull(E_g, registry, R_lex)

    def train(self, epochs: int = 5) -> list[float]:
        return self.kg.train(epochs=epochs)

    def contribute(self) -> dict[str, torch.Tensor]:
        return self.kg.entity_rows()

    def contribute_lexicon(self) -> dict[str, torch.Tensor]:
        """Uplink of shared strategic verb rows (the only relations that leave)."""
        return self.kg.lexicon_rows(LEXICON)
