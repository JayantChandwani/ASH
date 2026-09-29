"""Federated client: thin FL wrapper around a client's KnowledgeGraph.

All knowledge state (entities, triples, TransE) lives in the ``kg``. The
client only performs the federated round steps. Relations and triples never
leave; the uplink payload is ``kg.entity_rows()`` — owned entity vectors only.

Implements ``ash.fl.client.FLClient`` (``fit``/``send``/``receive``). The
older ``pull``/``train``/``contribute`` names are kept as thin aliases —
``fede/simulation.py`` and the HeMAC runner use them.
"""
from __future__ import annotations

from typing import Any

import torch

from ash.fl.client import FLClient
from ash.knowledge import KnowledgeGraph
from ash.hemac.strategy import LEXICON


class FedClient(FLClient):
    """One agent's federated client."""

    def __init__(self, name: str, kg: KnowledgeGraph):
        self.name = name
        self.kg = kg

    @property
    def concepts(self) -> list[str]:
        """Entities this client owns (server registry input)."""
        return self.kg.entities

    def receive(self, message: Any) -> None:
        """Adopt a server broadcast: ``(E_g, registry)`` or ``(E_g, registry, R_lex)``."""
        if len(message) == 3:
            E_g, registry, R_lex = message
        else:
            E_g, registry, R_lex = message[0], message[1], None
        self.pull(E_g, registry, R_lex)

    def fit(self, epochs: int = 5, *args: Any, **kwargs: Any) -> list[float]:
        """Local TransE training; returns per-epoch losses (may be empty)."""
        return self.train(epochs=epochs)

    def send(self) -> dict[str, torch.Tensor]:
        """Uplink payload: one row per owned, registered entity."""
        return self.contribute()

    def pull(self, E_g: torch.Tensor, registry: dict | None = None,
             R_lex: dict[str, torch.Tensor] | None = None) -> None:
        """Adopt the broadcast geometry (unpacked form also accepted)."""
        if registry is None:
            E_g, registry = E_g
        self.kg.pull(E_g, registry, R_lex)

    def train(self, epochs: int = 5) -> list[float]:
        return self.kg.train(epochs=epochs)

    def contribute(self) -> dict[str, torch.Tensor]:
        return self.kg.entity_rows()

    def contribute_lexicon(self) -> dict[str, torch.Tensor]:
        """Uplink of shared strategic verb rows (the only relations that leave)."""
        return self.kg.lexicon_rows(LEXICON)
