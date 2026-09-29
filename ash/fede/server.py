"""Federated server: global concept registry + entity-embedding aggregation.

The server never sees a triple or a relation — only latent vectors aligned by
exact concept string (FedE, IJCKG 2021).

Implements ``ash.fl.server.FLServer`` (``aggregate``/``broadcast``).
``register`` and the strategic-lexicon second channel are FedE-specific and
stay here, outside the generic interface.
"""
from __future__ import annotations

import torch

from ash.fl.server import FLServer


class FedServer(FLServer):
    """Global concept registry + entity table (+ optional strategic lexicon).

    Stores no triples. Relations never leave clients except the fixed
    strategic lexicon (see hemac/strategy.py), aggregated here mean-over-owners
    exactly like entity rows (FedR-style relation aggregation).
    """

    def __init__(self, hidden_dim: int = 32, gamma: float = 8.0, epsilon: float = 2.0):
        self.registry: dict[str, int] = {}
        self.E_g = torch.zeros(0, hidden_dim)
        self.embedding_range = (gamma + epsilon) / hidden_dim
        self.R_lex: dict[str, torch.Tensor] = {}   # empty unless share_lexicon

    def register(self, concepts) -> None:
        """Append unseen concepts; new rows uniform-initialised."""
        for c in concepts:
            if c not in self.registry:
                row = torch.empty(1, self.E_g.size(1)).uniform_(
                    -self.embedding_range, self.embedding_range)
                self.registry[c] = self.E_g.size(0)
                self.E_g = torch.cat([self.E_g, row])

    def broadcast(self) -> tuple[torch.Tensor, dict[str, int]]:
        """Downlink: the global entity table and the concept->id mapping."""
        return self.E_g.clone(), dict(self.registry)

    def broadcast_lexicon(self) -> dict[str, torch.Tensor]:
        """Downlink for the shared strategic lexicon (empty when not sharing)."""
        return dict(self.R_lex)

    def aggregate(self, contributions: list[dict[str, torch.Tensor]],
                  lexicon: list[dict[str, torch.Tensor]] | None = None) -> None:
        """FedE formula: per entity, mean over the clients that own it.

        ``contributions[i][concept]`` is client i's row for that concept
        (its frequency mask is implicit: owning = present in the dict).
        ``lexicon`` (optional): per-client lexicon relation rows, aggregated
        by the same mean-over-owners formula.
        """
        self.register(c for contrib in contributions for c in contrib)
        for concept in self.registry:
            rows = [contrib[concept] for contrib in contributions if concept in contrib]
            if rows:
                self.E_g[self.registry[concept]] = torch.stack(rows).mean(dim=0)
        if lexicon:
            for name in {p for c in lexicon for p in c}:
                rows = [c[name] for c in lexicon if name in c]
                self.R_lex[name] = torch.stack(rows).mean(dim=0)
