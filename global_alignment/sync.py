"""kg-v3 convergence core — v1 minimal (per review).

Alignment is the only mechanism; retrieval is deferred. Two pieces:
  GlobalFrame — the shared geometry: concept rows G (trained) + relation
                scorer, fitted on pooled mapped triples from all clients.
  LocalMapper — per-client encoder: (entity name + local relational
                context) → placed vector in the shared space; weights
                never leave the client.

Losses (first draft): L_entity (anchor assignments) + L_relation (pooled
P(r | placed_s, G_o)). Everything else deferred.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from global_alignment.model import EntityEncoder, RelationScorer, tokens_of
from global_alignment.relations import RELATIONS, Relation


class GlobalFrame(nn.Module):
    """The shared geometry: concept rows + relation scorer."""

    def __init__(self, k: int = 64, d: int = 32):
        super().__init__()
        self.G = nn.Parameter(torch.randn(k, d) * 0.3)
        self.scorer = RelationScorer(d=d, n_relations=len(RELATIONS))

    def fit(self, mapped: list[tuple[int, int, int]],
            epochs: int = 300, lr: float = 1e-2) -> float:
        """Train table + scorer on pooled mapped triples
        (concept_s_idx, relation_class, concept_o_idx) — batched."""
        s_idx = torch.tensor([m[0] for m in mapped])
        r_idx = torch.tensor([m[1] for m in mapped])
        o_idx = torch.tensor([m[2] for m in mapped])
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        first = last = None
        for ep in range(epochs):
            logits = self.scorer(self.G[s_idx], self.G[o_idx])   # [N, R]
            loss = F.cross_entropy(logits, r_idx)
            if first is None:
                first = float(loss)
            opt.zero_grad(); loss.backward(); opt.step()
            last = float(loss)
        return first, last


class LocalMapper:
    """Per-client encoder: local entity (name + relational context) →
    placed vector; trained on anchor assignments only."""

    def __init__(self, client: str, k: int = 64, d: int = 32, lr: float = 1e-2):
        self.client = client
        self.encoder = EntityEncoder(k=k, d=d)
        self.opt = torch.optim.Adam(self.encoder.parameters(), lr=lr)

    def fit(self, placements: list[tuple[str, int]], epochs: int = 200) -> float:
        first = last = None
        for ep in range(epochs):
            losses = []
            for desc, concept_idx in placements:
                q = self.encoder(tokens_of(desc))
                losses.append(F.cross_entropy(q, torch.tensor([concept_idx])))
            loss = losses[0] if len(losses) == 1 else torch.stack(losses).mean()
            if first is None:
                first = float(loss)
            self.opt.zero_grad(); loss.backward(); self.opt.step()
            last = float(loss)
        return first, last

    def place(self, desc: str, G: torch.Tensor) -> torch.Tensor:
        """Soft placement into the (frozen) frame snapshot."""
        return self.encoder(tokens_of(desc)).softmax(-1) @ G
