"""Federated alignment server: anonymous concepts + scorer + beliefs + relation frames.

Holds K concept rows (trained here — never names), an MLP scorer
``P(relation | concept_s, concept_o)`` over the fixed global relations, the
evidence log behind the global KG (majority vote per subject/relation), and
the relation matrices ``G[r]`` (K×K running mean of submitted expected
edges): the interpretable global structure clients refine against.
Receives expected edges over opaque indices; broadcasts the frame
(table + scorer + matrices) that clients place against.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ash.fl.server import FLServer
from ash.global_alignment.relations import RELATIONS
from ash.logger import get_logger

log = get_logger(__name__)


class AlignmentServer(FLServer):
    """Shared concept table + relation scorer + evidence beliefs (M-step)."""

    def __init__(self, n_concepts: int = 8, concept_dim: int = 32, lr: float = 1e-2):
        self.n_concepts = n_concepts
        self.concept_dim = concept_dim
        self.concept_table = nn.Parameter(torch.randn(n_concepts, concept_dim) * 0.5)
        self.scorer = nn.Sequential(nn.Linear(2 * concept_dim, 64), nn.ReLU(),
                                    nn.Linear(64, len(RELATIONS)))
        self.opt = torch.optim.Adam(
            [self.concept_table] + list(self.scorer.parameters()), lr=lr)
        self.evidence: list[tuple[str, int, int, int]] = []  # (source, s, r, o)
        self.relation_sums: dict[int, torch.Tensor] = {}   # r -> KxK edge-mass sum
        self.relation_counts: dict[int, int] = {}          # r -> edges averaged

    def relation_matrices(self) -> dict[int, torch.Tensor]:
        """Running-mean expected edge per relation (the interpretable structure)."""
        return {r: (self.relation_sums[r] / self.relation_counts[r]).clone()
                for r in self.relation_sums}

    def aggregate(self, contributions: list[dict], server_epochs: int = 5) -> dict:
        """Log evidence, fold edges into matrices, refit table + scorer (M-step).

        discrete votes for beliefs use each edge's mode; table/scorer
        training uses the full soft marginals (placed vectors), so learning
        stays soft while voting stays crisp.
        """
        pooled = []
        for payload in contributions:
            for r, E in payload.get("edges", []):
                E = E.detach()
                if r not in self.relation_sums:
                    self.relation_sums[r] = torch.zeros_like(E)
                    self.relation_counts[r] = 0
                n = self.relation_counts[r]
                self.relation_sums[r] = self.relation_sums[r] + E
                self.relation_counts[r] = n + 1
                pooled.append((r, E))
                mode_s, mode_o = int(E.sum(1).argmax()), int(E.sum(0).argmax())
                self.evidence.append((payload.get("source", "?"), mode_s, r, mode_o))
        if pooled:
            r_idx = torch.tensor([r for r, _ in pooled])
            for _ in range(server_epochs):
                placed_s = torch.stack([(E.sum(1) @ self.concept_table)
                                        for _, E in pooled])
                placed_o = torch.stack([(E.sum(0) @ self.concept_table)
                                        for _, E in pooled])
                loss = F.cross_entropy(
                    self.scorer(torch.cat([placed_s, placed_o], dim=-1)), r_idx)
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
            log.debug("aggregate: %d edges, %d evidence, relation loss %.4f",
                      len(pooled), len(self.evidence), float(loss.detach()))
        return self.broadcast()

    def broadcast(self) -> dict:
        """Frame clients place against: table + scorer + matrices + constants."""
        return {"concept_table": self.concept_table.detach().clone(),
                "scorer": {k: v.detach().clone()
                           for k, v in self.scorer.state_dict().items()},
                "relation_matrices": self.relation_matrices(),
                "n_concepts": self.n_concepts,
                "relations": list(RELATIONS)}

    def belief(self, s_idx: int, r_idx: int) -> tuple[int | None, float]:
        """Majority-vote object for ``(subject, relation)`` + agreement fraction."""
        votes = [o for _, s, r, o in self.evidence if s == s_idx and r == r_idx]
        if not votes:
            return None, 0.0
        top = max(set(votes), key=votes.count)
        return top, votes.count(top) / len(votes)
