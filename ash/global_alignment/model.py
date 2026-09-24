"""kg-v3: global alignment — one global PyTorch module (v1).

Parts: concept rows (trainable), feature encoder (frozen MiniLM +
trainable head), relation scorer (MLP). One `losses()` computing all
loss terms, one `step()` doing one gradient update, one `fit()` loop.

Deferred by design (add only when tests demand): beliefs/evidence,
server-side retrieval, entropy annealing, DP.
"""
from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
from torch import nn

from ash.global_alignment.relations import RELATIONS, Relation

logger = logging.getLogger("global_alignment")

_ST = None


def _sentence_model():
    global _ST
    if _ST is None:
        from sentence_transformers import SentenceTransformer
        _ST = SentenceTransformer("all-MiniLM-L6-v2")
    return _ST


def embed(text: str) -> torch.Tensor:
    """Frozen sentence embedding (384-d for MiniLM). Routed through numpy
    so the tensor is a normal autograd tensor, and kept batched because
    torch 2.13 mis-shapes Linear gradients for 1-D inputs."""
    with torch.no_grad():
        v = _sentence_model().encode([text], convert_to_numpy=True)
    return torch.from_numpy(v[0].copy()).float()                # [384] 1-D


class GlobalAligner(nn.Module):
    """Concept rows + feature-encoder head + relation scorer, and the
    pre-defined train functions over the three loss groups."""

    def __init__(self, k: int = 64, d: int = 32, lr: float = 1e-3):
        super().__init__()
        self.concept_vectors = nn.Parameter(torch.randn(k, d) * 0.5)
        self.head = nn.Sequential(
            nn.Linear(384, 384), nn.ReLU(), nn.Linear(384, k))
        self.scorer = nn.Sequential(
            nn.Linear(2 * d, 64), nn.ReLU(), nn.Linear(64, len(RELATIONS)))
        self.opt = torch.optim.Adam(self.parameters(), lr=lr)
        self.balance_weight = 0.05
        self.diversity_weight = 0.1
        self.uniformity_weight = 0.2
        self.entropy_weight = 0.05
        self.entropy_target = 1.0        # anneal toward ~0.2 as training matures

    # -- forward ------------------------------------------------------------
    def embed(self, text: str) -> torch.Tensor:
        """Cached: repeated sync rounds must not re-encode every text."""
        cache = getattr(self, "_embed_cache", None)
        if cache is None:
            self._embed_cache = cache = {}
        if text not in cache:
            cache[text] = embed(text)
        return cache[text]

    def logits(self, text: str) -> torch.Tensor:
        """Entity text → [1, K] concept logits."""
        return self.head(self.embed(text).unsqueeze(0))

    def place(self, text: str) -> torch.Tensor:
        """Soft placement: [1, K] distribution @ rows → [1, d] vector."""
        return self.logits(text).softmax(-1) @ self.concept_vectors

    def predict_relation(self, concept_s: int, concept_o: int) -> str:
        pair = torch.cat([self.concept_vectors[concept_s].unsqueeze(0),
                          self.concept_vectors[concept_o].unsqueeze(0)], dim=-1)
        logits = self.scorer(pair)
        return RELATIONS[int(logits.argmax(-1))]

    # -- losses (one function — the whole objective) --------------------------
    def losses(self, anchors: list[tuple[str, int]],
               mapped: list[tuple[str, str, Relation, int]]) -> dict[str, torch.Tensor]:
        """anchors: [(text, concept_idx)] supervised entity assignments.
        mapped: [(client, subject_text, Relation, object_concept_idx)]
        pooled triples from all clients."""
        texts = [t for t, _ in anchors]
        targets = torch.tensor([c for _, c in anchors])

        E_anchor = torch.stack([self.embed(t).squeeze(0)
                                for t in texts])                            # [B, 384]
        L = self.head(E_anchor)                                             # [B, K]
        L_entity = F.cross_entropy(L, targets)

        placed = torch.stack([self.place(t).squeeze(0)
                              for _, t, _2, _ in mapped])                   # [N, d]
        obj_idx = torch.tensor([o for _, _, _, o in mapped])
        r_idx = torch.tensor([RELATIONS.index(r) for _, _, r, _ in mapped])
        g_s = placed
        g_o = self.concept_vectors[obj_idx]
        L_relation = F.cross_entropy(
            self.scorer(torch.cat([g_s, g_o], dim=-1)), r_idx)

        Q = L.softmax(-1)                                                  # [B, K]
        L_balance = F.mse_loss(Q.mean(0), torch.full_like(Q.mean(0),
                                                         1.0 / Q.size(1)))
        normed = F.normalize(self.concept_vectors, dim=1)
        sim = normed @ normed.T
        off = sim[~torch.eye(sim.size(0), dtype=torch.bool)]
        L_diversity = off.mean()

        # uniformity: placements of DIFFERENT entities in the batch must
        # not collapse together (the mush-attractor guard, restored on
        # experimental evidence)
        placed_norm = F.normalize(placed, dim=1)
        p_sim = placed_norm @ placed_norm.T
        p_off = p_sim[~torch.eye(p_sim.size(0), dtype=torch.bool)]
        L_uniformity = p_off.mean()

        q_probs = torch.softmax(L, dim=-1)
        h_mean = -(q_probs * torch.log(q_probs + 1e-9)).sum(-1).mean()
        max_ent = torch.log(torch.tensor(float(Q.size(1))))
        L_entropy = (max_ent - h_mean) / max_ent - self.entropy_target

        total = L_entity + L_relation + self.balance_weight * L_balance \
            + self.diversity_weight * L_diversity \
            + self.uniformity_weight * L_uniformity \
            + self.entropy_weight * L_entropy
        return {"total": total, "entity": L_entity, "relation": L_relation,
                "balance": L_balance, "diversity": L_diversity,
                "uniformity": L_uniformity, "entropy": L_entropy}

    # -- pre-defined train functions -----------------------------------------
    def step(self, anchors, mapped) -> dict[str, float]:
        losses = self.losses(anchors, mapped)
        self.opt.zero_grad()
        losses["total"].backward()
        self.opt.step()
        return {k: float(v) for k, v in losses.items()}

    def fit(self, anchors, mapped, epochs: int = 600,
            log_every: int = 100) -> None:
        for epoch in range(1, epochs + 1):
            losses = self.step(anchors, mapped)
            if epoch % log_every == 0 or epoch == 1:
                logger.info("epoch %4d: total %.4f | entity %.4f | "
                            "relation %.4f | balance %.4f | diversity %.4f",
                            epoch, losses["total"], losses["entity"],
                            losses["relation"], losses["balance"],
                            losses["diversity"])
