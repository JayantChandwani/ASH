"""The alignment model: entity encoder fθ + relation scorer
(docs/kg_v3_design.md §3).

fθ maps a local entity (name + context text) to a distribution over the
K global concepts; the scorer reads assigned concept pairs and predicts
the relation class. Four losses: entity contrastive/CE, pooled relational
consistency, anti-collapse uniformity, entropy annealing.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from global_alignment.relations import RELATIONS


def tokenize(text: str) -> list[int]:
    """Whitespace hashing into a small fixed vocab (deterministic, no
    pretraining weights — this is a tiny alignment model)."""
    h = lambda w: abs(hash(w.lower())) % 500 + 1
    return [h(t) for t in text.split()][:32]


class EntityEncoder(nn.Module):
    """fθ: (name + context) tokens → logits over K global concepts."""

    def __init__(self, k: int = 128, d: int = 64, vocab: int = 2048):
        super().__init__()
        self.embed = nn.Embedding(vocab, d, padding_idx=0)
        self.proj = nn.Sequential(
            nn.Linear(d, d), nn.Tanh(), nn.Linear(d, k))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens)                       # [B, T, d]
        pooled = x.mean(dim=1)                       # mean pool
        return self.proj(pooled)                     # [B, K] logits


class RelationScorer(nn.Module):
    """P(r | concept_s, concept_o): MLP over concept-pair vectors."""

    def __init__(self, d: int = 64, n_relations: int = len(RELATIONS)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * d, 64), nn.ReLU(), nn.Linear(64, n_relations))

    def forward(self, g_s: torch.Tensor, g_o: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([g_s, g_o], dim=-1))


def tokens_of(text: str, max_len: int = 16) -> torch.Tensor:
    from global_alignment.model import tokenize
    ids = tokenize(text)[:max_len] or [0]
    return torch.tensor(ids + [0] * (max_len - len(ids))).unsqueeze(0)


def loss_unif(vectors: torch.Tensor) -> torch.Tensor:
    """Anti-collapse: encourage uniform spread of placed vectors (the FedE
    mush lesson as an explicit term)."""
    if vectors.size(0) < 2:
        return vectors.new_tensor(0.0)
    normed = F.normalize(vectors, dim=1)
    sim = normed @ normed.T
    off = sim[~torch.eye(sim.size(0), dtype=torch.bool)]
    return off.mean()                                 # mean pairwise cos: lower = better


def entropy_bonus(q: torch.Tensor, target_entropy: float = 0.5) -> torch.Tensor:
    """Entropy annealing: round-0 assignments stay exploratory (add this),
    then anneal target entropy toward ~0 as evidence accumulates."""
    p = torch.softmax(q, dim=-1)
    ent = -(p * torch.log(p + 1e-9)).sum(dim=-1).mean()
    max_ent = math.log(q.size(-1))
    return (max_ent - ent) / max_ent - target_entropy


def demo():
    """Tiny federation: two agents, different local names for the same
    reality; joint training (L_entity anchors + L_relation) must map them
    to the SAME concept and predict the relation."""
    torch.manual_seed(0)
    from global_alignment.relations import Relation

    enc_a, enc_b = EntityEncoder(k=8, d=16), EntityEncoder(k=8, d=16)
    scorer = RelationScorer(d=16, n_relations=10)
    G = torch.randn(8, 16)                             # concept table (server)
    r_requires = RELATIONS.index(Relation.REQUIRES)

    params = list(enc_a.parameters()) + list(enc_b.parameters()) \
        + list(scorer.parameters())
    opt = torch.optim.Adam(params, lr=1e-2)

    def q_of(enc, name):
        return enc(tokens_of(name))                    # [1, K] logits

    first = None
    for step in range(300):
        loss = 0.0
        for name, concept_idx, rel_name, obj_c in (
                ("low_battery", 0, "REQUIRES", 1),
                ("low_battery", 0, "CAUSES", 2),
                ("low_power", 0, "REQUIRES", 1)):
            enc = enc_a if name == "low_battery" else enc_b
            q = enc(tokens_of(name))                   # [1, K]
            # entity loss: both agents must map their entity to C0
            loss = loss + F.cross_entropy(q, torch.tensor([concept_idx]))
            # relation loss: placed concept pair must predict the relation
            g_s = q.softmax(-1) @ G
            g_o = G[torch.tensor([obj_c])]
            r_idx = RELATIONS.index(Relation(rel_name))
            loss = loss + F.cross_entropy(scorer(g_s, g_o),
                                          torch.tensor([r_idx]))
        if step == 0:
            first = float(loss)
        opt.zero_grad(); loss.backward(); opt.step()
        last = float(loss)

    # verify: both agents' entities map to the same concept (argmax)
    qa = q_of(enc_a, "low_battery").argmax(-1).item()
    qb = q_of(enc_b, "low_power").argmax(-1).item()
    assert qa == qb == 0, (qa, qb)
    assert last < first, (first, last)
    print(f"model demo ok: joint loss {first:.3f} -> {last:.3f}; "
          f"low_battery -> C{qa}, low_power -> C{qb} (agreement)")


if __name__ == "__main__":
    demo()
