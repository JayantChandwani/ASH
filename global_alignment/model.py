"""kg-v3 alignment model — FIRST DRAFT (simplified per review).

Only two losses, as designed:
  L_entity   : local entity → correct global concept (anchors / pseudo-pairs)
  L_relation : pooled relational consistency P(r | q_s, q_o)

Deferred to later drafts: anti-collapse uniformity, entropy annealing,
confidence weighting (confidence currently adds no signal — same holds in
FedE; revisit when H3-v2 fusion experiments need it).
"""
from __future__ import annotations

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

    def __init__(self, d: int = 64, n_relations: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * d, 64), nn.ReLU(), nn.Linear(64, n_relations))

    def forward(self, g_s: torch.Tensor, g_o: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([g_s, g_o], dim=-1))


def tokens_of(text: str, max_len: int = 16) -> torch.Tensor:
    from global_alignment.model import tokenize
    ids = tokenize(text)[:max_len] or [0]
    return torch.tensor(ids + [0] * (max_len - len(ids))).unsqueeze(0)


def demo():
    """Tiny federation: two agents, different local names, one reality.
    ONLY L_entity + L_relation: both agents' low-battery concepts must map
    to the same global row, and the scorer must predict the relation."""
    torch.manual_seed(0)
    from global_alignment.relations import Relation

    enc_a = EntityEncoder(k=8, d=16)
    enc_b = EntityEncoder(k=8, d=16)
    scorer = RelationScorer(d=16, n_relations=10)
    G = torch.randn(8, 16)                             # concept table (server)
    opt = torch.optim.Adam(list(enc_a.parameters()) + list(enc_b.parameters())
                           + list(scorer.parameters()), lr=1e-2)

    triples = [                                        # mapped (attached) facts
        ("low_battery", 0, "REQUIRES", 1, "A"),
        ("low_battery", 0, "CAUSES", 2, "A"),
        ("low_power", 0, "REQUIRES", 1, "B"),
    ]
    first = last = None
    for step in range(300):
        loss = 0.0
        for subj, s_concept, rel, o_concept, client in triples:
            enc = enc_a if client == "A" else enc_b
            q = enc(tokens_of(subj))                   # [1, K]
            g_s = q.softmax(-1) @ G                    # placed concept vector
            g_o = G[o_concept].unsqueeze(0)
            r_idx = RELATIONS.index(Relation(rel))
            loss = loss + F.cross_entropy(scorer(g_s, g_o),
                                          torch.tensor([r_idx]))
            # L_entity: both agents' low-battery concept maps to C0
            loss = loss + F.cross_entropy(q, torch.tensor([s_concept]))
        if step == 0:
            first = float(loss)
        opt.zero_grad(); loss.backward(); opt.step()
        last = float(loss)

    qa = enc_a(tokens_of("low_battery")).argmax(-1).item()
    qb = enc_b(tokens_of("low_power")).argmax(-1).item()
    assert qa == qb == 0, (qa, qb)
    assert last < first, (first, last)
    print(f"model demo ok (L_entity + L_relation only): "
          f"{first:.3f} -> {last:.3f}; low_battery -> C{qa} = low_power -> C{qb}")


if __name__ == "__main__":
    demo()
