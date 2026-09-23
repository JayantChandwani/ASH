"""The kg-v3 sync loop (docs/kg_v3_design.md §4): E/M coordinate descent.

Server side: anonymous concept table + relation scorer + belief store.
Client side: per-agent encoder mapping local entities into the global
frame (weights never leave the client). Each sync round:
  1. clients map local entities -> attachments, submit mapped triples
  2. server appends evidence, truth-discovers, refits table + scorer
  3. clients re-fit their mapper against the updated frame
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from global_alignment.beliefs import BeliefStore
from global_alignment.concepts import ConceptTable
from global_alignment.model import (EntityEncoder, RelationScorer, tokens_of,
                                    loss_unif)
from global_alignment.relations import RELATIONS, Relation, Relation


class GlobalFrame:
    """Server-side: anonymous concept table + relation scorer + beliefs."""

    def __init__(self, k: int = 64, d: int = 32, fusion: str = "truth"):
        self.concepts = ConceptTable(k=k, d=d, seed=0)
        self.scorer = RelationScorer(d=d, n_relations=len(RELATIONS))
        self.beliefs = BeliefStore(policy=fusion)
        self.d = d

    def ingest(self, mapped: list[tuple[int, str, int, str, float]]) -> None:
        """Mapped triples: (concept_s_idx, relation_class, concept_o, source,
        confidence) — the only thing that leaves a client."""
        for s, r, o, source, conf in mapped:
            self.beliefs.add(s, r, o, source, conf)

    def refit(self, epochs: int = 30, lr: float = 1e-2) -> float:
        """M-step: re-fit the scorer on the belief-fused stream; nudge the
        concept rows of the heads toward their fused objects."""
        fused = self.beliefs.fuse()
        facts = [(s, r, int(o), c) for (s, r), (o, c) in fused.items()
                 if c > 0.5]
        if not facts:
            return 0.0
        opt = torch.optim.Adam(self.scorer.parameters(), lr=lr)
        first, last = None, None
        for ep in range(epochs):
            losses = []
            for s, r, o, c in facts:
                g_s = self.concepts.get(s)
                g_o = self.concepts.get(o)
                logits = self.scorer(g_s.unsqueeze(0), g_o.unsqueeze(0))
                target = torch.tensor([RELATIONS.index(Relation(r))])
                losses.append(F.cross_entropy(logits, target))
                if ep == 0:
                    first = float(losses[0])
            opt.zero_grad()
            (losses[0] if len(losses) == 1 else torch.stack(losses).mean()).backward()
            opt.step()
            last = float(losses[0])
        return first, last

    def query(self, concept: int, top_k: int = 5) -> list[tuple[int, float]]:
        """RQ-3 retrieval: facts around a concept, ranked by scorer fit."""
        g = self.concepts.get(concept)
        scores = []
        for (s, r), (o, conf) in self.beliefs.fuse().items():
            if s == concept:
                logits = self.scorer(g.unsqueeze(0),
                                     self.concepts.get(o).unsqueeze(0))
                fit = float(torch.softmax(logits, -1)[0,
                                RELATIONS.index(Relation(r))])
                scores.append((o, fit * conf))
        return sorted(scores, key=lambda kv: -kv[1])[:top_k]


class LocalMapper:
    """Per-client alignment encoder (weights stay on the client)."""

    def __init__(self, client: str, k: int = 64, d: int = 32, lr: float = 1e-2):
        self.client = client
        self.encoder = EntityEncoder(k=k, d=d)
        self.opt = torch.optim.Adam(self.encoder.parameters(), lr=lr)

    def fit(self, placements: list[tuple[str, int]],
            frame: GlobalFrame, epochs: int = 20) -> float:
        """Anchor/placement training: local entity descriptions → their
        assigned global rows. Returns the final loss."""
        first = None
        for ep in range(epochs):
            losses = []
            for name, concept_idx in placements:
                q = self.encoder(tokens_of(name))
                losses.append(F.cross_entropy(q, torch.tensor([concept_idx])))
            loss = losses[0] if len(losses) == 1 else torch.stack(losses).mean()
            if first is None:
                first = float(loss)
            self.opt.zero_grad(); loss.backward(); self.opt.step()
        return first, float(loss)


def demo():
    """Integration demo: two clients with disjoint vocabularies describe the
    same reality; through the sync loop both map to one global concept, the
    server fuses their evidence, and the frame answers a query."""
    torch.manual_seed(0)
    frame = GlobalFrame(k=16, d=16)
    mappers = {"A": LocalMapper("A", k=16, d=16),
               "B": LocalMapper("B", k=16, d=16)}
    c0 = frame.concepts.mint(torch.zeros(16))         # C0: protocol anchor row

    placements = {"A": [("low_battery", c0)],
                  "B": [("low_power", c0)]}
    mapped_a = [(c0, "ASSOCIATED_WITH", c0, "A", 0.9)]
    mapped_b = [(c0, "CAUSES", c0, "B", 0.9)]

    for client, pairs in placements.items():
        first, last = mappers[client].fit(pairs, frame, epochs=20)
    frame.ingest(mapped_a + mapped_b)
    first_refit, last_refit = frame.refit(epochs=30)

    qa = mappers["A"].encoder(tokens_of("low_battery")).argmax(-1).item()
    qb = mappers["B"].encoder(tokens_of("low_power")).argmax(-1).item()
    assert qa == qb == c0, (qa, qb, c0)
    hits = frame.query(c0)
    assert hits, "query returned nothing"
    print(f"sync demo ok: both clients aligned to C{qa}; query hits={hits}")


if __name__ == "__main__":
    demo()
