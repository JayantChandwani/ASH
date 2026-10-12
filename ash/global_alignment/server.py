from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ash.fl.server import FLServer
from ash.global_alignment.concepts import ConceptStore
from ash.global_alignment.relations import RELATIONS
from ash.logger import get_logger

log = get_logger(__name__)


@dataclass
class AlignmentConfig:
    attach_distance: float = 0.25
    scorer_learning_rate: float = 1e-2
    scorer_epochs: int = 5
    ppr_damping: float = 0.85
    ppr_iterations: int = 20


class AlignmentServer(FLServer):

    def __init__(self, cfg: AlignmentConfig | None = None):
        self.cfg = cfg or AlignmentConfig()
        self.concepts = ConceptStore(attach_distance=self.cfg.attach_distance)
        self.scorer: nn.Sequential | None = None  # lazy: dim known at first emb
        self.opt: torch.optim.Adam | None = None
        self.evidence: list[tuple[str, int, int, int]] = []  # (source, s, r, o)
        self._seen: set[tuple[str, int, int, int]] = set()
        self._known_words: dict[tuple[str, str], int] = {}  # (source, word) -> slot
        self.relation_sums: dict[int, torch.Tensor] = {}
        self.relation_counts: dict[int, int] = {}
        self.triples: list[tuple[int, int, int]] = []  # grounded (s, r, o)

    def _ensure_scorer(self, dim: int) -> tuple[nn.Sequential, torch.optim.Adam]:
        if self.scorer is None or self.opt is None:
            self.scorer = nn.Sequential(nn.Linear(2 * dim, 64), nn.ReLU(),
                                        nn.Linear(64, len(RELATIONS)))
            self.opt = torch.optim.Adam(self.scorer.parameters(),
                                       lr=self.cfg.scorer_learning_rate)
        return self.scorer, self.opt

    def relation_matrices(self) -> dict[int, torch.Tensor]:
        return {r: (self.relation_sums[r] / self.relation_counts[r]).clone()
                for r in self.relation_sums}

    def _prototypes(self) -> torch.Tensor:
        return torch.stack([s.prototype for s in self.concepts.slots])

    def aggregate(self, contributions: list[dict]) -> dict:
        maps = []
        for payload in contributions:
            source = payload.get("source", "?")
            name2slot = {}
            for name, emb, gloss in payload.get("entities", []):
                key = (source, name)
                if key in self._known_words:
                    name2slot[name] = self._known_words[key]
                    continue
                slot = self.concepts.attach_or_mint(emb, name, gloss, source)
                self._known_words[key] = slot
                name2slot[name] = slot
            maps.append(name2slot)
        pooled = []
        for payload, name2slot in zip(contributions, maps, strict=True):
            for s_name, r, o_name in payload.get("triples", []):
                if s_name not in name2slot or o_name not in name2slot:
                    continue
                s, o = name2slot[s_name], name2slot[o_name]
                key = (payload.get("source", "?"), s, r, o)
                if key in self._seen:      # static re-sends add no new evidence
                    continue
                self._seen.add(key)
                self.evidence.append(key)
                self.triples.append((s, r, o))
                pooled.append((s, r, o))
                E = torch.zeros(len(self.concepts.slots), len(self.concepts.slots))
                E[s, o] = 1.0
                if r not in self.relation_sums:
                    self.relation_sums[r] = torch.zeros_like(E)
                    self.relation_counts[r] = 0
                if self.relation_sums[r].shape != E.shape:
                    n = max(self.relation_sums[r].size(0), E.size(0))
                    for k in list(self.relation_sums):
                        P = torch.zeros(n, n)
                        P[:self.relation_sums[k].size(0),
                          :self.relation_sums[k].size(1)] = self.relation_sums[k]
                        self.relation_sums[k] = P
                    P = torch.zeros(n, n)
                    P[:E.size(0), :E.size(1)] = E
                    E = P
                n = self.relation_counts[r]
                self.relation_sums[r] = self.relation_sums[r] + E
                self.relation_counts[r] = n + 1
        if pooled and self.concepts.slots:
            P = self._prototypes()
            scorer, opt = self._ensure_scorer(P.size(1))
            r_idx = torch.tensor([r for _, r, _ in pooled])
            loss: torch.Tensor | None = None
            for _ in range(self.cfg.scorer_epochs):
                loss = F.cross_entropy(
                    scorer(torch.cat([P[[s for s, _, _ in pooled]],
                                      P[[o for _, _, o in pooled]]], dim=-1)),
                    r_idx)
                opt.zero_grad()
                loss.backward()
                opt.step()
            if loss is not None:
                log.debug("aggregate: %d triples, %d slots, loss %.4f",
                          len(pooled), len(self.concepts.slots), float(loss.detach()))
        return self.broadcast()

    def broadcast(self) -> dict:
        n = len(self.concepts.slots)
        protos = (self._prototypes().detach().clone() if n else
                  torch.zeros(0, 0))
        return {"prototypes": protos,
                "labels": [s.label for s in self.concepts.slots],
                "glosses": [s.gloss for s in self.concepts.slots],
                "relation_matrices": self.relation_matrices(),
                "n_slots": n,
                "relations": [r.name for r in RELATIONS]}

    def belief(self, s_idx: int, r_idx: int) -> tuple[int | None, float]:
        votes = [o for _, s, r, o in self.evidence if s == s_idx and r == r_idx]
        if not votes:
            return None, 0.0
        top = max(set(votes), key=votes.count)
        return top, votes.count(top) / len(votes)

    def snapshot(self) -> dict:
        contributors: dict[tuple[int, int, int], list[str]] = {}
        for source, s, r, o in self.evidence:
            sources = contributors.setdefault((s, r, o), [])
            if source not in sources:
                sources.append(source)
        nodes = [{"id": str(i), "label": slot.label, "aliases": dict(slot.aliases),
                  "mass": slot.mass, "source": slot.source, "gloss": slot.gloss}
                 for i, slot in enumerate(self.concepts.slots)]
        edges = [{"source": str(s), "relation": RELATIONS[r].name, "target": str(o),
                  "sources": sources} for (s, r, o), sources in contributors.items()]
        return {"nodes": nodes, "edges": edges}

    def labeled_triples(self) -> list[tuple[str, str, str]]:
        labels = [s.label for s in self.concepts.slots]
        return list(dict.fromkeys(
            (labels[s], RELATIONS[r].name, labels[o]) for s, r, o in self.triples))
