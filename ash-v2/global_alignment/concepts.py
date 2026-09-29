"""Prototype-anchored concept slots: the server's grounded ontology.

Each slot carries a prototype (running-mean embedding = the address), member
mass (the pace + the authority weight), a first-writer label + gloss, and an
alias count of every word ever attached (the free synonym dictionary).

Rules:
- mint: farther than ``tau`` (cosine distance) from all prototypes.
  Label/gloss/source frozen at birth.
- attach: nearest prototype within ``tau``. Prototype folds the newcomer in
  (count-weighted: young slots swing fast, mature slots barely move),
  ``aliases[word] += 1``. Label never overwritten by attachers.
- relabel: when the prototype drifts farther than ``tau`` from the label's
  own embedding, the most frequent alias takes over (frequency is the vote).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ash.logger import get_logger

log = get_logger(__name__)


@dataclass
class Slot:
    prototype: torch.Tensor
    mass: float = 0.0
    label: str = ""
    label_emb: torch.Tensor | None = None
    gloss: str = ""
    aliases: dict[str, int] = field(default_factory=dict)
    source: str = ""


class ConceptStore:
    """Grounded slot table. Embeddings in, slot ids out."""

    def __init__(self, tau: float = 0.5):
        self.tau = tau
        self.slots: list[Slot] = []

    @staticmethod
    def distance(a: torch.Tensor, b: torch.Tensor) -> float:
        """Cosine distance (1 = orthogonal, 0 = identical direction)."""
        denom = (torch.norm(a) * torch.norm(b)).clamp_min(1e-9)
        return float(1 - (a @ b) / denom)

    def nearest(self, emb: torch.Tensor) -> tuple[int | None, float]:
        """Closest slot id + distance (no slot -> (None, inf))."""
        best, best_d = None, float("inf")
        for i, s in enumerate(self.slots):
            d = self.distance(emb, s.prototype)
            if d < best_d:
                best, best_d = i, d
        return best, best_d

    def attach_or_mint(self, emb: torch.Tensor, word: str, gloss: str = "",
                       source: str = "", weight: float = 1.0) -> int:
        """Attach to the nearest slot within tau, else mint. Returns slot id."""
        emb = emb.detach().float()
        idx, d = self.nearest(emb)
        if idx is None or d > self.tau:
            self.slots.append(Slot(
                prototype=emb.clone(), mass=weight, label=word,
                label_emb=emb.clone(), gloss=gloss,
                aliases={word: 1}, source=source))
            log.debug("mint slot %d label=%r d=%.3f", len(self.slots) - 1, word, d)
            return len(self.slots) - 1
        s = self.slots[idx]
        s.prototype = (s.mass * s.prototype + weight * emb) / (s.mass + weight)
        s.mass += weight
        s.aliases[word] = s.aliases.get(word, 0) + 1
        self._relabel(idx)
        return idx

    def _relabel(self, idx: int) -> None:
        """Promote the most frequent alias when the label no longer fits."""
        s = self.slots[idx]
        if s.label_emb is None:
            return
        if self.distance(s.prototype, s.label_emb) <= self.tau:
            return
        top = max(s.aliases, key=lambda w: s.aliases[w])
        if top != s.label:
            log.debug("relabel slot %d %r -> %r", idx, s.label, top)
            s.label = top

    def render(self, idx: int) -> str:
        """Human view: label + top aliases + member mass."""
        s = self.slots[idx]
        top = sorted(s.aliases, key=lambda w: -s.aliases[w])[:3]
        return f"slot {idx}: {s.label!r} aliases={top} mass={s.mass:.1f}"
