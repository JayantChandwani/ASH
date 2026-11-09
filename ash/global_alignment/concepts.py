from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ash.logger import get_logger

log = get_logger(__name__)


@dataclass
class Slot:
    prototype: torch.Tensor | None
    mass: float = 0.0
    label: str = ""
    label_emb: torch.Tensor | None = None
    aliases: dict[str, int] = field(default_factory=dict)
    source: str = ""


class ConceptStore:

    def __init__(self, attach_distance: float = 0.25):
        self.attach_distance = attach_distance
        self.slots: list[Slot] = []
        self.slot_of_word: dict[str, int] = {}

    @staticmethod
    def distance(a: torch.Tensor, b: torch.Tensor) -> float:
        denom = (torch.norm(a) * torch.norm(b)).clamp_min(1e-9)
        return float(1 - (a @ b) / denom)

    def nearest(self, emb: torch.Tensor) -> tuple[int | None, float]:
        best, best_d = None, float("inf")
        for i, s in enumerate(self.slots):
            if s.prototype is None:
                continue
            d = self.distance(emb, s.prototype)
            if d < best_d:
                best, best_d = i, d
        return best, best_d

    def attach_to(self, idx: int, emb: torch.Tensor | None, word: str,
                  weight: float = 1.0) -> None:
        s = self.slots[idx]
        if emb is not None and s.prototype is not None:
            emb = emb.detach().float()
            s.prototype = (s.mass * s.prototype + weight * emb) / (s.mass + weight)
        s.mass += weight
        s.aliases[word] = s.aliases.get(word, 0) + 1
        self.slot_of_word.setdefault(word, idx)
        self._relabel(idx)

    def attach_or_mint(self, emb: torch.Tensor | None, word: str,
                       source: str = "", weight: float = 1.0) -> int:
        if word in self.slot_of_word:
            idx = self.slot_of_word[word]
            self.attach_to(idx, emb, word, weight)
            return idx
        if emb is None:
            return self._mint(None, word, source, weight)
        emb = emb.detach().float()
        idx, d = self.nearest(emb)
        if idx is None or d > self.attach_distance:
            return self._mint(emb, word, source, weight)
        self.attach_to(idx, emb, word, weight)
        return idx

    def _mint(self, emb: torch.Tensor | None, word: str, source: str, weight: float) -> int:
        copy = emb.clone() if emb is not None else None
        self.slots.append(Slot(prototype=copy, mass=weight, label=word, label_emb=copy,
                               aliases={word: 1}, source=source))
        self.slot_of_word[word] = len(self.slots) - 1
        log.debug("mint slot %d label=%r", len(self.slots) - 1, word)
        return len(self.slots) - 1

    def _relabel(self, idx: int) -> None:
        s = self.slots[idx]
        if s.label_emb is None or s.prototype is None:
            return
        if self.distance(s.prototype, s.label_emb) <= self.attach_distance:
            return
        top = max(s.aliases, key=lambda w: s.aliases[w])
        if top != s.label:
            log.debug("relabel slot %d %r -> %r", idx, s.label, top)
            s.label = top

    def render(self, idx: int) -> str:
        s = self.slots[idx]
        top = sorted(s.aliases, key=lambda w: -s.aliases[w])[:3]
        return f"slot {idx}: {s.label!r} aliases={top} mass={s.mass:.1f}"
