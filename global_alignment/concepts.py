"""The anonymous global concept table (docs/kg_v3_design.md §2).

One vector row per world concept; NO entity names ever stored here. New
concepts mint into the next free row; rows idle for many rounds can be
reclaimed (H3-scale growth control).
"""
from __future__ import annotations

import torch


class ConceptTable:
    """K anonymous concept vectors, over-parameterised by design."""

    def __init__(self, k: int = 128, d: int = 64, seed: int = 0,
                 embedding_range: float = 1.0):
        self.k, self.d = k, d
        g = torch.Generator().manual_seed(seed)
        self.rows = torch.empty(k, d).uniform_(-embedding_range, embedding_range,
                                               generator=g)
        self.occupied = torch.zeros(k, dtype=torch.bool)
        self.last_used = torch.zeros(k, dtype=torch.long)   # round index
        self.round = 0

    def __len__(self) -> int:
        return int(self.occupied.sum())

    # -- attachment: nearest occupied row within tau, else reject -----------
    def attach(self, vec: torch.Tensor, tau: float = 0.5) -> int | None:
        """Place a mapped entity vector; returns concept row or None if the
        best occupied row is below tau (caller decides minting)."""
        if not self.occupied.any():
            return None
        sims = torch.nn.functional.cosine_similarity(
            self.rows[self.occupied], vec.flatten(), dim=1)
        best = int(sims.argmax())
        if float(sims[best]) < tau:
            return None
        idx = int(torch.nonzero(self.occupied).flatten()[best])
        self.touch(idx)
        return idx

    def mint(self, vec: torch.Tensor) -> int:
        """Claim the next free row (raises if the table is exhausted)."""
        free = torch.nonzero(~self.occupied).flatten()
        if free.numel() == 0:
            raise RuntimeError("concept table full — mint/split policy needed")
        idx = int(free[0])
        self.rows[idx] = vec.flatten()
        self.occupied[idx] = True
        self.touch(idx)
        return idx

    def attach_or_mint(self, vec: torch.Tensor, tau: float = 0.5) -> int:
        """Place a vector: reuse a close row, else mint a new concept."""
        idx = self.attach(vec, tau=tau)
        return self.mint(vec) if idx is None else idx

    def get(self, idx: int) -> torch.Tensor:
        return self.rows[idx]

    def update(self, idx: int, vec: torch.Tensor, alpha: float = 0.1) -> None:
        """EMA update of a concept row (server-side refit writes here)."""
        self.rows[idx] = (1 - alpha) * self.rows[idx] + alpha * vec.flatten()
        self.touch(idx)

    def prune(self, idle_after: int = 50) -> list[int]:
        """Release rows idle for > idle_after rounds (H3-scale growth control)."""
        stale = [int(i) for i in torch.nonzero(self.occupied).flatten()
                 if self.round - int(self.last_used[i]) > idle_after]
        for i in stale:
            self.occupied[i] = False
        return stale

    def touch(self, idx: int) -> None:
        self.last_used[idx] = self.round
        self.round += 1

    def demo():
        g = torch.Generator().manual_seed(0)
        t = ConceptTable(k=8, d=4)
        v = torch.randn(4, generator=g)
        assert t.attach(vec=v) is None                 # empty table
        i1 = t.mint(vec=v)
        i2 = t.attach(vec=v + 0.01)                    # near → same row
        assert i2 == i1, (i1, i2)
        i3 = t.mint(vec=-v)                            # far → new row
        assert i3 != i1
        t.round += 10                                  # fast-forward rounds
        stale = t.prune(idle_after=2)                  # both now idle
        assert sorted(stale) == sorted([i1, i3]), (stale, i1, i3)
        print("concepts demo ok: attach-merge, mint, idle-prune")


if __name__ == "__main__":
    ConceptTable.demo()
