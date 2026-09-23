"""Per-concept evidence and conflict handling — v1 draft (simplified).

No confidence fields (they carry no signal in either this or the FedE
implementation). Evidence is: who claimed what, when. Fusion v1 =
majority vote across distinct sources. Conflict detection stays a
first-class event. Fusion-policy variants (recency, truth discovery,
quorum gating) are DEFERRED to the H3-v2 experiments, when an oracle
exists to score them.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass


@dataclass
class Evidence:
    source: str          # client pseudonym
    round: int
    claim: int           # the asserted object-concept id


class BeliefStore:
    """(concept_s, relation) -> evidence log -> current majority belief."""

    def __init__(self):
        self._evidence: dict[tuple[int, str], list[Evidence]] = defaultdict(list)
        self.round = 0

    def add(self, concept_s: int, relation: str, concept_o: int,
            source: str) -> None:
        self._evidence[(concept_s, relation)].append(
            Evidence(source=source, round=self.round, claim=concept_o))

    def advance(self, rounds: int = 1) -> None:
        """Time passes (rounds are stamped on every claim)."""
        self.round += rounds

    def conflicts(self) -> list[tuple[int, str, set[int]]]:
        """(s, r) pairs whose evidence disagrees on the object concept."""
        out = []
        for (s, r), evs in self._evidence.items():
            claims = {e.claim for e in evs}
            if len(claims) > 1:
                out.append((s, r, claims))
        return out

    def fuse(self) -> dict[tuple[int, str], tuple[int, float]]:
        """Majority belief per (concept_s, relation): (object, agreement).

        agreement = fraction of distinct sources backing the majority claim.
        """
        out = {}
        for (s, r), evs in self._evidence.items():
            sources: dict[int, set] = defaultdict(set)
            for e in evs:
                sources[e.claim].add(e.source)
            sources_total = len({e.source for e in evs}) or 1
            best = max(sources, key=lambda c: len(sources[c]))
            out[(s, r)] = (best, len(sources[best]) / sources_total)
        return out

    def demo():
        s = BeliefStore()
        s.add(1, "RECOMMENDS", 7, "drone")
        s.advance(5)
        s.add(1, "RECOMMENDS", 7, "drone")
        s.add(1, "RECOMMENDS", 8, "flaky")           # conflicting claim
        assert len(s.conflicts()) == 1
        belief = s.fuse()[(1, "RECOMMENDS")]
        assert belief == (7, 0.5), belief            # 2 sources agree, 1 disagrees
        assert s.fuse()[(1, "RECOMMENDS")][1] == 0.5
        print("beliefs demo ok: conflict detected; majority fusion -> "
              f"(claim {belief[0]}, agreement {belief[1]:.2f})")


if __name__ == "__main__":
    BeliefStore.demo()
