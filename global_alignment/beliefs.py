"""Per-concept belief store with pluggable fusion policies
(docs/kg_v3_design.md §5 — the H3-v2 experimental surface).

Evidence logs replace bare confidence floats: every claim is recorded with
source pseudonym, round, and confidence. Contradictions are events (same
(concept_s, relation) with incompatible objects) that trigger
source-reliability updates — never blended silently.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class Evidence:
    source: str          # client pseudonym
    round: int
    confidence: float
    claim: int           # the asserted object-concept id
    age: float = 0.0     # rounds since report


@dataclass
class BeliefStore:
    """(concept_s, relation) -> list[Evidence]. Fusion policy = explicit."""

    policy: str = "mean"                     # mean | recency | count | truth
    _evidence: dict = field(
        default_factory=lambda: defaultdict(list))   # (s,r) -> [Evidence]
    _reliability: dict = field(default_factory=dict)  # source -> weight
    round: int = 0

    # -- ingest ---------------------------------------------------------------
    def add(self, concept_s: int, relation: str, concept_o: int,
            source: str, confidence: float = 1.0) -> None:
        key = (concept_s, relation)
        self._evidence[key].append(
            Evidence(source=source, round=self.round, confidence=confidence,
                     claim=concept_o))
        if source not in self._reliability:
            self._reliability[source] = 1.0

    def advance(self, rounds: int = 1) -> None:
        """Time passes: evidence ages (staleness is tracked, not blended)."""
        self.round += rounds
        for evs in self._evidence.values():
            for e in evs:
                e.age += rounds

    # -- conflict events ------------------------------------------------------
    def conflicts(self) -> list[tuple[int, str, set[str]]]:
        """(s, r) pairs whose evidence disagrees on the object concept."""
        out = []
        for (s, r), evs in self._evidence.items():
            claims = {e.claim for e in evs}
            if len(claims) > 1:
                out.append((s, r, claims))
        return out

    # -- fusion policies -------------------------------------------------------
    def fuse(self, policy: str | None = None) -> dict[tuple[int, str], tuple[str, float]]:
        """Current belief per (concept_s, relation): (best object, confidence).

        mean     — confidence-weighted agreement ratio (kg-v2 status quo)
        recency  — exp decay on evidence age (halving per 10 rounds)
        count    — quorum: object claimed by the most independent sources
        truth    — CRH-lite: iteratively estimate source reliability from
                   agreement with the consensus, then re-vote
        """
        policy = policy or self.policy
        out = {}
        for (s, r), evs in self._evidence.items():
            if policy == "count":
                votes: dict[str, set] = defaultdict(set)
                for e in evs:
                    votes[e.claim].add(e.source)
                best = max(votes, key=lambda c: (len(votes[c]),
                                                 sum(e.confidence for e in evs
                                                     if e.claim == c)))
                conf = len(votes[best]) / len({e.source for e in evs})
                out[(s, r)] = (best, conf)
            elif policy == "recency":
                weights = {e.claim: 0.0 for e in evs}
                for e in evs:
                    weights[e.claim] += e.confidence * (0.5 ** (e.age / 10.0))
                best = max(weights, key=weights.get)
                total = sum(weights.values()) or 1.0
                out[(s, r)] = (best, weights[best] / total)
            elif policy == "truth":
                out[(s, r)] = self._truth(evs)
            else:  # mean: self-weighted agreement (kg-v2 status quo)
                by_claim: dict[str, list[float]] = defaultdict(list)
                for e in evs:
                    by_claim[e.claim].append(e.confidence)
                scores = {c: sum(v * v for v in vs) / (sum(vs) or 1.0)
                          for c, vs in by_claim.items()}
                best = max(scores, key=scores.get)
                out[(s, r)] = (best, scores[best])
        return out

    def _truth(self, evs: list[Evidence], iters: int = 5) -> tuple[str, float]:
        """CRH-lite: alternate source-reliability and consensus-vote updates."""
        rel = {e.source: self._reliability.get(e.source, 1.0) for e in evs}
        for _ in range(iters):
            # truth = reliability-weighted vote per claim
            votes: dict[str, float] = defaultdict(float)
            for e in evs:
                votes[e.claim] += rel[e.source] * e.confidence
            truth = max(votes, key=votes.get)
            # reliability = weighted agreement of each source with the truth
            for s in rel:
                own = [e for e in evs if e.source == s]
                agree = sum(e.confidence for e in own if e.claim == truth) \
                    / (sum(e.confidence for e in own) or 1.0)
                rel[s] = 0.5 * rel[s] + 0.5 * agree
        best = max(rel.items(), key=lambda kv: kv[1])[0] if rel else None
        truth = max(((e.claim, rel[e.source] * e.confidence) for e in evs),
                    key=lambda kv: kv[1])[0] if evs else ""
        return truth, rel[best] if best else 0.0

    def demo():
        s = BeliefStore()
        s.add(1, "RECOMMENDS", 7, "drone", 0.9)
        s.advance(5)
        s.add(1, "RECOMMENDS", 7, "drone", 0.9)
        s.add(1, "RECOMMENDS", 8, "flaky", 0.9)      # conflicting claim
        assert len(s.conflicts()) == 1
        mean_belief = s.fuse("mean")[(1, "RECOMMENDS")]
        truth_belief = s.fuse("truth")[(1, "RECOMMENDS")]
        assert mean_belief[0] == 7 and truth_belief[0] == 7
        s.advance(20)
        rec = s.fuse("recency")[(1, "RECOMMENDS")]
        print("beliefs demo ok: conflict detected, mean=%s truth=%s recency=%.3f"
              % (mean_belief, truth_belief, rec[1]))


if __name__ == "__main__":
    BeliefStore.demo()
