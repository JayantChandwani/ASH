"""Strategy layer: outcome transitions -> strategic triples (Axis 2, rule-based).

Extracts the "how-to" knowledge a client can derive from its OWN transitions:
recommends / avoids / requires_first (KINDS). Kind is derived from predicate
and never stored — the schema is the predicate map itself.

Sharing: the predicates in LEXICON are the only relations that ever leave a
client (mean-over-owners aggregation, same formula FedE applies to entities).
They are fixed, role-agnostic protocol constants — not a relation registry.
Environmental predicates (detects, near, charge, can_go, ...) stay 100%
private. Cross-client reach therefore flows through the federated entity
geometry plus these three verb rows; strategy phrases (e.g.
``far_goal_low_charge``) are the intended public artifact.

Run ``python -m ash.hemac.strategy`` for the self-check.
"""
from __future__ import annotations

import numpy as np

from ash.hemac.extractor import clean, fields
from ash.knowledge import KnowledgeGraph, Triple

KINDS = {"recommends": "strategic", "avoids": "strategic",
         "requires_first": "strategic"}
LEXICON = frozenset(KINDS)


class StrategyExtractor:
    """Transition rules -> strategic triples. Stateful per acting agent."""

    def __init__(self):
        self._prev: dict[str, tuple[dict, float]] = {}   # agent -> (fields, global_reward)
        self._n: dict[str, int] = {}                     # rule -> firing count

    def _conf(self, rule: str) -> float:
        """Evidence-accumulating confidence: first fire 0.55, saturate 0.9."""
        self._n[rule] = self._n.get(rule, 0) + 1
        return min(0.4 + 0.15 * self._n[rule], 0.9)

    def update(self, role: str, agent: str, obs, global_reward: float) -> list[Triple]:
        """Called once per acting visit; fires rules on the prev->cur transition."""
        f = fields(role, obs)
        prev = self._prev.get(agent)
        self._prev[agent] = (f, global_reward)
        if prev is None:
            return []
        pf, pr = prev
        t: list[Triple] = []

        if role == "drone":
            d_charge = f["charge_frac"] - pf["charge_frac"]
            if d_charge < -0.005 and abs(f["goal_dx"]) + abs(f["goal_dy"]) >= 100 \
                    and global_reward <= pr:      # battery spent, team gained nothing
                t.append(Triple(agent, "avoids", "far_goal_low_charge", self._conf("avoids")))
            if d_charge > 0.005 and abs(f["base_dx"]) + abs(f["base_dy"]) < 100:
                t.append(Triple("charge", "requires_first", "near_base", self._conf("requires_first")))

        elif role == "provisioner":
            # ponytail: attributes the TEAM reward delta between own visits; a
            # target found by another agent in between still counts here.
            # Refine with per-step per-agent credit if rules misfire.
            if global_reward - pr > 0 and abs(pf["drone_dx"]) + abs(pf["drone_dy"]) < 100:
                t.append(Triple(agent, "recommends", "stay_near_drone", self._conf("recommends")))

        return clean(t)


def demo():
    """Self-check: rule firing, confidence accumulation, KG round-trip."""
    se = StrategyExtractor()

    # drone: charge drops 0.4 -> 0.2 while far from goal, team gained nothing
    o1 = np.array([300, 200, 0.40, -5, 5, 200, 200, 200, 200, 0, 0], np.float32)
    o2 = np.array([300, 200, 0.20, -5, 5, 200, 200, 200, 200, 0, 0], np.float32)
    assert se.update("drone", "drone_0", o1, 10.0) == [], "first visit: no transition"
    t2 = se.update("drone", "drone_0", o2, 10.0)
    keys = {t.key() for t in t2}
    assert ("drone_0", "avoids", "far_goal_low_charge") in keys, keys
    c2 = [t.confidence for t in t2 if t.predicate == "avoids"][0]

    # repeated firing accumulates confidence
    t3 = se.update("drone", "drone_0",
                   np.array([300, 200, 0.05, -5, 5, 200, 200, 200, 200, 0, 0], np.float32), 10.0)
    c3 = [t.confidence for t in t3 if t.predicate == "avoids"][0]
    assert c3 > c2, (c2, c3)

    # charging while near base -> requires_first
    t4 = se.update("drone", "drone_0",
                   np.array([300, 200, 0.30, -2, 5, 200, 200, 200, 200, 0, 0], np.float32), 10.0)
    assert ("charge", "requires_first", "near_base") in {t.key() for t in t4}, keys

    # provisioner: near a drone while the team scored -> recommends
    p1 = np.array([700, 600, -30, 40, 1, 0, 1, 0], np.float32)
    assert se.update("provisioner", "provisioner_0", p1, 10.0) == []
    p2 = se.update("provisioner", "provisioner_0", p1, 20.0)
    assert ("provisioner_0", "recommends", "stay_near_drone") in {t.key() for t in p2}, p2
    # no reward progress -> no advice
    assert se.update("provisioner", "provisioner_0", p1, 20.0) == []

    # KG round-trip: strategic triples train and surface in recall (offline)
    import torch
    kg = KnowledgeGraph([("drone_0", "near", "target")], embed_fn=None)
    kg.add(t2 + t4)
    torch.manual_seed(0)
    registry = {e: i for i, e in enumerate(kg.entities)}
    kg.pull(torch.empty(len(registry), 32).uniform_(-0.3, 0.3), registry)
    kg.train(epochs=5)
    b = kg.recall([Triple("drone_0", "charge", "full")])
    assert "avoids" in b or "requires_first" in b, b
    assert all(p in KINDS for p in ("avoids", "recommends", "requires_first"))
    print(f"strategy demo ok: conf {c2:.2f}->{c3:.2f}, recall has strategic facts")


if __name__ == "__main__":
    demo()
