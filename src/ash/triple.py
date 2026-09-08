"""Knowledge triples — the currency shared between clients.

A triple is the atomic unit of shared knowledge, exactly as in the RFC:

    (subject, predicate, object, confidence)

Nothing raw (observations, trajectories) is ever shared — only these distilled
triples leave a client. This module defines the data structure plus small,
pure helpers used by both clients (extraction, querying) and the server
(dedup, conflict resolution).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Triple:
    """A single relational fact with a confidence in [0, 1].

    ``source`` is the originating client/role (e.g. 'drone'), recorded for
    provenance and weighted averaging during aggregation. It does not form part
    of the triple's identity. ``kind`` classifies the knowledge (environmental /
    strategic / historical / social) — derived from the predicate via the
    environment's kind map (see :func:`kind_of`).
    """

    subject: str
    predicate: str
    object: str
    confidence: float = 1.0
    source: str = ""
    kind: str = ""

    def key(self) -> tuple[str, str, str]:
        """The identity of the fact (s,p,o) — used for exact dedup."""
        return (self.subject, self.predicate, self.object)

    def __post_init__(self):
        # Normalise: predicate is the thing that links entities; keep s/p/o stable.
        object.__setattr__(self, "confidence", float(self.confidence))
        object.__setattr__(self, "subject", self.subject.strip())
        object.__setattr__(self, "predicate", self.predicate.strip())
        object.__setattr__(self, "object", self.object.strip())
        if not self.kind:
            object.__setattr__(self, "kind", kind_of(self.predicate))


def merge(confidences: list[float]) -> float:
    """Confidence-weighted resolution of the same fact from multiple clients.

    Self-weighted average: confident sources dominate conflicting ones
    (e.g. [0.9, 0.1] -> 0.82, plain mean would give 0.5). Falls back to 0.0
    for an empty list.

    # ponytail: self-weighted mean; source-reliability weighting if Phase 6
    # ablations show it matters
    """
    if not confidences:
        return 0.0
    weights = sum(confidences)
    return sum(c * c for c in confidences) / weights if weights > 0 else 0.0


# Kind taxonomy (Axis 2): environmental / strategic / historical / social.
# Each env adapter supplies its own predicate -> kind map; this is the neutral
# fallback for unknown predicates.
_DEFAULT_KIND_MAP = {
    "recommends": "strategic", "avoids": "strategic", "requires_first": "strategic",
    "yields": "historical", "yields_reward": "historical", "costs": "historical",
    "can": "social", "knows": "social", "believes": "social", "carries": "social",
    "enables": "social",
}
KINDS = ("environmental", "strategic", "historical", "social")


def kind_of(predicate: str, kind_map: dict | None = None) -> str:
    """Derive the knowledge kind from a predicate (env map, then defaults)."""
    return (kind_map or _DEFAULT_KIND_MAP).get(predicate, "environmental")


def render(triples: list) -> list[str]:
    """Render triples to plain strings (useful for prompt injection / logging).

    KG triples get a ``[kind]`` prefix so the LLM can weigh facts vs advice vs
    history; plain strings (text-memory arm) pass through unchanged.
    """
    return [t if isinstance(t, str)
            else f"[{t.kind or 'environmental'}] {t.subject} {t.predicate} {t.object}, {t.confidence:.2f}"
            for t in triples]


def demo() -> None:
    """Self-check: exercise construction, identity, and rendering."""
    a = Triple("heavy_fragile_item", "requires_care", "slow_grasp", 0.85, "picker")
    b = Triple("heavy_fragile_item", "requires_care", "slow_grasp", 0.88, "transporter")
    # same fact from different clients -> same key, different provenance
    assert a.key() == b.key()
    assert a.source == "picker" and b.source == "transporter"
    # confidence-weighted fusion: confident sources dominate conflicts
    assert abs(merge([0.9, 0.1]) - 0.82) < 1e-9  # plain mean would be 0.5
    assert abs(merge([a.confidence, b.confidence]) - 0.8652601156069364) < 1e-9
    assert merge([]) == 0.0
    # rendering is stable and parseable
    line = render([a])[0]
    assert line == "[environmental] heavy_fragile_item requires_care slow_grasp, 0.85"
    print("triple demo OK:", line)


if __name__ == "__main__":
    demo()
