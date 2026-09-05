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
    of the triple's identity.
    """

    subject: str
    predicate: str
    object: str
    confidence: float = 1.0
    source: str = ""

    def key(self) -> tuple[str, str, str]:
        """The identity of the fact (s,p,o) — used for exact dedup."""
        return (self.subject, self.predicate, self.object)

    def __post_init__(self):
        # Normalise: predicate is the thing that links entities; keep s/p/o stable.
        object.__setattr__(self, "confidence", float(self.confidence))
        object.__setattr__(self, "subject", self.subject.strip())
        object.__setattr__(self, "predicate", self.predicate.strip())
        object.__setattr__(self, "object", self.object.strip())


def merge(confidences: list[float]) -> float:
    """Average a list of confidences (weighted resolution happens at the server).

    Falls back to 0.0 for an empty list.
    """
    if not confidences:
        return 0.0
    return sum(confidences) / len(confidences)


def render(triples: list[Triple]) -> list[str]:
    """Render triples to plain strings (useful for prompt injection / logging).

    Output the fact in a neutral, cross-client vocabulary.
    """
    return [_render_one(t) for t in triples]


def _render_one(t: Triple) -> str:
    return f"({t.subject} {t.predicate} {t.object}, {t.confidence:.2f})"


def demo() -> None:
    """Self-check: exercise construction, identity, and rendering."""
    a = Triple("heavy_fragile_item", "requires_care", "slow_grasp", 0.85, "picker")
    b = Triple("heavy_fragile_item", "requires_care", "slow_grasp", 0.88, "transporter")
    # same fact from different clients -> same key, different provenance
    assert a.key() == b.key()
    assert a.source == "picker" and b.source == "transporter"
    # confidence averaging over the two clients
    assert abs(merge([a.confidence, b.confidence]) - 0.865) < 1e-9
    assert merge([]) == 0.0
    # rendering is stable and parseable
    line = render([a])[0]
    assert line == "(heavy_fragile_item requires_care slow_grasp, 0.85)"
    print("triple demo OK:", line)


if __name__ == "__main__":
    demo()
