"""The fixed global relation set — protocol constants (docs/kg_v3_design.md §1).

Final set, decided 2026-09-23 (no extensions): 10 classes. These are the
scorer's class list and the extraction prompt's enum; nothing in training
ever moves them.
"""
from __future__ import annotations

from enum import Enum


class Relation(str, Enum):
    CAUSES = "CAUSES"
    PREVENTS = "PREVENTS"
    REQUIRES = "REQUIRES"
    DEPENDS_ON = "DEPENDS_ON"
    ENABLES = "ENABLES"
    RECOMMENDS = "RECOMMENDS"
    AVOIDS = "AVOIDS"
    ASSOCIATED_WITH = "ASSOCIATED_WITH"
    CONFLICTS_WITH = "CONFLICTS_WITH"
    PART_OF = "PART_OF"


RELATIONS: tuple[Relation, ...] = tuple(Relation)
RELATION_INDEX: dict[Relation, int] = {r: i for i, r in enumerate(RELATIONS)}

# Axis-2 kind mapping (environmental / strategic / historical / social)
KIND_OF: dict[Relation, str] = {
    Relation.REQUIRES: "environmental",
    Relation.DEPENDS_ON: "environmental",
    Relation.ENABLES: "environmental",
    Relation.PART_OF: "environmental",
    Relation.CAUSES: "strategic",
    Relation.PREVENTS: "strategic",
    Relation.RECOMMENDS: "strategic",
    Relation.AVOIDS: "strategic",
    Relation.ASSOCIATED_WITH: "generic",
    Relation.CONFLICTS_WITH: "meta",
}


def relation_from_local(local_predicate: str) -> Relation:
    """Map legacy/local predicates onto the fixed set (states-as-entities:
    state/episodic richness belongs to entity concepts, not relations)."""
    table = {
        "recommends": Relation.RECOMMENDS,
        "avoids": Relation.AVOIDS,
        "requires_first": Relation.REQUIRES,
        "requires": Relation.REQUIRES,
        "depends_on": Relation.DEPENDS_ON,
        "enables": Relation.ENABLES,
        "can_go": Relation.ENABLES,
        "located_in": Relation.PART_OF,
        "part_of": Relation.PART_OF,
        "causes": Relation.CAUSES,
        "prevents": Relation.PREVENTS,
        "detects": Relation.ASSOCIATED_WITH,      # episodic: round-stamped evidence
        "charge": Relation.ASSOCIATED_WITH,       # state → concept layer
        "near": Relation.ASSOCIATED_WITH,
        "at": Relation.ASSOCIATED_WITH,
        "far": Relation.ASSOCIATED_WITH,
        "sees_obstacle": Relation.ASSOCIATED_WITH,
        "carries": Relation.ASSOCIATED_WITH,
        "heading": Relation.ASSOCIATED_WITH,
        "conflicts_with": Relation.CONFLICTS_WITH,
        "associated_with": Relation.ASSOCIATED_WITH,
    }
    return table[local_predicate.strip().lower()]


def demo():
    assert len(RELATIONS) == 10
    assert RELATION_INDEX[Relation.PART_OF] == 9
    assert KIND_OF[Relation.RECOMMENDS] == "strategic"
    assert KIND_OF[Relation.CONFLICTS_WITH] == "meta"
    assert relation_from_local("Located_In") is Relation.PART_OF
    print("relations demo ok: 10 classes, kind map, local-predicate mapping")


if __name__ == "__main__":
    demo()
