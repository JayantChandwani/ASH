"""The fixed global relation set — protocol constants (kg-v3 v1).

Closed enum of 10 classes. These are the relation scorer's class list;
nothing in training ever moves them.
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
