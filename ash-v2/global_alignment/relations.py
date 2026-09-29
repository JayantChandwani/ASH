"""The fixed global relation set — protocol constants.

Closed list of classes. The relation scorer's output axes; nothing in
training ever moves them. Local predicates map onto these by exact match
(a ``relation_from_local`` map arrives when environments need it).
"""
from __future__ import annotations

RELATIONS: tuple[str, ...] = (
    "CAUSES",
    "PREVENTS",
    "REQUIRES",
    "DEPENDS_ON",
    "ENABLES",
    "RECOMMENDS",
    "AVOIDS",
    "ASSOCIATED_WITH",
    "CONFLICTS_WITH",
    "PART_OF",
)
