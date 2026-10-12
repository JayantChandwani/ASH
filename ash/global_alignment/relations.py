from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Kind = Literal["environmental", "causal"]


@dataclass(frozen=True)
class Relation:
    name: str
    kind: Kind
    description: str
    temporal: bool = False
    single_valued: bool = False
    symmetric: bool = False


RELATIONS: tuple[Relation, ...] = (
    Relation("LOCATED_AT", "environmental",
             "subject is currently at the place object",
             temporal=True, single_valued=True),
    Relation("HAS_STATE", "environmental",
             "subject currently has state object, written attribute=value",
             temporal=True, single_valued=True),
    Relation("HOLDS", "environmental",
             "subject currently holds or carries object",
             temporal=True),
    Relation("CONNECTED_TO", "environmental",
             "subject and object are directly linked (neighbours, adjacent places)",
             symmetric=True),
    Relation("PART_OF", "environmental",
             "subject is a component or region of object",
             single_valued=True),
    Relation("IS_A", "environmental",
             "subject is an instance or kind of object"),
    Relation("REQUIRES", "causal",
             "object must happen or hold before subject can"),
    Relation("CAUSES", "causal",
             "subject leads to object"),
    Relation("PREVENTS", "causal",
             "subject blocks object"),
    Relation("DOES_NOT_AFFECT", "causal",
             "subject has no effect on object"),
)

BY_NAME: dict[str, Relation] = {r.name: r for r in RELATIONS}
