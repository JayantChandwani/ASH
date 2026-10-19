from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Relation:
    name: str
    description: str
    temporal: bool = False
    single_valued: bool = False
    symmetric: bool = False


RELATIONS: tuple[Relation, ...] = (
    Relation("LOCATED_AT",
             "subject is currently at the place object",
             temporal=True, single_valued=True),
    Relation("HAS_STATE",
             "subject currently has state object, written attribute=value",
             temporal=True, single_valued=True),
    Relation("HOLDS",
             "subject currently holds or carries object",
             temporal=True),
    Relation("CONNECTED_TO",
             "subject and object are directly linked (neighbours, adjacent places)",
             symmetric=True),
    Relation("PART_OF",
             "subject is a component or region of object",
             single_valued=True),
    Relation("IS_A",
             "subject is an instance or kind of object"),
)

BY_NAME: dict[str, Relation] = {r.name: r for r in RELATIONS}
