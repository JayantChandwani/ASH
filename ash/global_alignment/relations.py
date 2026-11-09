from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

SCHEMAS = Path(__file__).with_name("schemas")


@dataclass(frozen=True)
class Relation:
    name: str
    description: str
    single_valued: bool = False
    symmetric: bool = False
    shared_slot: str | None = None


def load(name: str) -> tuple[Relation, ...]:
    path = SCHEMAS / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"no relation schema {name!r} at {path}")
    data = yaml.safe_load(path.read_text()) or {}
    return tuple(Relation(name=entry["name"], description=entry["description"],
                          **entry.get("properties", {}))
                 for entry in data.get("relations", ()))


def by_name(relations: tuple[Relation, ...]) -> dict[str, Relation]:
    return {r.name: r for r in relations}


def plain(relations: tuple[Relation, ...]) -> tuple[Relation, ...]:
    return tuple(Relation(name=r.name, description=r.description) for r in relations)


def conflict_group(relations: tuple[Relation, ...], name: str) -> set[str]:
    relation = by_name(relations)[name]
    group = {name} if relation.single_valued else set()
    if relation.shared_slot:
        group |= {r.name for r in relations
                  if r.name != name and r.shared_slot == relation.shared_slot}
    return group


def describe(relations: tuple[Relation, ...]) -> str:
    lines = []
    for r in relations:
        tags = [p for p in ("single_valued", "symmetric") if getattr(r, p)]
        if r.shared_slot:
            tags.append(f"shares a slot with {r.shared_slot}")
        suffix = "".join(f" [{t}]" for t in tags)
        lines.append(f"- {r.name}: {r.description}{suffix}")
    return "\n".join(lines)


RELATIONS: tuple[Relation, ...] = load("agentsnet")
BY_NAME: dict[str, Relation] = by_name(RELATIONS)


def demo():
    agentsnet = load("agentsnet")
    assert [r.name for r in agentsnet] == ["CONNECTED_TO", "HAS_STATE"], agentsnet
    connected = by_name(agentsnet)["CONNECTED_TO"]
    assert connected.symmetric and not connected.single_valued, connected
    assert connected.shared_slot is None

    text = describe(load("alfworld"))
    assert "inReceptacle:" in text and "[shares a slot with location]" in text, text
    assert "json" not in text.lower(), "schemas are offered to the agent as compact text"
    assert len(text.splitlines()) == len(load("alfworld"))

    alfworld = by_name(load("alfworld"))
    slot = {n for n, r in alfworld.items() if r.shared_slot == "location"}
    assert slot == {"inReceptacle", "inReceptacleObject", "holds"}, slot
    assert alfworld["inReceptacle"].single_valued
    assert conflict_group(load("alfworld"), "holds") == {
        "holds", "inReceptacle", "inReceptacleObject"}, "held or placed, never both"
    assert conflict_group(agentsnet, "HAS_STATE") == {"HAS_STATE"}
    assert conflict_group(agentsnet, "CONNECTED_TO") == set(), "many-valued: nothing competes"

    try:
        load("nope")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("a missing schema must fail loudly")

    stripped = plain(agentsnet)
    assert [r.name for r in stripped] == [r.name for r in agentsnet], "names survive"
    assert not any(r.single_valued or r.symmetric or r.shared_slot
                   for r in stripped), "every property is off"
    assert not any(r.single_valued or r.shared_slot
                   for r in plain(load("alfworld"))), "shared slots are off too"
    assert "[" not in describe(stripped), "plain relations carry no property tags"

    print("relations demo ok: schemas load per dataset, slots group relations, "
          "the prompt form is compact text, conflict groups follow the properties, "
          "and plain() strips every property")


if __name__ == "__main__":
    demo()
