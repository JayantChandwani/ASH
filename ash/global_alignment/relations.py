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
    object_entity: bool = False
    guideline: str = ""
    values: tuple[str, ...] = ()
    observed_by: tuple[str, ...] = ()
    form: str = ""


def load(name: str) -> tuple[Relation, ...]:
    path = SCHEMAS / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"no relation schema {name!r} at {path}")
    data = yaml.safe_load(path.read_text()) or {}
    return tuple(Relation(name=entry["name"], description=entry["description"],
                          guideline=entry.get("guideline", ""),
                          values=tuple(entry.get("values", ())),
                          observed_by=tuple(entry.get("observed_by", ())),
                          form=entry.get("form", ""),
                          **entry.get("properties", {}))
                 for entry in data.get("relations", ()))


def schema_for(name: str, typed: bool = True) -> tuple[Relation, ...]:
    relations = load(name)
    return relations if typed else plain(relations)


def by_name(relations: tuple[Relation, ...]) -> dict[str, Relation]:
    return {r.name: r for r in relations}


def plain(relations: tuple[Relation, ...]) -> tuple[Relation, ...]:
    return tuple(Relation(name=r.name, description=r.description,
                          guideline=r.guideline, values=r.values,
                          observed_by=r.observed_by, form=r.form)
                 for r in relations)


def visible(relations: tuple[Relation, ...], role: str) -> tuple[Relation, ...]:
    return tuple(r for r in relations if not r.observed_by or role in r.observed_by)


def conflict_group(relations: tuple[Relation, ...], name: str) -> set[str]:
    relation = by_name(relations)[name]
    group = {name} if relation.single_valued else set()
    if relation.shared_slot:
        group |= {r.name for r in relations
                  if r.name != name and r.shared_slot == relation.shared_slot}
    return group


def describe(relations: tuple[Relation, ...], guidelines: bool = False,
             forms: bool = False) -> str:
    lines = []
    for r in relations:
        tags = [p for p in ("single_valued", "symmetric") if getattr(r, p)]
        if r.shared_slot:
            tags.append(f"shares a slot with {r.shared_slot}")
        suffix = "".join(f" [{t}]" for t in tags)
        lines.append(f"- {r.name}: {r.description}{suffix}")
        if forms and r.form:
            lines.append(f"  Form: {r.form}")
        if guidelines and r.guideline:
            lines.append(f"  {r.guideline}")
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

    guided = describe(load("alfworld"), guidelines=True)
    assert guided.count("\n") > describe(load("alfworld")).count("\n"), \
        "guidelines add a line under their relation"
    assert "Counts:" in guided and "Does not count:" in guided, guided
    assert by_name(load("alfworld"))["opened"].values == ("True", "False"), \
        "a fixed literal is declared, not read off the observation"
    assert plain(load("alfworld"))[3].guideline, "plain() keeps the guideline"
    assert not plain(load("alfworld"))[3].single_valued, "plain() still strips properties"

    for env in ("agentsnet", "alfworld", "webshop"):
        for r in load(env):
            assert r.form.startswith("(") and f", {r.name}, " in r.form, (env, r.name, r.form)
    assert "Form:" in describe(load("alfworld"), forms=True)
    assert "Form:" not in describe(load("alfworld"))
    assert plain(load("alfworld"))[0].form, "plain() keeps the form"

    webshop = by_name(load("webshop"))
    assert webshop["OPTION"].object_entity and webshop["OFFERS"].object_entity, \
        "an option value is a thing the task and a product can both point to"
    assert not webshop["WANTS"].object_entity and not webshop["PRICE"].object_entity
    assert not any(r.object_entity for r in plain(load("webshop"))), \
        "plain() strips object_entity too"
    assert "object_entity" not in describe(load("webshop")), \
        "it changes retrieval only, so the extractor is never told about it"

    print("relations demo ok: schemas load per dataset, slots group relations, "
          "the prompt form is compact text, conflict groups follow the properties, "
          "and plain() strips every property")


if __name__ == "__main__":
    demo()
