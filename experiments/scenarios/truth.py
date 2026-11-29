from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from ash.kg import Triple

HELD_BY = "executor"
CARRIED = "carried"

ATTRIBUTES = {
    "ishot": "isHot",
    "iscool": "isCool",
    "isclean": "isClean",
    "istoggled": "isToggled",
    "issliced": "isSliced",
}


def _pair(fact: Any, human) -> tuple[str, str]:
    return human(fact.arguments[0]), human(fact.arguments[1])


def alfworld(engine: Any, holder: str = HELD_BY) -> list[Triple]:
    facts = list(engine._facts())
    human = engine._human
    out: list[Triple] = []
    opened: set[str] = set()
    openable: set[str] = set()
    for fact in facts:
        head = str(fact)
        if head.startswith("inreceptacle("):
            obj, recep = _pair(fact, human)
            out.append(Triple(obj, "inReceptacle", recep))
        elif head.startswith("inreceptacleobject("):
            inner, outer = _pair(fact, human)
            out.append(Triple(inner, "inReceptacleObject", outer))
        elif head.startswith("holds("):
            agent, obj = _pair(fact, human)
            out.append(Triple(obj, "holds", holder))
        elif head.startswith("opened("):
            recep = human(fact.arguments[0])
            opened.add(recep)
            out.append(Triple(recep, "opened", "True"))
        elif head.startswith("openable("):
            openable.add(human(fact.arguments[0]))
        else:
            relation = next((name for prefix, name in ATTRIBUTES.items()
                             if head.startswith(f"{prefix}(")), None)
            if relation is not None:
                out.append(Triple(human(fact.arguments[0]), relation, "True"))
    for recep in sorted(openable - opened):
        out.append(Triple(recep, "opened", "False"))
    return out


@dataclass(frozen=True)
class Step:
    round: int
    triples: list[Triple]


def agentsnet(env: Any, inspected: set[str]) -> list[Triple]:
    out: list[Triple] = []
    seen: set[tuple[str, str]] = set()
    for node in sorted(inspected):
        for neighbour in env.neighbors_of(node):
            edge = (node, neighbour) if node < neighbour else (neighbour, node)
            if edge not in seen:
                seen.add(edge)
                out.append(Triple(edge[0], "CONNECTED_TO", edge[1]))
    for node in sorted(env.answers):
        answer = env.answers[node]
        if answer is not None:
            out.append(Triple(node, "HAS_STATE", answer))
    return out


def unlocated(engine: Any) -> list[str]:
    return [name for name in engine.objects()
            if engine.location_of(name) in (None, CARRIED)]


def demo():
    @dataclass
    class Fact:
        predicate: str
        arguments: list

        def __str__(self) -> str:
            return f"{self.predicate}({','.join(a.name for a in self.arguments)})"

    def fact(predicate: str, *args: str):
        return Fact(predicate, [SimpleNamespace(name=a) for a in args])

    class Engine:
        def __init__(self, facts):
            self.facts = facts

        def _facts(self):
            return self.facts

        def _human(self, variable):
            return variable.name.replace("_", " ")

        def objects(self):
            return ["mug 1"]

        def location_of(self, name):
            return CARRIED

    house = Engine([
        fact("inreceptacle", "mug_1", "desk_1"),
        fact("inreceptacleobject", "apple_1", "fridge_1"),
        fact("holds", "agent1", "apple_1"),
        fact("openable", "fridge_1"),
        fact("openable", "drawer_1"),
        fact("opened", "drawer_1"),
        fact("openable", "microwave_1"),
        fact("pickupable", "mug_1"),
        fact("receptacletype", "desk_1", "desk"),
        fact("isclean", "mug_1"),
        fact("ishot", "mug_1"),
    ])
    got = set(alfworld(house))
    assert Triple("mug 1", "inReceptacle", "desk 1") in got
    assert Triple("apple 1", "inReceptacleObject", "fridge 1") in got, \
        "an object inside a container keeps its own relation"
    assert Triple("apple 1", "holds", "executor") in got, "the agent holding it is the executor"
    assert Triple("drawer 1", "opened", "True") in got
    assert Triple("fridge 1", "opened", "False") in got, "an openable that is not opened is closed"
    assert Triple("microwave 1", "opened", "False") in got
    assert Triple("desk 1", "opened", "False") not in got, \
        "a receptacle with no door has no opened fact"
    assert Triple("mug 1", "isClean", "True") in got and Triple("mug 1", "isHot", "True") in got
    assert not any(t.predicate == "pickupable" or t.predicate == "receptacletype" for t in got), \
        "world metadata never becomes a fact"
    assert unlocated(house) == ["mug 1"], "a held object has no receptacle"

    class Graph:
        def neighbors_of(self, node):
            return {"n0": ["n1"], "n1": ["n0", "n2"], "n2": ["n1"]}[node]

        answers = {"n0": "Yes", "n1": "No", "n2": None}

    edges = set(agentsnet(Graph(), {"n0", "n1"}))
    assert Triple("n0", "CONNECTED_TO", "n1") in edges
    assert Triple("n1", "CONNECTED_TO", "n0") not in edges, "a symmetric edge is one fact"
    assert Triple("n1", "CONNECTED_TO", "n2") in edges
    assert Triple("n0", "HAS_STATE", "Yes") in edges and Triple("n1", "HAS_STATE", "No") in edges
    assert not any(t.subject == "n2" and t.predicate == "HAS_STATE" for t in edges), \
        "an unanswered node has no answer fact"
    print("truth demo ok: the pddl state in our relation names, openables closed by default, "
          "a symmetric edge stated once, unanswered nodes left out")


if __name__ == "__main__":
    demo()
