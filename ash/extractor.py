from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field

from ash.global_alignment.relations import BY_NAME, RELATIONS
from ash.kg import Triple
from ash.llm_providers import LiteLLMProvider, triple_schema
from ash.logger import get_logger

log = get_logger(__name__)

CAUSAL = tuple(r.name for r in RELATIONS if r.kind == "causal")
Reader = Callable[[dict], list[Triple]]

CAUSAL_SCHEMA = {"type": "object",
                 "properties": {"triples": {"type": "array", "items": triple_schema(list(CAUSAL))}},
                 "required": ["triples"], "additionalProperties": False}


@dataclass(frozen=True)
class Unit:

    round: int
    state: dict | None
    action: dict | None
    observation: dict
    outcome: float | None


@dataclass
class Delta:
    added: list[Triple] = field(default_factory=list)
    removed: list[Triple] = field(default_factory=list)


class Extractor:
    def __init__(self, read: Reader, llm: LiteLLMProvider | None = None,
                 window: int = 6):
        self.read = read
        self.llm = llm
        self.window = window
        self.units: dict[str, list[Unit]] = {}
        self.last_seen: dict[str, dict] = {}
        self.facts: dict[str, dict[tuple, Triple]] = {}
        self.learned: dict[str, dict[tuple, Triple]] = {}
        self.dropped = 0

    def observe(self, agent: str, round_id: int, observation: dict,
                action: dict | None = None, outcome: float | None = None) -> Delta:
        self.units.setdefault(agent, []).append(
            Unit(round_id, self.last_seen.get(agent), action, observation, outcome))
        self.last_seen[agent] = observation
        now = {t.key(): t for t in self._valid(self.read(observation))}
        before = self.facts.get(agent, {})
        gone = {k: t for k, t in before.items() if k not in now and BY_NAME[t.predicate].temporal}
        self.facts[agent] = {**{k: t for k, t in before.items() if k not in gone}, **now}
        return Delta(added=[t for k, t in now.items() if k not in before],
                     removed=list(gone.values()))

    def end_episode(self, agent: str) -> Delta:
        self.last_seen.pop(agent, None)
        return Delta(removed=list(self.facts.pop(agent, {}).values()))

    def learn(self, agent: str) -> list[Triple]:
        if self.llm is None:
            raise ValueError("learn() needs an llm")
        recent = self.units.get(agent, [])[-self.window:]
        if not recent:
            return []
        known = self.learned.setdefault(agent, {})
        reply = self.llm.chat([{"role": "system", "content": SYSTEM_PROMPT},
                               {"role": "user", "content": self._prompt(recent, known)}],
                              schema=CAUSAL_SCHEMA)
        try:
            items = json.loads(reply)["triples"]
        except (json.JSONDecodeError, KeyError, TypeError):
            items = None
        if not isinstance(items, list):
            log.warning("learn(%s): reply was not the expected JSON", agent)
            return []
        fresh = []
        for item in (i for i in items if isinstance(i, dict)):
            triple = Triple(str(item.get("object1", "")).strip(), str(item.get("relation", "")),
                            str(item.get("object2", "")).strip())
            if self._valid([triple], allowed=CAUSAL) and triple.key() not in known:
                known[triple.key()] = triple
                fresh.append(triple)
        return fresh

    def _valid(self, triples: list[Triple], allowed: tuple[str, ...] | None = None) -> list[Triple]:
        good = []
        for t in triples:
            if (t.predicate in BY_NAME and (allowed is None or t.predicate in allowed)
                    and t.subject and t.object and t.subject != t.object):
                good.append(t)
            else:
                self.dropped += 1
                log.debug("dropped %r", t)
        return good

    def _prompt(self, units: list[Unit], known: dict[tuple, Triple]) -> str:
        steps = [{k: v for k, v in {"round": u.round, "before": u.state, "action": u.action,
                                    "after": u.observation, "outcome": u.outcome}.items()
                  if v is not None} for u in units]
        relations = "\n".join(f"- {r.name}: {r.description}" for r in RELATIONS if r.kind == "causal")
        already = "\n".join(f"- {t.subject} {t.predicate} {t.object}" for t in known.values()) or "- none yet"
        return (f"Recent steps of one agent, oldest first. Each has what it saw before, what it "
                f"did, what it sees now, and how well things stood afterwards (higher is better):\n"
                f"{json.dumps(steps)}\n\nRelations you may use:\n{relations}\n\n"
                f"Causal facts already written:\n{already}\n\n"
                "Write only NEW causal facts that these steps support.")


SYSTEM_PROMPT = (
    "You turn an agent's recent experience into causal knowledge that other agents can use "
    "in other situations of the same kind. Write facts about kinds of actions and their "
    "results, not about one particular moment. Name every thing explicitly and concretely, "
    "never with pronouns or vague words like 'it' or 'the other one'. Write nothing the "
    "steps do not support; an empty list is a fine answer."
)


def demo():
    def read(observation: dict) -> list[Triple]:
        a = observation["agent"]
        return ([Triple(a, "CONNECTED_TO", n) for n in observation.get("neighbors", [])]
                + [Triple(a, "HAS_STATE", f"charge={observation['charge']}")]
                + [Triple(a, "FLIES_TO", "base")])

    class Scripted(LiteLLMProvider):
        def __init__(self, reply: dict):
            super().__init__("scripted")
            self.reply, self.prompts = reply, []

        def chat(self, messages, temperature=0.6, schema=None):
            self.prompts.append(messages[-1]["content"])
            return json.dumps(self.reply)

    ex = Extractor(read)
    first = ex.observe("d", 0, {"agent": "d", "neighbors": ["x", "y"], "charge": "full"})
    assert {t.key() for t in first.added} == {("d", "CONNECTED_TO", "x"), ("d", "CONNECTED_TO", "y"),
                                              ("d", "HAS_STATE", "charge=full")}
    assert first.removed == [] and ex.dropped == 1, "FLIES_TO is not in the relation set"

    same = ex.observe("d", 1, {"agent": "d", "neighbors": ["x", "y"], "charge": "full"})
    assert same.added == [] and same.removed == [], "nothing changed"

    drop = ex.observe("d", 2, {"agent": "d", "neighbors": ["x"], "charge": "empty"}, action={"go": "far"}, outcome=0.5)
    assert {t.key() for t in drop.added} == {("d", "HAS_STATE", "charge=empty")}
    assert {t.key() for t in drop.removed} == {("d", "HAS_STATE", "charge=full")}, \
        "the old temporal value is taken back; the unseen neighbour y is not"
    assert ("d", "CONNECTED_TO", "y") in ex.facts["d"]

    unit = ex.units["d"][2]
    assert unit.state == {"agent": "d", "neighbors": ["x", "y"], "charge": "full"}
    assert unit.action == {"go": "far"} and unit.outcome == 0.5 and ex.units["d"][0].state is None

    model = Scripted({"triples": [
        {"object1": "flying far", "relation": "CAUSES", "object2": "empty charge"},
        {"object1": "flying far", "relation": "HAS_STATE", "object2": "empty"},
        {"object1": "base", "relation": "CAUSES", "object2": "base"},
        {"object1": "charging", "relation": "PREVENTS", "object2": "empty charge"}]})
    ex.llm = model
    fresh = ex.learn("d")
    assert [t.key() for t in fresh] == [("flying far", "CAUSES", "empty charge"),
                                        ("charging", "PREVENTS", "empty charge")], fresh
    assert '"action": {"go": "far"}' in model.prompts[0] and '"charge": "full"' in model.prompts[0]
    assert "REQUIRES" in model.prompts[0] and "LOCATED_AT" not in model.prompts[0]
    assert ex.learn("d") == [], "already known, nothing new"
    assert "flying far CAUSES empty charge" in model.prompts[1], "known facts are shown"

    over = ex.end_episode("d")
    assert {t.key() for t in over.removed} == {("d", "CONNECTED_TO", "x"), ("d", "CONNECTED_TO", "y"),
                                               ("d", "HAS_STATE", "charge=empty")}
    again = ex.observe("d", 0, {"agent": "d", "neighbors": ["x"], "charge": "full"})
    assert len(again.added) == 2 and ex.units["d"][-1].state is None, "a new episode starts fresh"
    assert len(ex.units["d"]) == 4 and len(ex.learned["d"]) == 2, "units and learned facts stay"

    bad = Extractor(read, Scripted({"triples": "nonsense"}))
    bad.observe("d", 0, {"agent": "d", "charge": "full"})
    assert bad.learn("d") == []
    print("extractor demo ok: changes, taking back temporal facts only, units, causal step, episodes")


if __name__ == "__main__":
    demo()
