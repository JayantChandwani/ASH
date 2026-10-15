from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum

from ash.global_alignment.relations import BY_NAME, RELATIONS
from ash.kg import Triple
from ash.llm_providers import LiteLLMProvider, triple_schema
from ash.logger import get_logger

log = get_logger(__name__)

Reader = Callable[[dict], list[Triple]]
FactKey = tuple[str, str, str]

EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "asserted": {"type": "array", "items": triple_schema([r.name for r in RELATIONS])},
        "retracted": {"type": "array", "items": triple_schema([r.name for r in RELATIONS])},
    },
    "required": ["asserted", "retracted"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "You keep the shared knowledge of one agent in a team. The other agents cannot see what "
    "this agent sees; they only learn it from the facts you write. Read the agent's recent "
    "steps and its current facts, then write knowledge triples.\n"
    "Write facts about the world the agent observed, and lessons its steps show, such as what "
    "an action caused. Use only the relations listed. Name things exactly as they appear in "
    "the steps, never with pronouns or vague words.\n"
    "Assert only facts that are new. Retract one of the agent's current facts when the steps "
    "show it no longer holds. Write nothing the steps do not support; empty lists are fine."
)


class ExtractorMode(str, Enum):
    llm = "llm"
    rules = "rules"


@dataclass
class ExtractorConfig:
    mode: ExtractorMode = ExtractorMode.llm
    window: int = 4


@dataclass(frozen=True)
class Unit:

    round: int
    state: dict | None
    action: dict | None
    observation: dict


@dataclass
class Delta:
    added: list[Triple] = field(default_factory=list)
    removed: list[Triple] = field(default_factory=list)


def canonical(t: Triple) -> Triple:
    if t.predicate in BY_NAME and BY_NAME[t.predicate].symmetric and t.object < t.subject:
        return Triple(t.object, t.predicate, t.subject)
    return t


def fact_key(t: Triple) -> FactKey:
    return canonical(t).key()


class Extractor:
    def __init__(self, read: Reader | None = None, llm: LiteLLMProvider | None = None,
                 window: int = 4, contexts: Mapping[str, str] | None = None):
        if read is None and llm is None:
            raise ValueError("an extractor needs a reader or an llm")
        self.read = read
        self.llm = llm
        self.window = window
        self.contexts = dict(contexts or {})
        self.units: dict[str, list[Unit]] = {}
        self.last_seen: dict[str, dict] = {}
        self.facts: dict[str, dict[FactKey, Triple]] = {}
        self.dropped = 0

    def observe(self, agent: str, round_id: int, observation: dict,
                action: dict | None = None) -> Delta:
        self.units.setdefault(agent, []).append(
            Unit(round_id, self.last_seen.get(agent), action, observation))
        self.last_seen[agent] = observation
        own = self.facts.setdefault(agent, {})
        if self.llm is not None:
            asserted, retracted = self._from_llm(agent, own)
        else:
            asserted, retracted = self._from_rules(observation, own)
        return self._apply(own, asserted, retracted)

    def _from_rules(self, observation: dict, own: dict[FactKey, Triple]) -> tuple[list, list]:
        if self.read is None:
            raise ValueError("rules mode needs a reader")
        now = {fact_key(t): t for t in self._valid(self.read(observation))}
        gone = [t for k, t in own.items() if k not in now and BY_NAME[t.predicate].temporal]
        return list(now.values()), gone

    def _from_llm(self, agent: str, own: dict[FactKey, Triple]) -> tuple[list, list]:
        if self.llm is None:
            raise ValueError("llm mode needs an llm")
        reply = self.llm.chat([{"role": "system", "content": SYSTEM_PROMPT},
                               {"role": "user", "content": self._prompt(agent, own)}],
                              schema=EXTRACTION_SCHEMA)
        try:
            parsed = json.loads(reply)
        except json.JSONDecodeError:
            parsed = None
        if not isinstance(parsed, dict):
            log.warning("extract(%s): reply was not the expected JSON", agent)
            return [], []
        asserted = self._valid(self._triples(parsed.get("asserted")))
        retracted = []
        for t in self._triples(parsed.get("retracted")):
            if fact_key(t) in own:
                retracted.append(t)
            else:
                self.dropped += 1
                log.debug("dropped retraction of a fact %s does not hold: %r", agent, t)
        return asserted, retracted

    @staticmethod
    def _triples(items) -> list[Triple]:
        if not isinstance(items, list):
            return []
        return [Triple(str(i.get("object1", "")).strip(), str(i.get("relation", "")),
                       str(i.get("object2", "")).strip()) for i in items if isinstance(i, dict)]

    @staticmethod
    def _apply(own: dict[FactKey, Triple], asserted: Iterable[Triple],
               retracted: Iterable[Triple]) -> Delta:
        asserted = [canonical(t) for t in asserted]
        retracted = [canonical(t) for t in retracted]
        removed: dict[FactKey, Triple] = {}
        for t in retracted:
            key = fact_key(t)
            if key in own:
                removed[key] = own.pop(key)
        added: dict[FactKey, Triple] = {}
        for t in asserted:
            key = fact_key(t)
            if key in own:
                continue
            if BY_NAME[t.predicate].single_valued:
                for other in [k for k, o in own.items()
                              if o.subject == t.subject and o.predicate == t.predicate]:
                    removed[other] = own.pop(other)
            own[key] = t
            added[key] = t
        both = removed.keys() & added.keys()
        return Delta(added=[t for k, t in added.items() if k not in both],
                     removed=[t for k, t in removed.items() if k not in both])

    def _valid(self, triples: list[Triple]) -> list[Triple]:
        good = []
        for t in triples:
            if t.predicate in BY_NAME and t.subject and t.object and t.subject != t.object:
                good.append(t)
            else:
                self.dropped += 1
                log.debug("dropped %r", t)
        return good

    def _prompt(self, agent: str, own: dict[FactKey, Triple]) -> str:
        steps = [{k: v for k, v in {"round": u.round, "before": u.state, "action": u.action,
                                    "after": u.observation}.items() if v is not None}
                 for u in self.units.get(agent, [])[-self.window:]]
        relations = "\n".join(
            f"- {r.name}: {r.description}"
            + "".join(f" [{p}]" for p in ("temporal", "single_valued", "symmetric") if getattr(r, p))
            for r in RELATIONS)
        current = "\n".join(f"- {t}" for t in own.values()) or "- none yet"
        context = self.contexts.get(agent, "")
        return ((f"The agent's role and task:\n{context}\n\n" if context else "")
                + f"Recent steps of the agent, oldest first. Each has what it saw before, what it "
                  f"did, and what it sees now:\n{json.dumps(steps)}\n\n"
                  f"Relations you may use:\n{relations}\n\n"
                  f"The agent's current facts:\n{current}")


def demo():
    def read(observation: dict) -> list[Triple]:
        a = observation["agent"]
        return ([Triple(a, "CONNECTED_TO", n) for n in observation.get("neighbors", [])]
                + [Triple(a, "HAS_STATE", observation["charge"])]
                + [Triple(a, "FLIES_TO", "base")])

    class Scripted(LiteLLMProvider):
        def __init__(self, replies: list):
            super().__init__("scripted")
            self.replies, self.prompts = list(replies), []

        def chat(self, messages, temperature=None, schema=None):
            self.prompts.append(messages[-1]["content"])
            reply = self.replies.pop(0)
            return reply if isinstance(reply, str) else json.dumps(reply)

    ex = Extractor(read)
    first = ex.observe("d", 0, {"agent": "d", "neighbors": ["x", "y"], "charge": "full"})
    assert {t.key() for t in first.added} == {("d", "CONNECTED_TO", "x"), ("d", "CONNECTED_TO", "y"),
                                              ("d", "HAS_STATE", "full")}
    assert first.removed == [] and ex.dropped == 1, "FLIES_TO is not in the relation set"
    same = ex.observe("d", 1, {"agent": "d", "neighbors": ["x", "y"], "charge": "full"})
    assert same.added == [] and same.removed == [], "nothing changed"
    drop = ex.observe("d", 2, {"agent": "d", "neighbors": ["x"], "charge": "empty"}, action={"go": "far"})
    assert {t.key() for t in drop.added} == {("d", "HAS_STATE", "empty")}
    assert {t.key() for t in drop.removed} == {("d", "HAS_STATE", "full")}, \
        "the old temporal value is taken back; the unseen neighbour y is not"
    unit = ex.units["d"][2]
    assert unit.state is not None and unit.state["charge"] == "full" and unit.action == {"go": "far"}
    flipped = ex.observe("x", 0, {"agent": "x", "neighbors": ["d"], "charge": "full"})
    assert ("d", "CONNECTED_TO", "x") in {fact_key(t) for t in flipped.added}
    again = ex.observe("x", 1, {"agent": "x", "neighbors": ["d"], "charge": "full"})
    assert again.added == [] and len(ex.facts["x"]) == 2, "a symmetric fact is kept once"

    def triple(s, r, o):
        return {"object1": s, "relation": r, "object2": o}

    model = Scripted([
        {"asserted": [triple("n0", "CONNECTED_TO", "n1"), triple("n0", "HAS_STATE", "Yes"),
                      triple("n0", "HOVERS_OVER", "n2")],
         "retracted": [triple("n5", "HAS_STATE", "No")]},
        {"asserted": [triple("n1", "CONNECTED_TO", "n0"), triple("n0", "HAS_STATE", "No"),
                      triple("setting n0 to Yes", "CAUSES", "a higher score")],
         "retracted": []},
        {"asserted": [], "retracted": [triple("n0", "CONNECTED_TO", "n1")]},
        "not json",
    ])
    llm = Extractor(llm=model, window=2, contexts={"scout": "You are the Scout."})
    a = llm.observe("scout", 0, {"agent": "scout", "inspected": {"n0": ["n1"]}})
    assert {t.key() for t in a.added} == {("n0", "CONNECTED_TO", "n1"), ("n0", "HAS_STATE", "Yes")}
    assert llm.dropped == 2, "an unknown relation and a retraction of a fact not held are dropped"
    b = llm.observe("scout", 1, {"agent": "scout", "inspected": {"n1": ["n0"]}}, action={"inspect": "n1"})
    assert {t.key() for t in b.added} == {("n0", "HAS_STATE", "No"),
                                          ("setting n0 to Yes", "CAUSES", "a higher score")}
    assert {t.key() for t in b.removed} == {("n0", "HAS_STATE", "Yes")}, \
        "a single-valued fact replaces the agent's own old value"
    c = llm.observe("scout", 2, {"agent": "scout", "inspected": None}, action={"inspect": "n2"})
    assert c.added == [] and {t.key() for t in c.removed} == {("n0", "CONNECTED_TO", "n1")}, \
        "the llm can retract a non-temporal fact"
    assert llm.observe("scout", 3, {"agent": "scout"}) == Delta(), "a broken reply changes nothing"

    from ash.kg import KGStore
    store = KGStore()
    flip = Extractor(llm=Scripted([
        {"asserted": [triple("Tyler", "CONNECTED_TO", "Sam")], "retracted": []},
        {"asserted": [triple("Sam", "CONNECTED_TO", "Tyler")],
         "retracted": [triple("Tyler", "CONNECTED_TO", "Sam")]},
        {"asserted": [], "retracted": [triple("Sam", "CONNECTED_TO", "Tyler")]}]))
    for step in range(3):
        delta = flip.observe("scout", step, {"agent": "scout"})
        store.remove(delta.removed)
        store.add(delta.added)
        assert set(store.triples) == set(flip.facts["scout"].values()), \
            "a symmetric fact written either way round keeps store and extractor in step"
    assert store.triples == [], "the retraction removed it from the store too"
    assert canonical(Triple("b", "CONNECTED_TO", "a")) == Triple("a", "CONNECTED_TO", "b")

    second = model.prompts[1]
    assert "You are the Scout." in second and "(n0, HAS_STATE, Yes)" in second
    assert all(r.name in second for r in RELATIONS), "every global relation is offered"
    assert "[temporal]" in second and "[symmetric]" in second
    assert '"action": {"inspect": "n1"}' in second
    assert '"round": 0' not in model.prompts[2], "only the last window steps are shown"
    print("extractor demo ok: rules diff, symmetric kept once, llm asserts and retracts with "
          "every relation, single-valued replacement, bad replies change nothing")


if __name__ == "__main__":
    demo()
