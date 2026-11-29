from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from ash.global_alignment import relations as schema
from ash.kg import Triple
from ash.llm_providers import LiteLLMProvider, triple_schema
from ash.logger import get_logger
from ash.prompts import load

log = get_logger(__name__)

Reader = Callable[[dict], list[Triple]]
FactKey = tuple[str, str, str]

def extraction_schema(relations: tuple) -> dict:
    names = [r.name for r in relations]
    return {
        "type": "object",
        "properties": {
            "asserted": {"type": "array", "items": triple_schema(names)},
        },
        "required": ["asserted"],
        "additionalProperties": False,
    }

SYSTEM_PROMPT = load("extractor")


class ExtractorMode(StrEnum):
    llm = "llm"
    rules = "rules"


class ExtractorLayout(StrEnum):
    window = "window"
    newest = "newest"


@dataclass
class ExtractorConfig:
    mode: ExtractorMode = ExtractorMode.llm
    window: int = 4
    layout: ExtractorLayout = ExtractorLayout.window
    show_own_facts: bool = True
    guidelines: bool = False
    grounding: bool = False
    forms: bool = False
    role_context: bool = True
    ignore_keys: list[str] = field(default_factory=lambda: ["terms", "score", "feedback",
                                                            "steps_left"])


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
    round: int = 0


def canonical(t: Triple, by_name: dict | None = None) -> Triple:
    known = schema.BY_NAME if by_name is None else by_name
    if t.predicate in known and known[t.predicate].symmetric and t.object < t.subject:
        return Triple(t.object, t.predicate, t.subject)
    return t


def fact_key(t: Triple, by_name: dict | None = None) -> FactKey:
    return canonical(t, by_name).key()


def role_head(context: str) -> str:
    return f"The agent's role and task:\n{context}\n\n" if context else ""


def steps_text(units: list[Unit], layout: ExtractorLayout, verb: str) -> str:
    steps = [{k: v for k, v in {"round": u.round, "before": u.state, "action": u.action,
                                "after": u.observation}.items() if v is not None}
             for u in units]
    if ExtractorLayout(layout) is ExtractorLayout.newest:
        return ("Earlier steps (context only, do not extract from them):\n"
                f"{json.dumps(steps[:-1])}\n\n"
                f"Newest step ({verb} only from this):\n{json.dumps(steps[-1])}")
    return ("Recent steps of the agent, oldest first. Each has what it saw before, "
            f"what it did, and what it sees now:\n{json.dumps(steps)}")


class Extractor:
    def __init__(self, read: Reader | None = None, llm: LiteLLMProvider | None = None,
                 window: int = 4, contexts: Mapping[str, str] | None = None,
                 relations: tuple | None = None,
                 layout: str = ExtractorLayout.window,
                 show_own_facts: bool = True, guidelines: bool = False,
                 grounding: bool = False, forms: bool = False,
                 role_context: bool = True,
                 ignore_keys: Iterable[str] = ("terms", "score", "feedback", "steps_left")):
        if read is None and llm is None:
            raise ValueError("an extractor needs a reader or an llm")
        self.read = read
        self.llm = llm
        self.window = window
        self.contexts = dict(contexts or {})
        self.layout = ExtractorLayout(layout)
        self.show_own_facts = show_own_facts
        self.guidelines = guidelines
        self.grounding = grounding
        self.forms = forms
        self.role_context = role_context
        self.ignore_keys = tuple(ignore_keys)
        self.ungrounded = 0
        self.relations = tuple(relations) if relations else schema.RELATIONS
        self.by_name = schema.by_name(self.relations)
        self.allowed: dict[str, tuple] = {}
        self.schemas: dict[str, dict] = {}
        self.units: dict[str, list[Unit]] = {}
        self.last_seen: dict[str, dict] = {}
        self.facts: dict[str, dict[FactKey, Triple]] = {}
        self.dropped = 0

    def observe(self, agent: str, round_id: int, observation: dict,
                action: dict | None = None) -> Delta:
        visible = {k: v for k, v in observation.items() if k not in self.ignore_keys}
        self.units.setdefault(agent, []).append(
            Unit(round_id, self.last_seen.get(agent), action, visible))
        self.last_seen[agent] = visible
        own = self.facts.setdefault(agent, {})
        if self.llm is not None:
            asserted = self._from_llm(agent, own, observation)
        else:
            asserted = self._from_rules(observation)
        return self._apply(own, asserted, round_id)

    def _from_rules(self, observation: dict) -> list[Triple]:
        if self.read is None:
            raise ValueError("rules mode needs a reader")
        return list({fact_key(t, self.by_name): t
                     for t in self._valid(self.read(observation))}.values())

    def _relations_for(self, agent: str) -> tuple:
        if agent not in self.allowed:
            self.allowed[agent] = schema.visible(self.relations, agent)
        return self.allowed[agent]

    def _schema_for(self, agent: str) -> dict:
        if agent not in self.schemas:
            self.schemas[agent] = extraction_schema(self._relations_for(agent))
        return self.schemas[agent]

    def _from_llm(self, agent: str, own: dict[FactKey, Triple],
                  observation: dict | None = None) -> list[Triple]:
        if self.llm is None:
            raise ValueError("llm mode needs an llm")
        reply = self.llm.chat([{"role": "system", "content": SYSTEM_PROMPT},
                               {"role": "user", "content": self._prompt(agent, own)}],
                              schema=self._schema_for(agent))
        try:
            parsed = json.loads(reply)
        except json.JSONDecodeError:
            parsed = None
        if not isinstance(parsed, dict):
            log.warning("extract(%s): reply was not the expected JSON", agent)
            return []
        triples = self._valid(self._triples(parsed.get("asserted")),
                              schema.by_name(self._relations_for(agent)))
        if self.grounding and observation is not None:
            triples = self._grounded(triples, observation)
        return triples

    def _grounded(self, triples: list[Triple], observation: dict) -> list[Triple]:
        text = json.dumps({k: v for k, v in observation.items()
                           if k not in self.ignore_keys}).lower()
        role = str(observation.get("agent", "")).lower()
        kept = []
        for t in triples:
            allowed = {v.lower() for v in self.by_name[t.predicate].values}
            subject_ok = t.subject.lower() in text or t.subject.lower() == role
            object_ok = (t.object.lower() in text or t.object.lower() == role
                         or t.object.lower() in allowed)
            if subject_ok and object_ok:
                kept.append(t)
            else:
                self.ungrounded += 1
                log.debug("ungrounded %r", t)
        return kept

    @staticmethod
    def _triples(items) -> list[Triple]:
        if not isinstance(items, list):
            return []
        return [Triple(str(i.get("object1", "")).strip(), str(i.get("relation", "")),
                       str(i.get("object2", "")).strip()) for i in items if isinstance(i, dict)]

    def _apply(self, own: dict[FactKey, Triple], asserted: Iterable[Triple],
               round_id: int) -> Delta:
        removed: dict[FactKey, Triple] = {}
        added: dict[FactKey, Triple] = {}
        for t in (canonical(t, self.by_name) for t in asserted):
            key = fact_key(t, self.by_name)
            if key in own:
                continue
            group = schema.conflict_group(self.relations, t.predicate)
            for other in [k for k, o in own.items()
                          if o.subject == t.subject and o.predicate in group]:
                removed[other] = own.pop(other)
            own[key] = t
            added[key] = t
        both = removed.keys() & added.keys()
        return Delta(added=[t for k, t in added.items() if k not in both],
                     removed=[t for k, t in removed.items() if k not in both],
                     round=round_id)

    def _valid(self, triples: list[Triple], known: dict | None = None) -> list[Triple]:
        names = self.by_name if known is None else known
        good = []
        for t in triples:
            if t.predicate in names and t.subject and t.object and t.subject != t.object:
                literal = self._literal(names[t.predicate], t.object)
                if literal is not None:
                    good.append(Triple(t.subject, t.predicate, literal))
                    continue
            self.dropped += 1
            log.debug("dropped %r", t)
        return good

    @staticmethod
    def _literal(relation, value: str) -> str | None:
        if not relation.values:
            return value
        return next((v for v in relation.values if v.lower() == value.lower()), None)

    def _prompt(self, agent: str, own: dict[FactKey, Triple]) -> str:
        units = self.units.get(agent, [])[-self.window:]
        relations = schema.describe(self._relations_for(agent), guidelines=self.guidelines,
                                    forms=self.forms)
        context = self.contexts.get(agent, "") if self.role_context else ""
        prompt = (f"{role_head(context)}{steps_text(units, self.layout, 'extract facts')}"
                  f"\n\nRelations you may use:\n{relations}")
        if self.show_own_facts:
            current = "\n".join(f"- {t}" for t in own.values()) or "- none yet"
            prompt += f"\n\nThe agent's current facts:\n{current}"
        return prompt


def demo():
    from dataclasses import replace

    OPEN = tuple(replace(r, observed_by=()) for r in schema.RELATIONS)
    HOUSE = tuple(replace(r, observed_by=()) for r in schema.load("alfworld"))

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
    assert first.round == 0, "a delta carries the round the facts were seen in"
    assert {t.key() for t in first.added} == {("d", "CONNECTED_TO", "x"), ("d", "CONNECTED_TO", "y"),
                                              ("d", "HAS_STATE", "full")}
    assert first.removed == [] and ex.dropped == 1, "FLIES_TO is not in the relation set"
    same = ex.observe("d", 1, {"agent": "d", "neighbors": ["x", "y"], "charge": "full"})
    assert same.added == [] and same.removed == [], "nothing changed"
    drop = ex.observe("d", 2, {"agent": "d", "neighbors": ["x"], "charge": "empty"}, action={"go": "far"})
    assert {t.key() for t in drop.added} == {("d", "HAS_STATE", "empty")}
    assert {t.key() for t in drop.removed} == {("d", "HAS_STATE", "full")}, \
        "the new single-valued value replaces the old one; the unseen neighbour y stays"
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
                      triple("n0", "HOVERS_OVER", "n2")]},
        {"asserted": [triple("n1", "CONNECTED_TO", "n0"), triple("n0", "HAS_STATE", "No"),
                      triple("n0", "CONNECTED_TO", "z9")]},
        {"asserted": []},
        "not json",
    ])
    llm = Extractor(relations=OPEN, llm=model, window=2, contexts={"scout": "You are the Scout."})
    a = llm.observe("scout", 0, {"agent": "scout", "inspected": {"n0": ["n1"]}})
    assert {t.key() for t in a.added} == {("n0", "CONNECTED_TO", "n1"), ("n0", "HAS_STATE", "Yes")}
    assert llm.dropped == 1, "an unknown relation is dropped"
    b = llm.observe("scout", 1, {"agent": "scout", "inspected": {"n1": ["n0"]}}, action={"inspect": "n1"})
    assert {t.key() for t in b.added} == {("n0", "HAS_STATE", "No"),
                                          ("n0", "CONNECTED_TO", "z9")}
    assert {t.key() for t in b.removed} == {("n0", "HAS_STATE", "Yes")}, \
        "a single-valued fact replaces the agent's own old value"

    flat = Extractor(relations=schema.plain(OPEN), llm=Scripted([
        {"asserted": [triple("n0", "HAS_STATE", "Yes")]},
        {"asserted": [triple("n0", "HAS_STATE", "No")]}]))
    flat.observe("scout", 0, {"agent": "scout"})
    flat.observe("scout", 1, {"agent": "scout"})
    assert set(flat.facts["scout"]) == {("n0", "HAS_STATE", "Yes"),
                                        ("n0", "HAS_STATE", "No")}, \
        "properties off: a changed value leaves both values, which is the E5 condition"
    c = llm.observe("scout", 2, {"agent": "scout", "inspected": None}, action={"inspect": "n2"})
    assert c == Delta(round=2) and ("n0", "CONNECTED_TO", "n1") in llm.facts["scout"], \
        "a fact is never withdrawn, only replaced by a newer value"
    assert llm.observe("scout", 3, {"agent": "scout"}) == Delta(round=3), \
        "a broken reply changes nothing"

    from ash.kg import KGStore
    store = KGStore()
    flip = Extractor(relations=OPEN, llm=Scripted([
        {"asserted": [triple("Tyler", "CONNECTED_TO", "Sam")]},
        {"asserted": [triple("Sam", "CONNECTED_TO", "Tyler")]}]))
    for step in range(2):
        delta = flip.observe("scout", step, {"agent": "scout"})
        store.remove(delta.removed)
        store.add(delta.added)
        assert set(store.triples) == set(flip.facts["scout"].values()), \
            "a symmetric fact written either way round keeps store and extractor in step"
    assert len(store) == 1, "written both ways round, the edge is stored once"
    assert canonical(Triple("b", "CONNECTED_TO", "a")) == Triple("a", "CONNECTED_TO", "b")

    def placed(observation: dict) -> list[Triple]:
        return [Triple(*f) for f in observation["facts"]]

    house = Extractor(placed, relations=HOUSE)
    house.observe("scout", 0, {"facts": [("mug 1", "inReceptacle", "shelf 1")]})
    taken = house.observe("scout", 1, {"facts": [("mug 1", "holds", "scout")]})
    assert {t.key() for t in taken.removed} == {("mug 1", "inReceptacle", "shelf 1")}, \
        "a shared slot: once held, the object is no longer on the shelf"
    assert list(house.facts["scout"]) == [("mug 1", "holds", "scout")]

    second = model.prompts[1]
    assert "You are the Scout." in second and "(n0, HAS_STATE, Yes)" in second
    assert all(r.name in second for r in OPEN), "every global relation is offered"
    assert "[single_valued]" in second and "[symmetric]" in second
    assert "retract" not in second.lower()
    assert '"action": {"inspect": "n1"}' in second
    assert '"round": 0' not in model.prompts[2], "only the last window steps are shown"

    newest_model = Scripted([{"asserted": []}, {"asserted": []}])
    newest = Extractor(relations=OPEN, llm=newest_model, window=3, layout=ExtractorLayout.newest,
                       show_own_facts=False)
    newest.observe("scout", 0, {"agent": "scout", "inspected": {"n0": ["n1"]}})
    newest.observe("scout", 1, {"agent": "scout", "inspected": {"n1": ["n2"]}},
                   action={"inspect": "n1"})
    body = newest_model.prompts[-1]
    earlier, _, latest = body.partition("Newest step (extract facts only from this):")
    assert "Earlier steps (context only, do not extract from them):" in earlier
    assert '"round": 0' in earlier and '"round": 0' not in latest, \
        "earlier steps sit under the context heading only"
    assert '"round": 1' in latest
    assert "current facts" not in body, "own facts are left out when switched off"

    quiet = Scripted([{"asserted": []}])
    Extractor(relations=OPEN, llm=quiet).observe("scout", 0, {"agent": "scout", "inspected": {}})
    assert "Counts:" not in quiet.prompts[-1], "guidelines are off by default"
    guided = Scripted([{"asserted": []}])
    Extractor(relations=OPEN, llm=guided, guidelines=True).observe("scout", 0, {"agent": "scout",
                                                               "inspected": {}})
    assert "Counts:" in guided.prompts[-1] and "Does not count:" in guided.prompts[-1]

    ghostly = Extractor(relations=OPEN, llm=Scripted([{"asserted": [triple("n0", "CONNECTED_TO", "ghost"),
                                                     triple("n0", "HAS_STATE", "Yes")]}]),
                        grounding=True)
    kept = ghostly.observe("scout", 0, {"agent": "scout", "inspected": {"n0": ["n1"]},
                                        "answers": {"n0": "Yes"}, "terms": ["ghost"]})
    assert {t.key() for t in kept.added} == {("n0", "HAS_STATE", "Yes")}, kept.added
    assert ghostly.ungrounded == 1, "a name that appears only under terms is not grounded"

    held = Extractor(llm=Scripted([{"asserted": [triple("mug 1", "holds", "scout")]}]),
                     relations=HOUSE, grounding=True)
    kept = held.observe("scout", 0, {"agent": "scout",
                                     "observation": "On the desk 1, you see a mug 1."})
    assert {t.key() for t in kept.added} == {("mug 1", "holds", "scout")}, \
        "the agent's own role name is always grounded"

    closed = Extractor(llm=Scripted([{"asserted": [triple("drawer 1", "opened", "False")]}]),
                       relations=HOUSE, grounding=True)
    kept = closed.observe("scout", 0, {"agent": "scout",
                                       "observation": "The drawer 1 is closed."})
    assert {t.key() for t in kept.added} == {("drawer 1", "opened", "False")}, \
        "a declared literal need not appear in the text"
    scout_schema = json.dumps(Extractor(llm=Scripted([{"asserted": []}]))._schema_for("scout"))
    assert "CONNECTED_TO" in scout_schema and "HAS_STATE" not in scout_schema, \
        "a role is offered only the relations its action space can observe"
    committer_schema = json.dumps(
        Extractor(llm=Scripted([{"asserted": []}]))._schema_for("committer"))
    assert "HAS_STATE" in committer_schema and "CONNECTED_TO" not in committer_schema

    restricted = Extractor(llm=Scripted([{"asserted": [
        triple("n0", "CONNECTED_TO", "n1"), triple("n0", "HAS_STATE", "Yes")]}]))
    kept = restricted.observe("committer", 0, {"agent": "committer",
                                               "answers": {"n0": "Yes"}})
    assert {t.key() for t in kept.added} == {("n0", "HAS_STATE", "Yes")}, kept.added
    assert restricted.dropped == 1, "a relation the role cannot observe never becomes a fact"

    cased = Extractor(llm=Scripted([{"asserted": [triple("drawer 1", "opened", "true"),
                                                  triple("drawer 2", "opened", "ajar")]}]),
                      relations=HOUSE)
    kept = cased.observe("scout", 0, {"agent": "scout",
                                      "observation": "The drawer 1 is open. The drawer 2 is ajar."})
    assert {t.key() for t in kept.added} == {("drawer 1", "opened", "True")}, \
        "a declared literal is matched whatever its case, and anything else is dropped"

    tasked = Scripted([{"asserted": []}, {"asserted": []}])
    for role_context in (True, False):
        Extractor(llm=tasked, contexts={"scout": "ROLE PROMPT"}, role_context=role_context,
                  layout=ExtractorLayout.newest).observe("scout", 0, {"agent": "scout"})
    assert "ROLE PROMPT" in tasked.prompts[0] and "ROLE PROMPT" not in tasked.prompts[1], \
        "role_context=False keeps the acting agent's task out of the extractor"

    shaped = Scripted([{"asserted": []}, {"asserted": []}])
    for forms in (False, True):
        Extractor(llm=shaped, relations=HOUSE, forms=forms).observe(
            "scout", 0, {"agent": "scout", "observation": ""})
    assert "Form: (mug 1, inReceptacle, desk 1)" in shaped.prompts[1]
    assert "Form:" not in shaped.prompts[0], "forms are shown only when switched on"
    listener = Scripted([{"asserted": []}])
    Extractor(llm=listener).observe("scout", 0, {"agent": "scout", "text": "mug 1 on desk 1",
                                              "terms": ["secretterm"], "score": 0.75,
                                              "steps_left": 3})
    seen = listener.prompts[-1]
    assert "mug 1 on desk 1" in seen and not any(s in seen for s in ("secretterm", "0.75",
                                                                      "steps_left")), \
        "the llm extractor never sees terms, score or steps left, as the notes writer does not"

    print("extractor demo ok: rules diff, symmetric kept once, llm asserts with every relation, "
          "single-valued and shared-slot replacement, nothing withdrawn, bad replies change nothing")


if __name__ == "__main__":
    demo()
