from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import StrEnum

from ash.fl.server import FLServer
from ash.global_alignment.concepts import ConceptStore
from ash.global_alignment.relations import RELATIONS, Relation, by_name, conflict_group
from ash.logger import get_logger

log = get_logger(__name__)

FactKey = tuple[int, int, int]
SlotKey = tuple[int, int]
Support = dict[str, int]


class RetrieverKind(StrEnum):
    lookup = "lookup"
    ppr = "ppr"
    typed_ppr = "typed_ppr"


@dataclass
class AlignmentConfig:
    attach_distance: float = 0.0
    retriever: RetrieverKind = RetrieverKind.lookup
    ppr_damping: float = 0.85
    ppr_iterations: int = 20


class AlignmentServer(FLServer):

    def __init__(self, cfg: AlignmentConfig | None = None,
                 relations: tuple | None = None):
        self.cfg = cfg or AlignmentConfig()
        self.relations = tuple(relations) if relations else RELATIONS
        self.by_name = by_name(self.relations)
        self.concepts = ConceptStore(attach_distance=self.cfg.attach_distance)
        self.concept_of: dict[tuple[str, str], int] = {}
        self.facts: dict[FactKey, Support] = {}
        self.slots: dict[SlotKey, set[FactKey]] = {}
        self.round = 0
        self.overruled = 0
        self.round_stats: dict = {}
        self._dispute_opened: dict[SlotKey, int] = {}

    def broadcast(self) -> dict:
        return {}

    def aggregate(self, payloads: list[dict]) -> None:
        self.round += 1
        for payload in payloads:
            self._register_words(payload)
        for payload in payloads:
            self._assert_all(payload)
        self._track_disputes()
        log.debug("aggregate round %d: %d facts, %d concepts, %r", self.round,
                  len(self.facts), len(self.concepts.slots), self.round_stats)

    def _register_words(self, payload: dict) -> None:
        source = payload.get("source", "?")
        for name, embedding in payload.get("entities", []):
            if (source, name) not in self.concept_of:
                self.concept_of[(source, name)] = self.concepts.attach_or_mint(
                    embedding, name, source)

    def _assert_all(self, payload: dict) -> None:
        source = payload.get("source", "?")
        for subject, relation, obj in payload.get("asserted", []):
            key = self._ground(source, subject, relation, obj)
            if key is not None:
                self.assert_fact(source, key)

    def _ground(self, source: str, subject: str, relation: int, obj: str) -> FactKey | None:
        s = self.concept_of.get((source, subject))
        o = self.concept_of.get((source, obj))
        if s is None or o is None or s == o:
            return None
        return self.key(s, relation, o)

    def key(self, s: int, r: int, o: int) -> FactKey:
        return (min(s, o), r, max(s, o)) if self.relations[r].symmetric else (s, r, o)

    def assert_fact(self, source: str, key: FactKey) -> None:
        subject, relation, _ = key
        for rival in self._rivals(subject, relation, key):
            self._displace(source, rival)
        self.slots.setdefault((subject, relation), set()).add(key)
        self.facts.setdefault(key, {})[source] = self.round

    def _rivals(self, subject: int, relation: int, key: FactKey) -> list[FactKey]:
        group = conflict_group(self.relations, self.relations[relation].name)
        competing = [i for i, other in enumerate(self.relations) if other.name in group]
        return [other for r in competing for other in self.slots.get((subject, r), ())
                if other != key]

    def _displace(self, source: str, rival: FactKey) -> None:
        support = self.facts[rival]
        support.pop(source, None)
        if not support:
            self._delete(rival)
        elif max(support.values()) < self.round:
            self.overruled += 1
            self._delete(rival)

    def _delete(self, key: FactKey) -> None:
        del self.facts[key]
        subject, relation, _ = key
        values = self.slots.get((subject, relation))
        if values is not None:
            values.discard(key)
            if not values:
                del self.slots[(subject, relation)]

    def _track_disputes(self) -> None:
        open_now = {slot for slot, values in self.slots.items()
                    if len(values) > 1
                    and conflict_group(self.relations, self.relations[slot[1]].name)}
        for slot in open_now - self._dispute_opened.keys():
            self._dispute_opened[slot] = self.round
        closed = [slot for slot in self._dispute_opened if slot not in open_now]
        lifetimes = [self.round - self._dispute_opened.pop(slot) for slot in closed]
        self.round_stats = {"disputes": len(open_now), "resolved": len(lifetimes),
                            "lifetimes": lifetimes, "overruled": self.overruled}

    def _labels(self) -> list[str]:
        return [slot.label for slot in self.concepts.slots]

    def labeled_triples(self) -> list[tuple[str, str, str]]:
        labels = self._labels()
        return list(dict.fromkeys(
            (labels[s], self.relations[r].name, labels[o]) for s, r, o in self.facts))

    def disputed(self) -> dict[tuple[str, str], list[str]]:
        labels = self._labels()
        return {(labels[s], self.relations[r].name): sorted(labels[o] for _, _, o in values)
                for (s, r), values in self.slots.items()
                if len(values) > 1
                and conflict_group(self.relations, self.relations[r].name)}

    def snapshot(self) -> dict:
        nodes = [{"id": str(i), "label": slot.label, "aliases": dict(slot.aliases),
                  "mass": slot.mass, "source": slot.source}
                 for i, slot in enumerate(self.concepts.slots)]
        edges = [{"source": str(s), "relation": self.relations[r].name, "target": str(o),
                  "sources": sorted(support), "rounds": dict(support),
                  "disputed": len(self.slots.get((s, r), ())) > 1}
                 for (s, r, o), support in self.facts.items()]
        return {"nodes": nodes, "edges": edges}


def demo():
    import torch

    from ash.global_alignment.client import AlignmentClient
    from ash.kg import KGStore, Triple

    def encode(names: list[str]) -> dict[str, torch.Tensor]:
        out = {}
        for name in names:
            gen = torch.Generator().manual_seed(int(hashlib.sha256(name.encode()).hexdigest()[:8], 16))
            out[name] = torch.randn(64, generator=gen)
        return out

    server = AlignmentServer()
    clients = {n: AlignmentClient(n, KGStore(), encode) for n in ("s1", "s2", "s3")}

    def sync() -> set[tuple[str, str, str]]:
        server.aggregate([c.send() for c in clients.values()])
        return set(server.labeled_triples())

    def state(subject: str) -> set[str]:
        return {o for s, r, o in server.labeled_triples() if s == subject and r == "HAS_STATE"}

    def t(s: str, o: str, r: str = "HAS_STATE") -> Triple:
        return Triple(s, r, o)

    clients["s1"].record([t("A", "Yes"), t("A", "C", "CONNECTED_TO")], [])
    clients["s2"].record([t("C", "A", "CONNECTED_TO")], [])
    payloads = [client.send() for client in clients.values()]
    assert all(len(asserted) == 3 for p in payloads for asserted in p["asserted"]), \
        "the uplink carries no round; the server stamps it"
    server.aggregate(payloads)
    assert server.broadcast() == {}, "nothing is sent back to clients"
    assert server.round == 1, "one aggregate call is one round"
    shared = set(server.labeled_triples())
    assert state("A") == {"Yes"}
    a_state = next(k for k in server.facts if RELATIONS[k[1]].name == "HAS_STATE")
    assert server.facts[a_state] == {"s1": 1}, "the server's round, not one a client claimed"
    edges = [x for x in shared if x[1] == "CONNECTED_TO"]
    assert len(edges) == 1, "a symmetric fact from both directions is stored once"
    edge_key = next(k for k in server.facts if RELATIONS[k[1]].name == "CONNECTED_TO")
    assert set(server.facts[edge_key]) == {"s1", "s2"}

    clients["s2"].record([t("A", "No")], [])
    sync()
    assert state("A") == {"No"}, "a later round overrules the older value"
    assert server.overruled == 1

    clients["s1"].record([t("A", "Maybe")], [t("A", "Yes")])
    clients["s2"].record([t("A", "Yes")], [t("A", "No")])
    clients["s1"].record([t("B", "Yes")], [])
    clients["s2"].record([t("B", "No")], [])
    sync()
    assert state("A") == {"Maybe", "Yes"} and state("B") == {"No", "Yes"}, "same round: disputed"
    assert server.round_stats["disputes"] == 2 and server.overruled == 2, \
        "s1's newer Maybe overrules s2's older No"
    assert server.disputed() == {("A", "HAS_STATE"): ["Maybe", "Yes"],
                                 ("B", "HAS_STATE"): ["No", "Yes"]}

    clients["s2"].record([t("A", "Maybe")], [t("A", "Yes")])
    clients["s3"].record([t("B", "Maybe")], [])
    sync()
    assert state("A") == {"Maybe"}, "resolved when s2 moves to Maybe: its own older value goes"
    a_key = next(k for k in server.facts if k[0] == server.concept_of[("s1", "A")]
                 and RELATIONS[k[1]].name == "HAS_STATE")
    assert server.facts[a_key] == {"s1": 3, "s2": 4}
    assert state("B") == {"Maybe"}, "resolved by newer information from a third source"
    assert server.round_stats["disputes"] == 0 and server.round_stats["lifetimes"] == [1, 1]
    assert server.overruled == 4

    sync()
    assert set(server.facts[edge_key]) == {"s1", "s2"}, "a fact is never withdrawn"
    clients["s3"].record([t("D", "Yes")], [])
    clients["s3"].record([t("D", "No")], [t("D", "Yes")])
    payload = clients["s3"].send()
    assert len(payload["asserted"]) == 1 and "retracted" not in payload, \
        "replaced before sending: only the newest value goes up, and nothing is withdrawn"
    server.aggregate([c.send() for c in clients.values()] + [payload])
    assert state("D") == {"No"}
    assert all(len(c.store) == len(set(c.store.triples)) for c in clients.values())
    assert clients["s1"].store.triples == [t("A", "C", "CONNECTED_TO"), t("A", "Maybe"),
                                           t("B", "Yes")], \
        "a client keeps its own view, even of a value the server overruled"

    same = server.concept_of[("s1", "A")]
    server.concept_of[("s1", "a_twin")] = same
    assert server._ground("s1", "A", 1, "a_twin") is None, \
        "two words aligned to one concept never make a self-loop"

    shared = (Relation("IN", "subject is inside object",
                       single_valued=True, shared_slot="location"),
              Relation("HELD_BY", "subject is carried by object",
                       single_valued=True, shared_slot="location"))
    slot_server = AlignmentServer(relations=shared)
    slot_clients = {n: AlignmentClient(n, KGStore(), encode, relations=shared)
                    for n in ("s1", "s2")}
    slot_clients["s1"].record([Triple("mug", "IN", "desk"), Triple("pen", "IN", "desk")], [])
    slot_server.aggregate([c.send() for c in slot_clients.values()])
    assert {(s, r, o) for s, r, o in slot_server.labeled_triples()} == {
        ("mug", "IN", "desk"), ("pen", "IN", "desk")}

    slot_clients["s1"].record([Triple("mug", "HELD_BY", "s1")], [])
    slot_server.aggregate([c.send() for c in slot_clients.values()])
    after = {(s, r, o) for s, r, o in slot_server.labeled_triples()}
    assert ("mug", "HELD_BY", "s1") in after, after
    assert not any(s == "mug" and r == "IN" for s, r, _ in after), \
        "living in one slot: an object that is carried is no longer in a receptacle"
    assert ("pen", "IN", "desk") in after, "another object keeps its own slot"

    def refuse(names: list[str]) -> dict:
        raise AssertionError("exact names never call the embedder")

    exact_server = AlignmentServer(AlignmentConfig(attach_distance=0.0))
    exact_clients = {n: AlignmentClient(n, KGStore(), refuse, exact_names=True)
                     for n in ("scout", "executor")}
    exact_clients["scout"].record([t("A", "C", "CONNECTED_TO")], [])
    exact_clients["executor"].record([t("A", "Yes")], [])
    exact_payloads = [c.send() for c in exact_clients.values()]
    assert all(emb is None for p in exact_payloads for _, emb in p["entities"])
    exact_server.aggregate(exact_payloads)
    assert len(exact_server.concepts.slots) == 3, \
        "the same name from two agents is one concept: A, C and Yes"

    neighbour_server = AlignmentServer()
    neighbour_clients = {n: AlignmentClient(n, KGStore(), encode) for n in ("s1", "s2")}
    neighbour_clients["s1"].record([t("Cheryl", "Ashley", "CONNECTED_TO"),
                                    t("Cheryl", "Judy", "CONNECTED_TO"),
                                    t("Cheryl", "Tyler", "CONNECTED_TO")], [])
    neighbour_clients["s2"].record([t("Cheryl", "Zachary", "CONNECTED_TO")], [])
    neighbour_server.aggregate([c.send() for c in neighbour_clients.values()])
    listed = {o for s, r, o in neighbour_server.labeled_triples() if r == "CONNECTED_TO"}
    assert listed == {"Ashley", "Judy", "Tyler", "Zachary"}, listed
    assert neighbour_server.disputed() == {}, \
        "a neighbour list is many values, not a conflict"
    assert neighbour_server.round_stats["disputes"] == 0, neighbour_server.round_stats

    neighbour_clients["s1"].record([t("Cheryl", "Yes")], [])
    neighbour_clients["s2"].record([t("Cheryl", "No")], [])
    neighbour_server.aggregate([c.send() for c in neighbour_clients.values()])
    assert neighbour_server.disputed() == {("Cheryl", "HAS_STATE"): ["No", "Yes"]}, \
        "two values for a single-valued relation are still a dispute"
    print("server demo ok: the server stamps the round, newest round wins, a client's newer value "
          "replaces its own, same-round dispute, both ways a dispute ends, nothing withdrawn, "
          "symmetric facts stored once, relations sharing a slot displace each other, and "
          "many-valued relations never look disputed")


if __name__ == "__main__":
    demo()
