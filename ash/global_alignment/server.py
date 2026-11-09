from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch

from ash.fl.server import FLServer
from ash.global_alignment.concepts import ConceptStore
from ash.global_alignment.relations import RELATIONS, Relation, by_name
from ash.logger import get_logger

log = get_logger(__name__)

Key = tuple[int, int, int]
SlotKey = tuple[int, int]


@dataclass
class AlignmentConfig:
    attach_distance: float = 0.25
    ppr_damping: float = 0.85
    ppr_iterations: int = 20


class AlignmentServer(FLServer):

    def __init__(self, cfg: AlignmentConfig | None = None,
                 relations: tuple | None = None):
        self.cfg = cfg or AlignmentConfig()
        self.relations = tuple(relations) if relations else RELATIONS
        self.by_name = by_name(self.relations)
        self.concepts = ConceptStore(attach_distance=self.cfg.attach_distance)
        self._known_words: dict[tuple[str, str], int] = {}
        self.facts: dict[Key, dict[str, int]] = {}
        self.slots: dict[SlotKey, set[Key]] = {}
        self.round = 0
        self.overruled = 0
        self._opened: dict[SlotKey, int] = {}
        self.round_stats: dict = {}

    def key(self, s: int, r: int, o: int) -> Key:
        return (min(s, o), r, max(s, o)) if self.relations[r].symmetric else (s, r, o)

    def retract(self, source: str, key: Key) -> None:
        support = self.facts.get(key)
        if support is None:
            return
        support.pop(source, None)
        if not support:
            self._delete(key)

    def _conflict_relations(self, r: int) -> list[int]:
        relation = self.relations[r]
        group = [r] if relation.single_valued else []
        if relation.shared_slot:
            group += [i for i, other in enumerate(self.relations)
                      if i != r and other.shared_slot == relation.shared_slot]
        return sorted(set(group))

    def assert_fact(self, source: str, key: Key) -> None:
        s, r, _ = key
        for conflict in self._conflict_relations(r):
            for other in list(self.slots.get((s, conflict), ())):
                if other == key:
                    continue
                support = self.facts[other]
                support.pop(source, None)
                if not support:
                    self._delete(other)
                elif max(support.values()) < self.round:
                    self.overruled += 1
                    self._delete(other)
        self.slots.setdefault((s, r), set()).add(key)
        self.facts.setdefault(key, {})[source] = self.round

    def _delete(self, key: Key) -> None:
        del self.facts[key]
        s, r, _ = key
        values = self.slots.get((s, r))
        if values is not None:
            values.discard(key)
            if not values:
                del self.slots[(s, r)]

    def aggregate(self, contributions: list[dict]) -> dict:
        self.round += 1
        for payload in contributions:
            source = payload.get("source", "?")
            for name, emb in payload.get("entities", []):
                if (source, name) not in self._known_words:
                    self._known_words[(source, name)] = self.concepts.attach_or_mint(
                        emb, name, source)
        for payload in contributions:
            source = payload.get("source", "?")
            for s_name, r, o_name in payload.get("retracted", []):
                key = self._ground(source, s_name, r, o_name)
                if key is not None:
                    self.retract(source, key)
        for payload in contributions:
            source = payload.get("source", "?")
            for s_name, r, o_name in payload.get("asserted", []):
                key = self._ground(source, s_name, r, o_name)
                if key is not None:
                    self.assert_fact(source, key)
        self._track_disputes()
        log.debug("aggregate round %d: %d facts, %d slots, %r", self.round, len(self.facts),
                  len(self.concepts.slots), self.round_stats)
        return self.broadcast()

    def _ground(self, source: str, s_name: str, r: int, o_name: str) -> Key | None:
        s = self._known_words.get((source, s_name))
        o = self._known_words.get((source, o_name))
        return None if s is None or o is None or s == o else self.key(s, r, o)

    def _track_disputes(self) -> None:
        open_now = {slot for slot, values in self.slots.items() if len(values) > 1}
        for slot in open_now - self._opened.keys():
            self._opened[slot] = self.round
        closed = [slot for slot in self._opened if slot not in open_now]
        lifetimes = [self.round - self._opened.pop(slot) for slot in closed]
        self.round_stats = {"disputes": len(open_now), "resolved": len(lifetimes),
                            "lifetimes": lifetimes, "overruled": self.overruled}

    def relation_matrices(self) -> dict[int, torch.Tensor]:
        n = len(self.concepts.slots)
        matrices: dict[int, torch.Tensor] = {}
        for s, r, o in self.facts:
            G = matrices.setdefault(r, torch.zeros(n, n))
            G[s, o] = 1.0
            if self.relations[r].symmetric:
                G[o, s] = 1.0
        return matrices

    def _prototypes(self) -> torch.Tensor:
        return torch.stack([s.prototype for s in self.concepts.slots])

    def broadcast(self) -> dict:
        n = len(self.concepts.slots)
        protos = (self._prototypes().detach().clone() if n else
                  torch.zeros(0, 0))
        return {"prototypes": protos,
                "labels": [s.label for s in self.concepts.slots],
                "relation_matrices": self.relation_matrices()}

    def labeled_triples(self) -> list[tuple[str, str, str]]:
        labels = [s.label for s in self.concepts.slots]
        return list(dict.fromkeys(
            (labels[s], self.relations[r].name, labels[o]) for s, r, o in self.facts))

    def disputed(self) -> dict[tuple[str, str], list[str]]:
        labels = [s.label for s in self.concepts.slots]
        return {(labels[s], self.relations[r].name): sorted(labels[o] for _, _, o in values)
                for (s, r), values in self.slots.items() if len(values) > 1}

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
    assert server.round_stats["disputes"] == 2 and server.overruled == 1, \
        "retracting a fact that was already overruled does nothing"
    assert server.disputed() == {("A", "HAS_STATE"): ["Maybe", "Yes"],
                                 ("B", "HAS_STATE"): ["No", "Yes"]}

    clients["s2"].record([t("A", "Maybe")], [t("A", "Yes")])
    clients["s3"].record([t("B", "Maybe")], [])
    sync()
    assert state("A") == {"Maybe"}, "resolved by retraction: s2 moved to Maybe"
    a_key = next(k for k in server.facts if k[0] == server._known_words[("s1", "A")]
                 and RELATIONS[k[1]].name == "HAS_STATE")
    assert server.facts[a_key] == {"s1": 3, "s2": 4}
    assert state("B") == {"Maybe"}, "resolved by newer information from a third source"
    assert server.round_stats["disputes"] == 0 and server.round_stats["lifetimes"] == [1, 1]
    assert server.overruled == 3

    clients["s1"].record([], [t("A", "C", "CONNECTED_TO")])
    sync()
    assert set(server.facts[edge_key]) == {"s2"}, "s1 only removes its own support"
    clients["s2"].record([], [t("C", "A", "CONNECTED_TO")])
    clients["s3"].record([t("D", "Yes")], [])
    clients["s3"].record([], [t("D", "Yes")])
    payload = clients["s3"].send()
    assert payload["asserted"] == [] and payload["retracted"] == [], "added then removed: nothing sent"
    server.aggregate([c.send() for c in clients.values()] + [payload])
    assert edge_key not in server.facts, "the edge goes when its last supporter retracts"
    assert all(len(c.store) == len(set(c.store.triples)) for c in clients.values())
    assert clients["s1"].store.triples == [t("A", "Maybe"), t("B", "Yes")], \
        "a client keeps its own view, even of a value the server overruled"

    same = server._known_words[("s1", "A")]
    server._known_words[("s1", "a_twin")] = same
    assert server._ground("s1", "A", 1, "a_twin") is None, \
        "two words aligned to one slot never make a self-loop"

    matrices = server.relation_matrices()
    assert set(matrices) == {next(i for i, r in enumerate(RELATIONS) if r.name == "HAS_STATE")}

    shared = (Relation("IN", "subject is inside object", temporal=True,
                       single_valued=True, shared_slot="location"),
              Relation("HELD_BY", "subject is carried by object", temporal=True,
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
    print("server demo ok: the server stamps the round, newest round wins, retraction removes "
          "own support, same-round dispute, both ways a dispute ends, "
          "symmetric facts stored once, and relations sharing a slot displace each other")


if __name__ == "__main__":
    demo()
