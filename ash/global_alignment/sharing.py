from __future__ import annotations

from collections.abc import Callable, Collection

from ash.extractor import Extractor
from ash.global_alignment.client import AlignmentClient
from ash.global_alignment.lookup import LookupRetriever
from ash.global_alignment.ppr import PPRRetriever
from ash.global_alignment.server import AlignmentConfig, AlignmentServer, RetrieverKind
from ash.global_alignment.typed_ppr import TypedPPRRetriever
from ash.kg import KGStore, Snapshottable, Triple
from ash.retrieval import Retriever
from ash.sharing import payload_bytes

Encoder = Callable[[list[str]], dict]


def make_retriever(store: KGStore, cfg: AlignmentConfig, relations: tuple | None = None,
                   encode: Encoder | None = None,
                   cache: dict | None = None) -> Retriever[Triple]:
    kind = RetrieverKind(cfg.retriever)
    if kind is RetrieverKind.ppr:
        return PPRRetriever(store, damping=cfg.ppr_damping, iters=cfg.ppr_iterations)
    if kind is RetrieverKind.bm25:
        from ash.global_alignment.bm25 import BM25FactRetriever

        return BM25FactRetriever(store)
    if kind is RetrieverKind.dense:
        from ash.global_alignment.dense import DenseRetriever

        if encode is None:
            raise ValueError("dense retrieval needs an embedder")
        return DenseRetriever(store, encode, cache)
    if kind is RetrieverKind.typed_ppr:
        return TypedPPRRetriever(store, relations or (), damping=cfg.ppr_damping,
                                 iters=cfg.ppr_iterations)
    return LookupRetriever(store)


class GlobalAlignmentSharing:

    def __init__(self, roles: Collection[str], extractor: Extractor, encode_fn: Encoder,
                 cfg: AlignmentConfig | None = None, relations: tuple | None = None):
        self.cfg = cfg or AlignmentConfig()
        self.extractor = extractor
        self.encode_fn = encode_fn
        self.dense_cache: dict = {}
        self.local = {role: KGStore() for role in roles}
        exact = self.cfg.attach_distance <= 0
        self.clients = {role: AlignmentClient(role, self.local[role], encode_fn,
                                              relations=relations, exact_names=exact)
                        for role in roles}
        self.server = AlignmentServer(self.cfg, relations=relations)
        self.retrievers: dict[str, Retriever[Triple]] = {}

    def record(self, role: str, round_id: int, observation: dict,
               action: dict | None) -> None:
        delta = self.extractor.observe(role, round_id, observation, action=action)
        self.clients[role].record(delta.added, delta.removed, delta.round)

    def sync(self) -> dict:
        payloads = {role: client.send() for role, client in self.clients.items()}
        self.server.aggregate(list(payloads.values()))
        support = self._support()
        shared = self.server.labeled_triples()
        self.retrievers = {
            role: make_retriever(KGStore([t for t in shared if support[t] - {role}]),
                                 self.cfg, self.server.relations, self.encode_fn,
                                 self.dense_cache)
            for role in self.clients}
        return {"shared": len(shared), "concepts": len(self.server.concepts.slots),
                "local": {role: len(store) for role, store in self.local.items()},
                "upload": {role: payload_bytes(p) for role, p in payloads.items()},
                **self.server.round_stats}

    def _support(self) -> dict[tuple[str, str, str], set[str]]:
        labels = self.server._labels()
        return {(labels[s], self.server.relations[r].name, labels[o]): set(support)
                for (s, r, o), support in self.server.facts.items()}

    def recall_items(self, role: str, terms: Collection[str], k: int) -> list[str]:
        retriever = self.retrievers.get(role)
        if retriever is None or k <= 0:
            return []
        disputed = self.server.disputed()
        lines: list[str] = []
        for fact in retriever.retrieve(terms, k=k):
            values = disputed.get((fact.subject, fact.predicate))
            lines.append(f"({fact.subject}, {fact.predicate}, {' | '.join(values)}) disputed"
                         if values else str(fact))
        return list(dict.fromkeys(lines))

    def recall(self, role: str, terms: Collection[str], k: int) -> str:
        return "\n".join(self.recall_items(role, terms, k))

    def stores(self) -> dict[str, Snapshottable]:
        return {"global": self.server, **self.local}


def demo():
    from ash.kg import Triple

    def read(observation: dict) -> list[Triple]:
        return [Triple(*fact) for fact in observation["facts"]]

    sharing = GlobalAlignmentSharing(["scout", "committer"], Extractor(read),
                                     lambda names: {}, AlignmentConfig(attach_distance=0.0))
    assert sharing.recall("committer", ["n0"], 4) == "", "nothing before the first sync"
    own = [(f"n{i}", "HAS_STATE", "Yes") for i in range(10)]
    foreign = [("n0", "CONNECTED_TO", f"n{i}") for i in range(1, 7)]
    sharing.record("committer", 0, {"facts": own}, None)
    sharing.record("scout", 0, {"facts": foreign}, None)
    sharing.sync()

    committer = sharing.recall("committer", ["n0", "n1", "n2", "n3", "n4", "n5", "n6"], 4)
    assert len(committer.splitlines()) == 4 and "HAS_STATE" not in committer, \
        "own facts are dropped before ranking, so k facts from the other agent still arrive"
    scout = sharing.recall("scout", ["n0", "n1"], 8)
    assert scout and "CONNECTED_TO" not in scout, "the scout gets the committer's facts, not its own"

    sharing.record("scout", 1, {"facts": [("n3", "HAS_STATE", "Yes")]}, None)
    sharing.sync()
    assert "(n3, HAS_STATE, Yes)" in sharing.recall("committer", ["n3"], 8), \
        "a fact both agents uploaded still reaches each of them"
    print("global_alignment sharing demo ok: no echo, own facts filtered before ranking, "
          "shared facts still returned")


if __name__ == "__main__":
    demo()
