from __future__ import annotations

from collections.abc import Callable, Collection

from ash.extractor import Extractor
from ash.global_alignment.client import AlignmentClient
from ash.global_alignment.lookup import LookupRetriever
from ash.global_alignment.ppr import PPRRetriever
from ash.global_alignment.server import AlignmentConfig, AlignmentServer, RetrieverKind
from ash.kg import KGStore, Snapshottable, Triple
from ash.retrieval import Retriever
from ash.sharing import payload_bytes

Encoder = Callable[[list[str]], dict]


def make_retriever(store: KGStore, cfg: AlignmentConfig) -> Retriever[Triple]:
    if RetrieverKind(cfg.retriever) is RetrieverKind.ppr:
        return PPRRetriever(store, damping=cfg.ppr_damping, iters=cfg.ppr_iterations)
    return LookupRetriever(store)


class GlobalAlignmentSharing:

    def __init__(self, roles: Collection[str], extractor: Extractor, encode_fn: Encoder,
                 cfg: AlignmentConfig | None = None, relations: tuple | None = None):
        self.cfg = cfg or AlignmentConfig()
        self.extractor = extractor
        self.local = {role: KGStore() for role in roles}
        exact = self.cfg.attach_distance <= 0
        self.clients = {role: AlignmentClient(role, self.local[role], encode_fn,
                                              relations=relations, exact_names=exact)
                        for role in roles}
        self.server = AlignmentServer(self.cfg, relations=relations)
        self.retriever: Retriever[Triple] | None = None

    def record(self, role: str, round_id: int, observation: dict,
               action: dict | None) -> None:
        delta = self.extractor.observe(role, round_id, observation, action=action)
        self.clients[role].record(delta.added, delta.removed)

    def sync(self) -> dict:
        payloads = {role: client.send() for role, client in self.clients.items()}
        self.server.aggregate(list(payloads.values()))
        shared = KGStore(self.server.labeled_triples())
        self.retriever = make_retriever(shared, self.cfg)
        return {"shared": len(shared), "concepts": len(self.server.concepts.slots),
                "local": {role: len(store) for role, store in self.local.items()},
                "upload": {role: payload_bytes(p) for role, p in payloads.items()},
                **self.server.round_stats}

    def recall(self, terms: Collection[str], k: int) -> str:
        if self.retriever is None:
            return ""
        disputed = self.server.disputed()
        lines = []
        for fact in self.retriever.retrieve(terms, k=k):
            values = disputed.get((fact.subject, fact.predicate))
            lines.append(f"({fact.subject}, {fact.predicate}, {' | '.join(values)}) disputed"
                         if values else str(fact))
        return "\n".join(dict.fromkeys(lines))

    def stores(self) -> dict[str, Snapshottable]:
        return {"global": self.server, **self.local}
