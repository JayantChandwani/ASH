from __future__ import annotations

from collections.abc import Callable, Collection

from ash.extractor import Extractor
from ash.global_alignment.client import AlignmentClient
from ash.global_alignment.ppr import PPRRetriever
from ash.global_alignment.server import AlignmentConfig, AlignmentServer
from ash.kg import KGStore, Snapshottable
from ash.sharing import payload_bytes

Encoder = Callable[[list[str]], dict]


class GlobalAlignmentSharing:

    def __init__(self, roles: Collection[str], extractor: Extractor, encode_fn: Encoder,
                 cfg: AlignmentConfig | None = None, relations: tuple | None = None):
        self.extractor = extractor
        self.relations = relations
        self.local = {role: KGStore() for role in roles}
        self.clients = {role: AlignmentClient(role, self.local[role], encode_fn,
                                              relations=relations) for role in roles}
        self.server = AlignmentServer(cfg, relations=relations)
        self.retriever: PPRRetriever | None = None

    def record(self, role: str, round_id: int, observation: dict,
               action: dict | None) -> None:
        delta = self.extractor.observe(role, round_id, observation, action=action)
        self.clients[role].record(delta.added, delta.removed)

    def sync(self) -> dict:
        payloads = {role: client.send() for role, client in self.clients.items()}
        self.server.aggregate(list(payloads.values()))
        frame = self.server.broadcast()
        for client in self.clients.values():
            client.receive(frame)
        shared = KGStore(self.server.labeled_triples())
        self.retriever = PPRRetriever(shared)
        return {"shared": len(shared), "slots": len(self.server.concepts.slots),
                "local": {role: len(store) for role, store in self.local.items()},
                "upload": {role: payload_bytes(p) for role, p in payloads.items()},
                "download": dict.fromkeys(self.clients, payload_bytes(frame)),
                **self.server.round_stats}

    def recall(self, terms: Collection[str], k: int) -> str:
        if self.retriever is None:
            return ""
        disputed = self.server.disputed()
        lines = []
        for t in self.retriever.retrieve(terms, k=k):
            values = disputed.get((t.subject, t.predicate))
            lines.append(f"({t.subject}, {t.predicate}, {' | '.join(values)}) disputed"
                         if values else str(t))
        return "\n".join(dict.fromkeys(lines))

    def stores(self) -> dict[str, Snapshottable]:
        return {"global": self.server, **self.local}
