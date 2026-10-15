from __future__ import annotations

from collections.abc import Callable, Collection

from ash.extractor import Extractor
from ash.global_alignment.client import AlignmentClient
from ash.global_alignment.ppr import PPRRetriever
from ash.global_alignment.server import AlignmentConfig, AlignmentServer
from ash.kg import KGStore, Snapshottable

Encoder = Callable[[list[str]], dict]


class GlobalAlignmentSharing:

    def __init__(self, roles: Collection[str], extractor: Extractor, encode_fn: Encoder,
                 cfg: AlignmentConfig | None = None):
        self.extractor = extractor
        self.local = {role: KGStore() for role in roles}
        self.clients = {role: AlignmentClient(role, self.local[role], encode_fn) for role in roles}
        self.server = AlignmentServer(cfg)
        self.retriever: PPRRetriever | None = None

    def record(self, role: str, round_id: int, observation: dict,
               action: dict | None) -> None:
        delta = self.extractor.observe(role, round_id, observation, action=action)
        self.clients[role].record(delta.added, delta.removed, round_id)

    def sync(self) -> dict:
        self.server.aggregate([client.send() for client in self.clients.values()])
        frame = self.server.broadcast()
        for client in self.clients.values():
            client.receive(frame)
        shared = KGStore(self.server.labeled_triples())
        self.retriever = PPRRetriever(shared)
        return {"shared": len(shared), "slots": len(self.server.concepts.slots),
                "local": {role: len(store) for role, store in self.local.items()},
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
