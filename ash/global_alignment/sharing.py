from __future__ import annotations

from collections.abc import Callable, Collection

from ash.extractor import Extractor, Reader
from ash.global_alignment.client import AlignmentClient
from ash.global_alignment.ppr import PPRRetriever
from ash.global_alignment.server import AlignmentConfig, AlignmentServer
from ash.kg import KGStore, Snapshottable

Encoder = Callable[[list[str]], dict]


class GlobalAlignmentSharing:

    def __init__(self, roles: Collection[str], read: Reader, encode_fn: Encoder,
                 cfg: AlignmentConfig | None = None):
        self.extractor = Extractor(read)
        self.local = {role: KGStore() for role in roles}
        self.clients = {role: AlignmentClient(role, self.local[role], encode_fn) for role in roles}
        self.server = AlignmentServer(cfg)
        self.retriever: PPRRetriever | None = None

    def record(self, role: str, round_id: int, observation: dict,
               action: dict | None, outcome: float) -> None:
        delta = self.extractor.observe(role, round_id, observation, action=action, outcome=outcome)
        self.local[role].add(delta.added)

    def sync(self) -> dict:
        self.server.aggregate([client.send() for client in self.clients.values()])
        frame = self.server.broadcast()
        for client in self.clients.values():
            client.receive(frame)
        shared = KGStore(self.server.labeled_triples())
        self.retriever = PPRRetriever(shared)
        return {"shared": len(shared), "slots": len(self.server.concepts.slots),
                "local": {role: len(store) for role, store in self.local.items()}}

    def recall(self, terms: Collection[str], k: int) -> str:
        if self.retriever is None:
            return ""
        return "\n".join(str(t) for t in self.retriever.retrieve(terms, k=k))

    def stores(self) -> dict[str, Snapshottable]:
        return {"global": self.server, **self.local}
