"""FL simulation scaffolding: counts and seeds, nothing else.

The dataset runner owns the round (episodes, KG extraction, metrics,
checkpoint format) and passes it in as ``round_fn``. This module only
loops ``global_rounds`` times, seeds the stdlib RNG, and collects
per-round results. Deliberately torch-free and payload-agnostic so
non-simulation datasets reuse it unchanged.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass
class SimulationConfig:
    global_rounds: int = 10
    local_epochs: int = 5
    seed: int = 0


def run_simulation(config: SimulationConfig,
                   round_fn: Callable[[int, SimulationConfig], Any],
                   on_round: Callable[[int, Any], None] | None = None) -> list[Any]:
    """Call ``round_fn(round_id, config)`` per round; return its results.

    ``round_fn`` does one full round however its dataset needs (e.g.
    broadcast -> receive -> fit -> send -> aggregate) and returns that
    round's record in whatever shape it likes. ``on_round`` (optional)
    observes each result — use it for checkpointing/logging without
    coupling this loop to any storage format.
    """
    import random

    random.seed(config.seed)
    results: list[Any] = []
    for rd in range(config.global_rounds):
        res = round_fn(rd, config)
        results.append(res)
        if on_round is not None:
            on_round(rd, res)
    return results


def demo() -> None:
    """Self-check: a counting round through the generic endpoints."""
    from ash.fl.client import FLClient
    from ash.fl.server import FLServer

    class Counter(FLClient):
        def __init__(self, name: str):
            self.name = name
            self.value = 0

        def fit(self, epochs: int = 1, *args: Any, **kwargs: Any) -> int:
            self.value += epochs
            return self.value

        def send(self) -> tuple[str, int]:
            return (self.name, self.value)

        def receive(self, message: int) -> None:
            self.value = max(self.value, int(message))

    class MaxServer(FLServer):
        def __init__(self):
            self.best = 0

        def aggregate(self, contributions: list, *args: Any, **kwargs: Any) -> int:
            self.best = max([self.best] + [v for _, v in contributions])
            return self.best

        def broadcast(self, *args: Any, **kwargs: Any) -> int:
            return self.best

    server, clients = MaxServer(), [Counter("A"), Counter("B")]

    def round_fn(rd: int, cfg: SimulationConfig) -> dict:
        msg = server.broadcast()
        for c in clients:
            c.receive(msg)
            c.fit(cfg.local_epochs)
        best = server.aggregate([c.send() for c in clients])
        return {"round": rd, "best": best}

    seen: list[int] = []
    out = run_simulation(SimulationConfig(global_rounds=3, local_epochs=2),
                         round_fn, on_round=lambda rd, res: seen.append(rd))
    assert seen == [0, 1, 2], seen
    assert [r["best"] for r in out] == [2, 4, 6], out
    print("simulation demo ok: scaffolding loops, dataset owns the round")


if __name__ == "__main__":
    demo()
