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

from ash.logger import get_logger

log = get_logger(__name__)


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
    log.info("simulation: %d rounds, %d local epochs, seed %d",
             config.global_rounds, config.local_epochs, config.seed)
    results: list[Any] = []
    for rd in range(config.global_rounds):
        res = round_fn(rd, config)
        results.append(res)
        log.debug("round %d done: %r", rd, res)
        if on_round is not None:
            on_round(rd, res)
    return results
