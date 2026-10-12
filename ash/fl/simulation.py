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
