"""Federated communication logic: generic endpoints + round scaffolding.

Method-agnostic: ``FLClient`` (fit/send/receive) and ``FLServer``
(aggregate/broadcast) fix only the directions of communication — payload
schemas, training, and round order belong to the method (``ash/fede/``)
and the dataset runner. ``run_simulation`` is deliberately thin: it loops
``SimulationConfig.global_rounds`` and collects whatever the dataset's
``round_fn`` returns.

Pickle compat: checkpoints pickled as ``ash.fl.server.FedServer`` /
``ash.fl.client.FedClient`` still resolve (lazy ``__getattr__`` delegates
to ``ash.fede`` without a circular import).
"""
from __future__ import annotations

from typing import Any

from ash.fl.client import FLClient
from ash.fl.server import FLServer
from ash.fl.simulation import SimulationConfig, run_simulation


def __getattr__(name: str) -> Any:
    if name == "FedServer":
        from ash.fede.server import FedServer
        return FedServer
    if name == "FedClient":
        from ash.fede.client import FedClient
        return FedClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["FLClient", "FLServer", "SimulationConfig", "run_simulation"]
