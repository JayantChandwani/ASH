from __future__ import annotations

from typing import Any

from ash.config import Config
from ash.env import Env


def make_env(cfg: Config, **kwargs: Any) -> Env:
    if cfg.dataset == "webshop":
        from ash.webshop.env import WebShopEnv

        return WebShopEnv(cfg.webshop, rounds=cfg.simulation.global_rounds,
                          local_epochs=cfg.simulation.local_epochs)
    if cfg.dataset == "alfworld":
        from ash.alfworld.env import AlfWorldEnv

        return AlfWorldEnv(cfg.alfworld, rounds=cfg.simulation.global_rounds,
                           local_epochs=cfg.simulation.local_epochs)
    from ash.agentsnet.registry import make_env as graph_env

    return graph_env(cfg.env, rounds=cfg.simulation.global_rounds,
                     local_epochs=cfg.simulation.local_epochs, **kwargs)


def reader_for(cfg: Config):
    if cfg.dataset == "webshop":
        from ash.webshop.extractor import read_observation

        return read_observation
    if cfg.dataset == "alfworld":
        from ash.alfworld.extractor import read_observation

        return read_observation
    from ash.agentsnet.extractor import read_observation

    return read_observation


def revisioner_for(cfg: Config):
    if cfg.dataset == "webshop":
        from ash.webshop.extractor import revise_observation

        return revise_observation
    if cfg.dataset == "alfworld":
        from ash.alfworld.extractor import revise_observation

        return revise_observation
    return None


def writer_for(cfg: Config):
    if cfg.dataset == "webshop":
        from ash.webshop.extractor import write_observation

        return write_observation
    if cfg.dataset == "alfworld":
        from ash.alfworld.extractor import write_observation

        return write_observation
    from ash.agentsnet.extractor import write_observation

    return write_observation
