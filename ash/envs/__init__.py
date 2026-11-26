from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ash.env import Env

if TYPE_CHECKING:
    from ash.config import Config


def make_env(cfg: Config, **kwargs: Any) -> Env:
    if cfg.dataset == "webshop":
        from ash.envs.webshop.env import WebShopEnv

        return WebShopEnv(cfg.webshop, rounds=cfg.simulation.global_rounds,
                          local_epochs=cfg.simulation.local_epochs)
    if cfg.dataset == "alfworld":
        from ash.envs.alfworld.multi import MultiAgentAlfWorld

        return MultiAgentAlfWorld(cfg.alfworld, rounds=cfg.simulation.global_rounds,
                                  local_epochs=cfg.simulation.local_epochs)
    from ash.envs.agentsnet.registry import make_env as graph_env

    return graph_env(cfg.env, rounds=cfg.simulation.global_rounds,
                     local_epochs=cfg.simulation.local_epochs, **kwargs)


def reader_for(cfg: Config):
    if cfg.dataset == "webshop":
        from ash.envs.webshop.extractor import read_observation

        return read_observation
    if cfg.dataset == "alfworld":
        from ash.envs.alfworld.extractor import read_observation

        return read_observation
    from ash.envs.agentsnet.extractor import read_observation

    return read_observation


def writer_for(cfg: Config):
    if cfg.dataset == "webshop":
        from ash.envs.webshop.extractor import write_observation

        return write_observation
    if cfg.dataset == "alfworld":
        from ash.envs.alfworld.extractor import write_observation

        return write_observation
    from ash.envs.agentsnet.extractor import write_observation

    return write_observation
