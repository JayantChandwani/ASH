"""v2 entry point. Phase 1: compose the YAML config and print it.

Logic lands in later phases; this file only proves the Hydra scaffolding
works: ``python -m ash.main`` shows the composed config, and any value
overrides from the CLI (e.g. ``simulation.global_rounds=2``).
``debug=true`` (or ``ASH_DEBUG=1``) drops log output to DEBUG level.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf

from ash.fl.simulation import SimulationConfig
from ash.logger import get_logger, setup_logging

log = get_logger(__name__)


@dataclass
class Config:
    debug: bool = False
    simulation: SimulationConfig = field(default_factory=SimulationConfig)


ConfigStore.instance().store(name="base_config", node=Config)


@hydra.main(config_path="configs", config_name="config", version_base=None)
def main(cfg: Config) -> None:
    setup_logging(cfg.debug)
    log.debug("composed config:\n%s", OmegaConf.to_yaml(cfg))
    print(OmegaConf.to_yaml(cfg))


if __name__ == "__main__":
    main()
