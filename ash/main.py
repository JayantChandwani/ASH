from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import hydra
from hydra.core.config_store import ConfigStore
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from ash.config import Config
from ash.logger import get_logger, setup_logging

log = get_logger(__name__)

ConfigStore.instance().store(name="base_config", node=Config)


@hydra.main(config_path="configs", config_name="config", version_base=None)
def main(raw: DictConfig) -> None:
    cfg = cast(Config, OmegaConf.to_object(raw))
    setup_logging(cfg.debug)
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    log.info("composed config:\n%s", OmegaConf.to_yaml(raw))

    from ash.agentsnet.runner import run_from_config
    result = run_from_config(cfg, output_dir)

    (output_dir / "results.json").write_text(json.dumps(
        {"config": OmegaConf.to_container(raw, resolve=True), **result}, indent=2))
    log.info("score %.3f, shared %d, results -> %s", result["score"], result["shared"],
             output_dir / "results.json")


if __name__ == "__main__":
    main()
