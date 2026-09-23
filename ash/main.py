"""Global protocol-runner CLI: choose the environment (dataset) here, run
the knowledge-sharing ladder on it.

Examples:
  python -m ash.main --env hemac --arm fede --seeds 1 --rounds 1 --cycles 6   # smoke
  python -m ash.main --env hemac --arm fede --seeds 5 --rounds 10 --cycles 60 # frozen protocol
  python -m ash.main --env agentsnet                                          # pending M0-het
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import simple_parsing

ENVS = ("hemac", "agentsnet")


@dataclass
class MainConfig:
    env: Literal["hemac", "agentsnet"] = "hemac"
    arm: Literal["fede", "independent"] = "fede"
    seeds: int = 5
    rounds: int = 10
    cycles: int = 60                 # max_cycles / max episode length
    epochs: int = 5                  # local training epochs per round
    seed0: int = 0
    strategy: bool = False           # extract strategic triples from own transitions
    share_lexicon: bool = False      # share the strategic verb rows (fede arm)
    temperature: float = 0.6         # LLM sampling temperature for the agents
    typed: bool = True               # schema-constrained agent outputs
    out_dir: Path = Path("outputs")
    env_config: Path | None = None   # default: ash/configs/<env>/<default>.json


def main():
    parser = simple_parsing.ArgumentParser()
    parser.add_arguments(MainConfig, dest="main")
    args = parser.parse_args().main

    if args.env == "hemac":
        from ash.hemac.env import HemacConfig
        from ash.hemac.runner import run_protocol

        env_config = args.env_config or (
            Path(__file__).parent / "configs" / "hemac" / "default.json")
        cfg = HemacConfig.from_json(env_config)
        cfg.max_cycles = args.cycles
        cfg.render_mode = "rgb_array"
        run_protocol(cfg, arm=args.arm, seeds=args.seeds, rounds=args.rounds,
                     local_epochs=args.epochs, seed0=args.seed0,
                     strategy_on=args.strategy, share_lexicon=args.share_lexicon,
                     temperature=args.temperature, typed=args.typed,
                     out_dir=args.out_dir)
    elif args.env == "agentsnet":
        raise NotImplementedError(
            "AgentsNet-het protocol pending M0-het (see docs/kg_v3_design.md §9); "
            "the frozen protocol must be registered before runs.")
    else:
        raise ValueError(f"unknown env {args.env!r}; choices: {ENVS}")


if __name__ == "__main__":
    main()
