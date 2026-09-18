"""Protocol runner CLI (FEDE_PLAN.md Step 5).

Examples:
  python -m ash.main --arm fede --seeds 1 --rounds 1 --cycles 6     # smoke
  python -m ash.main --arm fede --seeds 5 --rounds 10 --cycles 60  # frozen protocol
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import simple_parsing

from ash.env_hemac import HemacConfig
from ash.runner import run_protocol


@dataclass
class MainConfig:
    arm: Literal["fede", "independent"] = "fede"
    seeds: int = 5
    rounds: int = 10
    cycles: int = 60                 # max_cycles per episode
    epochs: int = 5                  # local training epochs per round
    seed0: int = 0
    strategy: bool = False           # extract strategic triples from own transitions
    share_lexicon: bool = False      # share the strategic verb rows (fede arm)
    temperature: float = 0.6         # LLM sampling temperature for the agents
    out_dir: Path = Path("outputs")
    env_config: Path = Path(__file__).parent / "configs" / "hemac" / "default.json"


def main():
    parser = simple_parsing.ArgumentParser()
    parser.add_arguments(MainConfig, dest="main")
    args = parser.parse_args().main

    cfg = HemacConfig.from_json(args.env_config)
    cfg.max_cycles = args.cycles
    cfg.render_mode = "rgb_array"

    run_protocol(cfg, arm=args.arm, seeds=args.seeds, rounds=args.rounds,
                 local_epochs=args.epochs, seed0=args.seed0,
                 strategy_on=args.strategy, share_lexicon=args.share_lexicon,
                 temperature=args.temperature, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
