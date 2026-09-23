"""A/B smoke: does FedE (+ lexicon sharing) improve over the typed independent
baseline, under typed (schema-constrained) outputs on CPU ollama?

Ladder (all typed, same seeds):
  independent (typed)  -> from outputs/typed_ab/typed  (mean 1.80)
  fede                 -> shared KG aggregation only
  fede + strategy + lexicon -> additionally strategic triples + shared verb rows

Run:  python scripts/test_fede_typed.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from ash.hemac.env import HemacConfig
from ash.hemac.runner import run_protocol

RESULTS = Path(__file__).parent.parent / "outputs" / "fede_typed_ab"
SEEDS, ROUNDS, CYCLES = 1, 5, 30
ENV_CFG = Path(__file__).parent.parent / "ash" / "configs" / "hemac" / "default.json"

RUNS = [
    ("fede", {}),
    ("fede_lexicon", {"strategy_on": True, "share_lexicon": True}),
]

for label, flags in RUNS:
    cfg = HemacConfig.from_json(ENV_CFG)
    cfg.max_cycles = CYCLES
    cfg.render_mode = "rgb_array"
    print(f"=== arm: {label} ===")
    run_protocol(cfg, arm="fede", seeds=SEEDS, rounds=ROUNDS, typed=True,
                 out_dir=RESULTS / label, **flags)
