"""A/B smoke: typed (schema-constrained) vs untyped (free-text) LLM actions.

Same model (qwen2.5:7b on ollama), same prompts, same env seeds; knowledge
sharing off (arm=independent) so the ONLY variable is the output format.
Metric: orders per episode + fallbacks (LLM failures / unparseable replies).

Run:  python scripts/test_typed_outputs.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from ash.hemac.env import HemacConfig
from ash.hemac.runner import run_protocol

RESULTS = Path(__file__).parent.parent / "outputs" / "typed_ab"
SEEDS, ROUNDS, CYCLES = 1, 5, 30

for typed in (True, False):
    cfg = HemacConfig.from_json(
        Path(__file__).parent.parent / "ash" / "configs" / "hemac" / "default.json")
    cfg.max_cycles = CYCLES
    cfg.render_mode = "rgb_array"
    label = "typed" if typed else "untyped"
    print(f"=== arm: {label} ===")
    run_protocol(cfg, arm="independent", seeds=SEEDS, rounds=ROUNDS,
                 typed=typed, out_dir=RESULTS / label)
