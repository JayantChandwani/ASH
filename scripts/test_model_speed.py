"""Timed model A/B on CPU-to-GPU ollama: qwen2.5:0.5b (flash) vs qwen2.5:7b.

Typed outputs, independent arm (isolates model quality from sharing), same
env seeds. Reports orders/episode and wall time per arm.

Run:  python scripts/test_model_speed.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from ash.hemac.env import HemacConfig
from ash.hemac.runner import run_protocol

RESULTS = Path(__file__).parent.parent / "outputs" / "model_speed_ab"
SEEDS, ROUNDS, CYCLES = 1, 3, 30
ENV_CFG = Path(__file__).parent.parent / "ash" / "configs" / "hemac" / "default.json"

for model in ("qwen2.5:0.5b", "qwen2.5:7b"):
    cfg = HemacConfig.from_json(ENV_CFG)
    cfg.max_cycles = CYCLES
    cfg.render_mode = "rgb_array"
    print(f"=== model: {model} ===")
    run_protocol(cfg, arm="independent", seeds=SEEDS, rounds=ROUNDS, typed=True,
                 model=model, out_dir=RESULTS / model.replace(":", "_"))
