"""AgentsNet-het protocol runner (Environment C).

Same role as ``ash/hemac/runner.py`` for HeMAC: builds the env from the
registered protocol config, runs the episode, reports the primary metric.
Protocol registration is pending (docs/kg_v3_design.md §9 / RESEARCH_PLAN
M0-het) — until registered, only smoke runs (single episode, default
config) are allowed.
"""
from __future__ import annotations

import json
from pathlib import Path

from ash.agentsnet.env import EnvConfig
from ash.agentsnet.tasks.coloring import ColoringEnv

_CONFIGS = Path(__file__).parent.parent / "configs" / "agentsnet"
_REGISTERED = ("coloring",)          # tasks with a registered protocol


def run_episode(cfg: EnvConfig) -> dict:
    """One episode: role-partitioned message rounds -> decisions -> score."""
    from ash.agentsnet.tasks.coloring import ColoringEnv

    env = ColoringEnv(cfg)
    env.run()
    answers = env.collect_answers()
    return {"answers": answers, "score": env.score(answers),
            "fallbacks": env.fallbacks, "parse_failures": env.parse_failures}


def main(cfg_path: str | None = None):
    cfg_path = cfg_path or str(_CONFIGS / "coloring.json")
    cfg = EnvConfig(**{k: v for k, v in json.loads(Path(cfg_path).read_text()).items() if not k.startswith("_")})
    result = run_episode(cfg)
    print(json.dumps(result, indent=1)[:600])
    return result


if __name__ == "__main__":
    main()
