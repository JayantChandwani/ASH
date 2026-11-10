from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

SCOUT = "scout"
EXECUTOR = "executor"
SOLO = "solo"
ROLES: tuple[str, ...] = (SCOUT, EXECUTOR)

SCOUT_PREFIXES = ("go to", "open", "close", "examine", "look", "inventory")
EXECUTOR_PREFIXES = ("go to", "take", "move", "heat", "cool", "clean", "use")
PREFIXES = {SCOUT: SCOUT_PREFIXES, EXECUTOR: EXECUTOR_PREFIXES}

SCOUT_PROMPT = (
    "You are the Scout. You move through a house and report what you find. You "
    "can go to a receptacle, open or close it, examine an object, look around, "
    "and check your inventory. You cannot pick anything up or change anything; "
    "the other agent does that.\n"
    "Facts the team has published are given to you. Prefer going somewhere "
    "nobody has reported yet, and say plainly what you find. Some tasks need two "
    "objects of the same kind, so keep looking until both have been found.\n"
    'Reply with JSON: {"action": "<one of the listed commands>"}.'
)

EXECUTOR_PROMPT = (
    "You are the Executor. You handle objects: pick them up, put them down, and "
    "clean, heat or cool them. You can also go to a receptacle. You cannot open "
    "containers.\n"
    "The task asks you to put an object somewhere, sometimes after cleaning, "
    "heating or cooling it. Some tasks need two objects of the same kind: then "
    "place both. Use the facts the team has published to find where things are "
    "instead of searching the house again.\n"
    'Reply with JSON: {"action": "<one of the listed commands>"}.'
)

SOLO_PROMPT = (
    "You work alone in a house. You can go to a receptacle, open or close it, "
    "examine an object, look around and check your inventory. You can also "
    "handle objects: pick them up, put them down, and clean, heat or cool them.\n"
    "The task asks you to put an object somewhere, sometimes after cleaning, "
    "heating or cooling it. Some tasks need two objects of the same kind: then "
    "place both. Remember what you have already seen instead of searching the "
    "same places again.\n"
    'Reply with JSON: {"action": "<one of the listed commands>"}.'
)

PROMPTS = {SCOUT: SCOUT_PROMPT, EXECUTOR: EXECUTOR_PROMPT}

STOPWORDS = frozenset({
    "welcome", "textworld", "alfred", "you", "are", "the", "and", "your",
    "see", "looking", "quickly", "around", "with", "for", "that", "this",
})


@dataclass
class AlfWorldConfig:
    split: bool = True
    train_eval: str = "eval_out_of_distribution"
    config_path: str = "ash/alfworld/config.yaml"
    max_steps: int = 50
    episode_steps: int = 200
    game_index: int = 0


def commands_for(role: str, commands: list[str]) -> list[str]:
    prefixes = PREFIXES.get(role)
    if prefixes is None:
        return list(commands)
    return [c for c in commands if c.startswith(prefixes)]


def task_line(text: str) -> str:
    match = re.search(r"Your task is to: (.+)", text)
    return match.group(1).strip().rstrip(".") if match else ""


class AlfWorldEnv:

    def __init__(self, cfg: AlfWorldConfig | None = None, rounds: int = 1,
                 local_epochs: int = 1, engine=None):
        self.cfg = cfg or AlfWorldConfig()
        self.rounds = rounds
        self.roles = ROLES if self.cfg.split else (SOLO,)
        self.local_epochs = local_epochs if self.cfg.split else local_epochs * len(ROLES)
        self.budget = rounds * self.local_epochs
        offered = dict(PROMPTS)
        self.prompts = offered if self.cfg.split else {SOLO: SOLO_PROMPT}
        self.used = dict.fromkeys(self.roles, 0)
        self.rejected = 0
        self.steps = 0
        self.won = False
        self.done = False
        self.observation = ""
        self.task = ""
        self.commands: list[str] = []
        self._env = engine if engine is not None else self._build()
        for _ in range(self.cfg.game_index + 1):
            self.reset()

    def _build(self):
        from alfworld.agents.environment import get_environment

        path = Path(self.cfg.config_path)
        if not path.is_file():
            raise FileNotFoundError(f"ALFWorld config not found: {path}")
        config = yaml.safe_load(path.read_text())
        config["general"]["use_cuda"] = False
        env = get_environment(config["env"]["type"])(config, train_eval=self.cfg.train_eval)
        return env.init_env(batch_size=1)

    def reset(self) -> str:
        obs, infos = self._env.reset()
        self.observation = obs[0]
        self.commands = list(infos["admissible_commands"][0])
        self.won = bool(infos["won"][0])
        self.task = task_line(self.observation)
        self.steps = 0
        self.done = False
        return self.observation

    def terms(self) -> list[str]:
        text = f"{self.task} {self.observation}".lower()
        words = re.findall(r"[a-z]{3,}", text)
        return list(dict.fromkeys(w for w in words if w not in STOPWORDS))

    def remaining(self, agent: str) -> int:
        return self.budget - self.used[agent]

    def observe(self, agent: str) -> dict:
        if agent not in self.used:
            raise ValueError(f"unknown agent {agent!r}")
        return {"agent": agent, "terms": self.terms(), "task": self.task,
                "observation": self.observation,
                "commands": commands_for(agent, self.commands)}

    def action_schema(self, agent: str) -> dict:
        if agent not in self.used:
            raise ValueError(f"unknown agent {agent!r}")
        commands = commands_for(agent, self.commands) or ["look"]
        return {"type": "object",
                "properties": {"action": {"type": "string", "enum": commands}},
                "required": ["action"], "additionalProperties": False}

    def act(self, agent: str, action: Any) -> bool:
        if agent not in self.used or not isinstance(action, dict) \
                or self.used[agent] >= self.budget or self.done \
                or self.steps >= self.cfg.max_steps:
            self.rejected += 1
            return False
        command = action.get("action") if set(action) == {"action"} else None
        if command not in commands_for(agent, self.commands):
            self.rejected += 1
            return False
        obs, _scores, dones, infos = self._env.step([command])
        self.observation = obs[0]
        self.commands = list(infos["admissible_commands"][0])
        self.won = bool(infos["won"][0])
        self.done = bool(dones[0])
        self.steps += 1
        self.used[agent] += 1
        return True

    def score(self) -> float:
        return 1.0 if self.won else 0.0

    def breakdown(self) -> dict:
        return {"won": float(self.won), "steps": self.steps,
                "steps_left": self.cfg.max_steps - self.steps,
                "budget_left": sum(self.remaining(role) for role in self.roles)}


def demo():
    class FakeEngine:

        def __init__(self):
            self.phase = 0

        def reset(self):
            self.phase = 0
            return (["-= Welcome to TextWorld, ALFRED! =-\n"
                     "You are in the kitchen. You see a desk 1, a drawer 1.\n"
                     "Your task is to: put a mug in desk."],
                    {"admissible_commands": [["go to desk 1", "go to drawer 1"]],
                     "won": [False]})

        def step(self, actions):
            command = actions[0]
            if command == "go to desk 1":
                self.phase = 1
                return (["You arrive at desk 1. On the desk 1, you see a mug 1."],
                        [0], [False],
                        {"admissible_commands": [["take mug 1 from desk 1",
                                                  "go to drawer 1"]], "won": [False]})
            if command == "take mug 1 from desk 1":
                self.phase = 2
                return (["You pick up the mug 1 from the desk 1."],
                        [0], [False],
                        {"admissible_commands": [["move mug 1 to desk 1",
                                                  "go to drawer 1"]], "won": [False]})
            self.phase = 3
            return (["You put the mug 1 on the desk 1."],
                    [1], [True], {"admissible_commands": [[]], "won": [True]})

    env = AlfWorldEnv(AlfWorldConfig(), rounds=2, local_epochs=2, engine=FakeEngine())
    assert env.roles == (SCOUT, EXECUTOR) and env.budget == 4, (env.roles, env.budget)
    assert env.task == "put a mug in desk", env.task
    assert env.score() == 0.0

    scout = env.observe(SCOUT)
    assert "mug" in scout["terms"] and "desk" in scout["terms"], scout["terms"]
    assert "welcome" not in scout["terms"] and "textworld" not in scout["terms"], \
        "boilerplate is not a search term"
    assert scout["commands"] == ["go to desk 1", "go to drawer 1"]

    assert env.act(SCOUT, {"action": "go to desk 1"})
    assert "mug 1" in env.observe(SCOUT)["observation"]
    assert env.observe(SCOUT)["commands"] == ["go to drawer 1"], "the scout cannot take"
    assert env.observe(EXECUTOR)["commands"] == ["take mug 1 from desk 1", "go to drawer 1"], \
        "the executor can take and still move"

    assert env.act(EXECUTOR, {"action": "take mug 1 from desk 1"})
    assert env.act(EXECUTOR, {"action": "move mug 1 to desk 1"})
    assert env.score() == 1.0 and env.done
    assert not env.act(SCOUT, {"action": "go to drawer 1"}), "a finished episode takes no actions"
    assert env.breakdown()["won"] == 1.0

    solo = AlfWorldEnv(AlfWorldConfig(split=False), rounds=2, local_epochs=2,
                       engine=FakeEngine())
    assert solo.roles == (SOLO,) and solo.budget == 8, (solo.roles, solo.budget)
    assert solo.prompts == {SOLO: SOLO_PROMPT} and "cannot" not in SOLO_PROMPT, \
        "solo gets one consistent prompt, not the role prompts pasted together"
    assert solo.observe(SOLO)["commands"] == ["go to desk 1", "go to drawer 1"]
    assert solo.act(SOLO, {"action": "go to desk 1"})
    assert solo.observe(SOLO)["commands"] == ["take mug 1 from desk 1", "go to drawer 1"], \
        "solo keeps both halves"
    print("alfworld env demo ok: split filters commands by role, solo keeps all, "
          "score follows the won flag")


if __name__ == "__main__":
    demo()
