from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUESTER = "requester"
SHOPPER = "shopper"
SOLO = "solo"
ROLES: tuple[str, ...] = (REQUESTER, SHOPPER)

WAIT = "wait[instruction]"
SEARCH = "search["
CLICK = "click["
PRODUCT_ID = re.compile(r"\(([A-Za-z0-9_]{4,})\)")

REQUESTER_PROMPT = (
    "You are the Requester. You can read the shopping instruction and nothing "
    "else. You cannot search or open pages; the Shopper does that. Say what the "
    "shopper needs to know about the instruction: the product kind, the required "
    "attributes and options, and the price ceiling if one is given.\n"
    f'Reply with JSON: {{"action": "{WAIT}"}}.'
)

SHOPPER_PROMPT = (
    "You are the Shopper. You search a shop and open product pages. You cannot "
    "see the instruction; you only know what the team has published. Use those "
    "facts to choose a product that matches, then buy it.\n"
    "Actions you can take: search[keywords] to look something up, and "
    "click[label] for one of the listed on-page labels.\n"
    'Reply with JSON: {"action": "<one of the listed actions>"}.'
)

SOLO_PROMPT = (
    "You work alone. You can read the shopping instruction, search the shop and "
    "open product pages. Choose a product that matches the instruction's kind, "
    "attributes, options and price ceiling, then buy it.\n"
    "Actions you can take: search[keywords] to look something up, and "
    "click[label] for one of the listed on-page labels.\n"
    'Reply with JSON: {"action": "<one of the listed actions>"}.'
)

PROMPTS = {REQUESTER: REQUESTER_PROMPT, SHOPPER: SHOPPER_PROMPT}
STOPWORDS = frozenset({
    "the", "and", "for", "with", "you", "are", "your", "this", "that",
    "webshop", "back", "page", "buy", "now", "next",
})


@dataclass
class WebShopConfig:
    split: bool = True
    root: str = "~/.cache/webshop"
    num_products: int = 1000
    observation_mode: str = "text"
    max_steps: int = 12
    max_obs_chars: int = 1200
    max_terms: int = 40
    goal_index: int | None = None


class WebShopEngine:

    def __init__(self, cfg: WebShopConfig):
        root = Path(cfg.root).expanduser().resolve()
        if not (root / "web_agent_site").is_dir():
            raise FileNotFoundError(f"WebShop not found at {root}")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        self.cfg = cfg
        self._env: Any = None

    def _build(self) -> Any:
        import importlib

        import gym

        importlib.import_module("web_agent_site.envs")
        env = gym.make("WebAgentTextEnv-v0", observation_mode=self.cfg.observation_mode,
                       num_products=self.cfg.num_products)
        if self.cfg.goal_index is not None:
            for _ in range(self.cfg.goal_index + 1):
                env.reset()
        return env

    @property
    def env(self) -> Any:
        if self._env is None:
            self._env = self._build()
        return self._env

    def reset(self):
        self.env.reset()
        return self.env.observation, self.env.instruction_text

    def step(self, action: str):
        observation, reward, done, _info = self.env.step(action)
        return observation, float(reward), bool(done)

    def clickables(self) -> list[str]:
        actions = self.env.get_available_actions()
        return list(actions.get("clickables") or [])

    def actions(self) -> list[str]:
        labels = self.clickables()
        return [f"{CLICK}{label}]" for label in labels] + [f"{SEARCH}keywords]"]


class WebShopEnv:

    def __init__(self, cfg: WebShopConfig | None = None, rounds: int = 1,
                 local_epochs: int = 1, engine=None, roles=None):
        self.cfg = cfg or WebShopConfig()
        self.rounds = rounds
        self.roles = tuple(roles) if roles is not None else (
            ROLES if self.cfg.split else (SOLO,))
        self.local_epochs = local_epochs if self.cfg.split else local_epochs * len(ROLES)
        self.budget = rounds * self.local_epochs
        self.step_cap = self.budget * len(self.roles)
        offered = dict(PROMPTS)
        self.prompts = offered if self.cfg.split else {SOLO: SOLO_PROMPT}
        self.used = dict.fromkeys(self.roles, 0)
        self.engine = engine if engine is not None else WebShopEngine(self.cfg)
        self.rejected = 0
        self.steps = 0
        self.reward = 0.0
        self.done = False
        self.instruction = ""
        self.observation = ""
        self.available: list[str] = []
        self.product: str | None = None
        self.reset()

    def reset(self) -> str:
        self.observation, self.instruction = self.engine.reset()
        self.available = self.engine.actions()
        self.reward = 0.0
        self.done = False
        self.steps = 0
        self.product = None
        return self.observation

    def _page(self, full: bool = False) -> str:
        parts = [p.strip() for p in self.observation.split("[SEP]")]
        kept: list[str] = []
        skip = False
        for part in parts:
            if skip:
                skip = False
                continue
            if part.lower().startswith("instruction:"):
                skip = True
                continue
            if part and part == self.instruction.strip():
                continue
            if part:
                kept.append(part)
        text = " [SEP] ".join(kept)
        return text if full else text[: self.cfg.max_obs_chars]

    def _visible(self, agent: str, full: bool = False) -> str:
        if agent == REQUESTER:
            return f"Instruction: {self.instruction}"
        if agent == SOLO:
            return f"Instruction: {self.instruction}\n\n{self._page(full)}"
        return self._page(full)

    def terms(self, agent: str | None = None) -> list[str]:
        words = re.findall(r"[a-z]{3,}", self._visible(agent or SOLO, full=True).lower())
        kept = [w for w in dict.fromkeys(words) if w not in STOPWORDS]
        return kept[: self.cfg.max_terms]

    def remaining(self, agent: str) -> int:
        return self.budget - self.used[agent]

    def observe(self, agent: str) -> dict:
        if agent not in self.used:
            raise ValueError(f"unknown agent {agent!r}")
        return {"agent": agent, "terms": self.terms(agent),
                "observation": self._visible(agent),
                "product": self.product,
                "actions": self._actions_for(agent)}

    def _actions_for(self, agent: str) -> list[str]:
        if agent == REQUESTER:
            return [WAIT]
        return self.available

    def action_schema(self, agent: str) -> dict:
        if agent not in self.used:
            raise ValueError(f"unknown agent {agent!r}")
        actions = self._actions_for(agent)
        if agent == REQUESTER:
            return {"type": "object",
                    "properties": {"action": {"type": "string", "enum": actions}},
                    "required": ["action"], "additionalProperties": False}
        return {"type": "object",
                "properties": {"action": {"type": "string"}},
                "required": ["action"], "additionalProperties": False}

    def act(self, agent: str, action: Any) -> bool:
        if agent not in self.used or not isinstance(action, dict) \
                or self.used[agent] >= self.budget or self.done \
                or self.steps >= self.step_cap:
            self.rejected += 1
            return False
        command = action.get("action") if set(action) == {"action"} else None
        if not isinstance(command, str):
            self.rejected += 1
            return False
        if agent == REQUESTER:
            if command != WAIT:
                self.rejected += 1
                return False
            self.used[agent] += 1
            return True
        if not command.startswith((SEARCH, CLICK)) or not command.endswith("]"):
            self.rejected += 1
            return False
        self.observation, reward, done = self.engine.step(command)
        self.reward = reward
        self.done = done
        found = PRODUCT_ID.findall(self.observation)
        if found:
            self.product = found[-1]
        self.available = self.engine.actions()
        self.steps += 1
        self.used[agent] += 1
        return True

    def score(self) -> float:
        return float(self.reward)

    def breakdown(self) -> dict:
        return {"reward": float(self.reward), "done": float(self.done),
                "steps": self.steps, "steps_left": self.step_cap - self.steps,
                "budget_left": sum(self.remaining(role) for role in self.roles)}


class FakeEngine:

    def __init__(self):
        self.reset()

    def reset(self):
        self.goal = "find a red mug under 30 dollars"
        self.page = "WebShop [SEP] welcome. search for something."
        self.actions_list = [f"{SEARCH}keywords]"]
        self.done = False
        return self.page, self.goal

    def step(self, action: str):
        if action.startswith(SEARCH):
            self.page = f"WebShop [SEP] results for {action}"
            self.actions_list = [f"{CLICK}red mug]", f"{CLICK}blue mug]"]
            return self.page, 0.0, False
        if action == f"{CLICK}red mug]":
            self.page = "WebShop [SEP] red mug page [SEP] price 12 dollars"
            self.actions_list = [f"{CLICK}buy now]"]
            return self.page, 0.0, False
        if action == f"{CLICK}buy now]":
            self.done = True
            return "WebShop [SEP] purchase complete", 1.0, True
        return self.page, 0.0, False

    def actions(self) -> list[str]:
        return list(self.actions_list)


def demo():
    env = WebShopEnv(WebShopConfig(), rounds=2, local_epochs=4, engine=FakeEngine())
    assert env.roles == (REQUESTER, SHOPPER), env.roles
    assert env.budget == 8, env.budget

    requester = env.observe(REQUESTER)
    shopper = env.observe(SHOPPER)
    assert "red mug" in requester["observation"], requester["observation"]
    assert "red mug" not in shopper["observation"], "the shopper never sees the instruction"
    assert "instruction" not in shopper["observation"].lower(), "not even the label"
    assert "welcome" in shopper["observation"]
    assert requester["terms"] != shopper["terms"], "each role searches on what it can see"

    assert env.observe(REQUESTER)["actions"] == [WAIT]
    assert env.action_schema(REQUESTER)["properties"]["action"]["enum"] == [WAIT]
    assert "enum" not in env.action_schema(SHOPPER)["properties"]["action"], \
        "search keywords are open ended"

    assert env.act(REQUESTER, {"action": WAIT})
    assert not env.act(REQUESTER, {"action": "search[mug]"}), "the requester cannot search"
    assert env.rejected == 1
    assert env.used[REQUESTER] == 1 and env.used[SHOPPER] == 0

    assert env.act(SHOPPER, {"action": "search[red mug]"})
    assert env.observe(SHOPPER)["actions"] == [f"{CLICK}red mug]", f"{CLICK}blue mug]"]
    assert env.act(SHOPPER, {"action": f"{CLICK}red mug]"})
    assert env.score() == 0.0
    assert env.act(SHOPPER, {"action": f"{CLICK}buy now]"})
    assert env.score() == 1.0 and env.done
    assert not env.act(SHOPPER, {"action": f"{CLICK}buy now]"}), "a finished episode takes nothing"
    assert env.breakdown()["done"] == 1.0 and env.breakdown()["steps"] == 3

    solo = WebShopEnv(WebShopConfig(split=False), rounds=2, local_epochs=4, engine=FakeEngine())
    assert solo.roles == (SOLO,) and solo.budget == 16, (solo.roles, solo.budget)
    assert solo.prompts == {SOLO: SOLO_PROMPT} and "cannot" not in SOLO_PROMPT, \
        "solo gets one consistent prompt, not the role prompts pasted together"
    view = solo.observe(SOLO)["observation"]
    assert "red mug" in view and "welcome" in view, "solo sees the instruction and the page"
    assert solo.act(SOLO, {"action": "search[red mug]"})
    assert solo.act(SOLO, {"action": f"{CLICK}red mug]"})
    assert solo.act(SOLO, {"action": f"{CLICK}buy now]"})
    assert solo.score() == 1.0
    print("webshop env demo ok: requester reads the goal and cannot act, shopper acts and "
          "never sees it, solo keeps both, and the score is the shop's own reward")


if __name__ == "__main__":
    demo()
