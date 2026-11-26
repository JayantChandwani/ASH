from __future__ import annotations

import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ash.prompts import load

REQUESTER = "requester"
SHOPPER = "shopper"
SOLO = "solo"
ROLES: tuple[str, ...] = (REQUESTER, SHOPPER)

WAIT = "wait[instruction]"
SEARCH = "search["
CLICK = "click["
SEARCH_BUTTON = "search"
HIDDEN = frozenset({SEARCH_BUTTON, "description", "features", "reviews"})
GOAL_SEED = 233
SEARCH_TEMPLATE = "search[<your search words>]"
PLACEHOLDERS = frozenset({"keywords", "your search words", "search words"})
PRODUCT_ID = re.compile(r"^[a-z0-9]{10}$")
RESULTS = "Total results:"

REQUESTER_PROMPT = load("webshop", REQUESTER)
SHOPPER_PROMPT = load("webshop", SHOPPER)
SOLO_PROMPT = load("webshop", SOLO)

PROMPTS = {REQUESTER: REQUESTER_PROMPT, SHOPPER: SHOPPER_PROMPT}
STOPWORDS = frozenset({
    "the", "and", "for", "with", "you", "are", "your", "this", "that",
    "webshop", "back", "page", "buy", "now", "next", "sep", "prev", "total", "results",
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
        state = random.getstate()
        random.seed(GOAL_SEED)
        try:
            return gym.make("WebAgentTextEnv-v0", observation_mode=self.cfg.observation_mode,
                            num_products=self.cfg.num_products)
        finally:
            random.setstate(state)

    @property
    def env(self) -> Any:
        if self._env is None:
            self._env = self._build()
        return self._env

    def reset(self, goal: int | None = None):
        self.env.reset(session=goal)
        return self.env.observation, self.env.instruction_text

    def step(self, action: str):
        observation, reward, done, _info = self.env.step(action)
        return observation, float(reward), bool(done)

    def actions(self) -> list[str]:
        available = self.env.get_available_actions()
        labels = [c for c in available.get("clickables") or [] if c not in HIDDEN]
        search = [SEARCH_TEMPLATE] if available.get("has_search_bar") else []
        return search + [f"{CLICK}{label}]" for label in labels]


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
        self.feedback: dict[str, str] = {}
        self.steps = 0
        self.reward = 0.0
        self.done = False
        self.instruction = ""
        self.observation = ""
        self.available: list[str] = []
        self.product: str | None = None
        self.reset()

    def reset(self) -> str:
        self.observation, self.instruction = self.engine.reset(self.cfg.goal_index)
        self.available = self.engine.actions()
        self.reward = 0.0
        self.done = False
        self.steps = 0
        self.product = None
        self.feedback = {}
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
        goal = f"Instruction: {self.goal_text}"
        if agent == REQUESTER:
            return goal
        if agent == SOLO:
            return f"{goal}\n\n{self._page(full)}"
        return self._page(full)

    @property
    def goal_text(self) -> str:
        text = self.instruction.strip()
        return text[len("instruction:"):].strip() if text.lower().startswith("instruction:") else text

    def terms(self, agent: str | None = None) -> list[str]:
        words = re.findall(r"[a-z]{3,}", self._visible(agent or SOLO, full=True).lower())
        kept = [w for w in dict.fromkeys(words) if w not in STOPWORDS]
        return kept[: self.cfg.max_terms]

    def remaining(self, agent: str) -> int:
        return self.budget - self.used[agent]

    def observe(self, agent: str) -> dict:
        if agent not in self.used:
            raise ValueError(f"unknown agent {agent!r}")
        view = {"agent": agent, "terms": self.terms(agent),
                "observation": self._visible(agent),
                "product": self.product if agent != REQUESTER else None,
                "actions": self._actions_for(agent)}
        if agent in self.feedback:
            view["feedback"] = self.feedback[agent]
        return view

    def _actions_for(self, agent: str) -> list[str]:
        if agent == REQUESTER:
            return [WAIT]
        if agent == SHOPPER:
            return [WAIT, *self.available]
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
        if command == WAIT and agent in (REQUESTER, SHOPPER):
            self.used[agent] += 1
            self.feedback.pop(agent, None)
            return True
        if agent == REQUESTER:
            self.rejected += 1
            return False
        problem = self._problem(command)
        if problem:
            self.rejected += 1
            self.feedback[agent] = f"Your last action {command} did nothing: {problem}"
            return False
        self.feedback.pop(agent, None)
        command = command.lower() if command.startswith(CLICK) else command
        offered = self.available
        self.observation, reward, done = self.engine.step(command)
        self.reward = reward
        self.done = done
        self.available = self.engine.actions()
        self.product = self._product_after(command, offered)
        self.steps += 1
        self.used[agent] += 1
        return True

    def _product_after(self, command: str, offered: list[str]) -> str | None:
        label = command[len(CLICK):-1].strip().lower() if command.startswith(CLICK) else ""
        if command in offered and PRODUCT_ID.match(label):
            return label.upper()
        if command.startswith(SEARCH) or RESULTS in self.observation \
                or SEARCH_TEMPLATE in self.available:
            return None
        return self.product

    def _problem(self, command: str) -> str:
        if not command.startswith((SEARCH, CLICK)) or not command.endswith("]"):
            return "choose one of the listed actions."
        if command.startswith(SEARCH):
            if not self._real_search(command):
                return "write your own search words in place of the placeholder."
            if SEARCH_TEMPLATE not in self.available:
                return "you can only search from the search page; click back to search first."
            return ""
        if command.lower() not in {a.lower() for a in self.available}:
            return "that label is not on this page. Choose one of the listed actions."
        return ""

    @staticmethod
    def _real_search(command: str) -> bool:
        words = command[len(SEARCH):-1].strip().lower().strip("<>").strip()
        return bool(words) and words not in PLACEHOLDERS

    def score(self) -> float:
        return float(self.reward)

    def breakdown(self) -> dict:
        return {"reward": float(self.reward), "done": float(self.done),
                "steps": self.steps, "steps_left": self.step_cap - self.steps,
                "budget_left": sum(self.remaining(role) for role in self.roles)}


class FakeEngine:

    def __init__(self):
        self.reset()

    def reset(self, goal: int | None = None):
        self.goal = "find a red mug under 30 dollars"
        self.page = "WebShop [SEP] welcome. search for something."
        self.actions_list = [SEARCH_TEMPLATE]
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
    assert "sep" not in env.terms(SOLO), "the page separator is never a search term"

    assert env.observe(REQUESTER)["actions"] == [WAIT]
    assert env.action_schema(REQUESTER)["properties"]["action"]["enum"] == [WAIT]
    assert "enum" not in env.action_schema(SHOPPER)["properties"]["action"], \
        "search keywords are open ended"

    assert env.act(REQUESTER, {"action": WAIT})
    assert not env.act(REQUESTER, {"action": "search[mug]"}), "the requester cannot search"
    assert env.rejected == 1
    assert env.used[REQUESTER] == 1 and env.used[SHOPPER] == 0

    for placeholder in ("search[keywords]", SEARCH_TEMPLATE, "search[ ]"):
        assert not env.act(SHOPPER, {"action": placeholder}), \
            "a search for the placeholder itself is rejected, not run"
    assert env.rejected == 4 and env.used[SHOPPER] == 0
    assert env.act(SHOPPER, {"action": "search[red mug]"})
    assert env.observe(SHOPPER)["actions"] == [WAIT, f"{CLICK}red mug]", f"{CLICK}blue mug]"]
    page = env.observation
    assert env.act(SHOPPER, {"action": WAIT}) and env.observation == page, \
        "the shopper can wait for the instruction; waiting uses a turn, not the shop"
    assert env.used[SHOPPER] == 2 and env.breakdown()["steps"] == 1
    assert not env.act(SHOPPER, {"action": f"{CLICK}buy now]"}), "a label not on the page is refused"
    note = env.observe(SHOPPER).get("feedback", "")
    assert "did nothing" in note and "buy now" in note, "and the shopper is told so"
    assert "feedback" not in env.observe(REQUESTER), "only the agent that acted hears it"
    assert env.act(SHOPPER, {"action": f"{CLICK}RED MUG]"}), "labels match whatever their case"
    assert "feedback" not in env.observe(SHOPPER), "a working action clears the note"
    assert env.score() == 0.0
    assert env.act(SHOPPER, {"action": f"{CLICK}buy now]"})
    assert env.score() == 1.0 and env.done
    assert not env.act(SHOPPER, {"action": f"{CLICK}buy now]"}), "a finished episode takes nothing"
    assert env.breakdown()["done"] == 1.0 and env.breakdown()["steps"] == 3
    assert WAIT not in WebShopEnv(WebShopConfig(split=False), engine=FakeEngine()).observe(SOLO)[
        "actions"], "solo reads the instruction itself, so it is never offered wait"

    solo = WebShopEnv(WebShopConfig(split=False), rounds=2, local_epochs=4, engine=FakeEngine())
    assert solo.roles == (SOLO,) and solo.budget == 16, (solo.roles, solo.budget)
    assert solo.prompts == {SOLO: SOLO_PROMPT} and "cannot" not in SOLO_PROMPT, \
        "solo gets one consistent prompt, not the role prompts pasted together"
    view = solo.observe(SOLO)["observation"]
    assert view.count("Instruction:") == 1 and requester["observation"].count("Instruction:") == 1
    assert "red mug" in view and "welcome" in view, "solo sees the instruction and the page"
    assert solo.act(SOLO, {"action": "search[red mug]"})
    assert solo.act(SOLO, {"action": f"{CLICK}red mug]"})
    assert solo.act(SOLO, {"action": f"{CLICK}buy now]"})
    assert solo.score() == 1.0
    real = ""
    if (Path(WebShopConfig().root).expanduser() / "web_agent_site").is_dir():
        first = WebShopEnv(WebShopConfig(goal_index=3), rounds=1, local_epochs=1)
        again = WebShopEnv(WebShopConfig(goal_index=3), rounds=1, local_epochs=8)
        other = WebShopEnv(WebShopConfig(goal_index=4), rounds=1, local_epochs=1,
                           engine=first.engine)
        assert first.instruction == again.instruction != other.instruction, \
            "a goal index always gives the same goal, in every arm"
        assert first.reset() and first.instruction == again.instruction, \
            "resetting keeps the goal"
        assert again.observe(SHOPPER)["actions"] == [WAIT, SEARCH_TEMPLATE], \
            "the start page offers only a search; the search button does nothing in webshop"
        assert again.act(SHOPPER, {"action": "search[pillow]"})
        listed = again.observe(SHOPPER)["actions"]
        assert listed and not any(a.startswith(SEARCH) for a in listed), \
            "search is offered only where webshop has a search bar"
        assert not again.act(SHOPPER, {"action": "search[pillow]"}), \
            "and a search from another page is refused, with a note"
        product = next(a for a in listed
                       if a.startswith(CLICK) and PRODUCT_ID.match(a[len(CLICK):-1]))
        assert again.act(SHOPPER, {"action": product.upper().replace("CLICK[", "click[")})
        assert again.product == product[len(CLICK):-1].upper(), \
            "a product clicked in capitals is still tracked"
        assert not again.act(SHOPPER, {"action": "click[some product title]"})
        assert "not on this page" in again.observe(SHOPPER)["feedback"]
        page = again.observe(SHOPPER)["actions"]
        assert "click[buy now]" in page and not {"click[description]", "click[features]",
                                                   "click[reviews]"} & set(page), \
            "a product page offers buy now and the options, never the description sub-pages"
        assert not again.act(SHOPPER, {"action": "click[description]"}), \
            "and a sub-page that is not offered cannot be opened"
        real = ", real engine: fixed goals"
    print("webshop env demo ok: requester reads the goal and cannot act, shopper acts and "
          f"never sees it, solo keeps both, and the score is the shop's own reward{real}")


if __name__ == "__main__":
    demo()
