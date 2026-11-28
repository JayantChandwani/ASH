from __future__ import annotations

import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ash.prompts import load

SEARCHER = "searcher"
BUYER = "buyer"
SOLO = "solo"
ROLES: tuple[str, ...] = (SEARCHER, BUYER)
PREFIXES = {SEARCHER: "searcher_", BUYER: "buyer_", SOLO: ""}

WAIT = "wait[team]"
SEARCH = "search["
CLICK = "click["
SEARCH_BUTTON = "search"
BACK = f"{CLICK}back to search]"
NEXT = f"{CLICK}next >]"
PREV = f"{CLICK}< prev]"
BUY = f"{CLICK}buy now]"
HIDDEN = frozenset({SEARCH_BUTTON, "description", "features", "reviews"})
PRODUCT_BUTTONS = frozenset({"buy now", "< prev", "back to search", "attributes"})
GOAL_SEED = 233
SEARCH_TEMPLATE = "search[<your search words>]"
PLACEHOLDERS = frozenset({"keywords", "your search words", "search words"})
PRODUCT_ID = re.compile(r"^[a-z0-9]{10}$")
ID_TOKEN = re.compile(r"\b(?=[a-z0-9]*\d)[a-z0-9]{10}\b")
PRICE_TOKEN = re.compile(r"^\$[\d,]+(?:\.\d{1,2})?")
PAGE_LINE = re.compile(r"^Page \d+ \(Total results: \d+\)$")
RESULTS = "Total results:"
NO_RESULTS = "There are no results yet."
DONE_TEXT = "The purchase is done. The episode is over."

SEARCHER_PROMPT = load("webshop", SEARCHER)
BUYER_PROMPT = load("webshop", BUYER)
SOLO_PROMPT = load("webshop", SOLO)

PROMPTS = {SEARCHER: SEARCHER_PROMPT, BUYER: BUYER_PROMPT}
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
    search_words: int = 6
    goal_index: int | None = None


class Session:

    def __init__(self, env: Any, prefix: str):
        self.env = env
        self.prefix = prefix

    def reset(self, goal: int | None = None):
        self.env.reset(session=goal)
        return self.env.observation, self.env.instruction_text

    def step(self, command: str):
        observation, reward, done, _info = self.env.step(command)
        return observation, float(reward), bool(done)

    def actions(self) -> list[str]:
        available = self.env.get_available_actions()
        labels = [c for c in available.get("clickables") or [] if c not in HIDDEN]
        search = [SEARCH_TEMPLATE] if available.get("has_search_bar") else []
        return search + [f"{CLICK}{label}]" for label in labels]

    @property
    def observation(self) -> str:
        return self.env.observation


class WebShopEngine:

    def __init__(self, cfg: WebShopConfig):
        root = Path(cfg.root).expanduser().resolve()
        if not (root / "web_agent_site").is_dir():
            raise FileNotFoundError(f"WebShop not found at {root}")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        self.cfg = cfg
        self._env: Any = None
        self._sessions: dict[str, Session] = {}

    def _build(self, prefix: str = "") -> Any:
        import importlib

        import gym

        importlib.import_module("web_agent_site.envs")
        options: dict[str, Any] = {"observation_mode": self.cfg.observation_mode,
                                   "num_products": self.cfg.num_products}
        if prefix:
            options["server"] = self.env.unwrapped.server
            options["session_prefix"] = prefix
        state = random.getstate()
        random.seed(GOAL_SEED)
        try:
            return gym.make("WebAgentTextEnv-v0", **options)
        finally:
            random.setstate(state)

    @property
    def env(self) -> Any:
        if self._env is None:
            self._env = self._build()
        return self._env

    def session(self, prefix: str = "") -> Session:
        if prefix not in self._sessions:
            env = self._build(prefix) if prefix else self.env
            self._sessions[prefix] = Session(env, prefix)
        return self._sessions[prefix]

    def pick_goal(self, index: int | None) -> int | None:
        if index is not None:
            return int(index)
        goals = getattr(self.env.unwrapped.server, "goals", None)
        return random.randrange(len(goals)) if goals else None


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
        self.prompts = dict(PROMPTS) if self.cfg.split else {SOLO: SOLO_PROMPT}
        self.used = dict.fromkeys(self.roles, 0)
        self.counts = {role: dict.fromkeys(("searches", "products_opened", "waits"), 0)
                       for role in self.roles}
        self.engine = engine if engine is not None else WebShopEngine(self.cfg)
        self.sessions = {role: self.engine.session(PREFIXES[role]) for role in self.roles}
        self.rejected = 0
        self.feedback: dict[str, str] = {}
        self.chosen: dict[str, dict[str, str]] = {role: {} for role in self.roles}
        self.notes: dict[str, str] = {}
        self.steps = 0
        self.syncs = 0
        self.goal: int | None = None
        self.reward = 0.0
        self.done = False
        self.instruction = ""
        self.query: str | None = None
        self.page = 0
        self.place: str | None = None
        self.buyer_query: str | None = None
        self.buyer_page = 0
        self.product: str | None = None
        self.reset()

    def reset(self) -> str:
        self.goal = self.engine.pick_goal(self.cfg.goal_index)
        self.instruction = ""
        for role, session in self.sessions.items():
            _, instruction = session.reset(self.goal)
            if role != BUYER:
                self.instruction = instruction
        self.reward = 0.0
        self.done = False
        self.steps = 0
        self.syncs = 0
        self.query = None
        self.page = 0
        self.place = None
        self.buyer_query = None
        self.buyer_page = 0
        self.product = None
        self.feedback = {}
        self.chosen = {role: {} for role in self.roles}
        return self.observation

    @property
    def observation(self) -> str:
        session = self.sessions.get(SEARCHER) or self.sessions.get(SOLO)
        return session.observation if session is not None else ""

    def _clean(self, text: str, full: bool = False) -> str:
        parts = [p.strip() for p in text.split("[SEP]")]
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

    def _page(self, full: bool = False) -> str:
        return self._clean(self.observation, full)

    def _buyer_page(self, full: bool = False) -> str:
        session = self.sessions.get(BUYER)
        return self._clean(session.observation, full) if session is not None else ""

    def _results_view(self) -> str:
        if self.page < 1:
            return NO_RESULTS
        kept: list[str] = []
        pending: str | None = None
        for part in (p.strip() for p in self._page(full=True).split("[SEP]")):
            if PAGE_LINE.match(part):
                kept.append(part)
            elif len(part) == 10 and PRODUCT_ID.match(part.lower()):
                pending = part.lower()
                kept.append(pending)
            elif pending and PRICE_TOKEN.match(part):
                kept.append(part)
                pending = None
        return " [SEP] ".join(kept) if kept else NO_RESULTS

    def _listed_ids(self) -> list[str]:
        return [part.strip().lower() for part in self._page(full=True).split("[SEP]")
                if len(part.strip()) == 10 and PRODUCT_ID.match(part.strip().lower())]

    def _visible(self, agent: str, full: bool = False) -> str:
        if self.done:
            return DONE_TEXT
        if agent == SEARCHER:
            return f"Instruction: {self.goal_text}\n\n{self._page(full)}"
        if agent == SOLO:
            return f"Instruction: {self.goal_text}\n\n{self._page(full)}{self._chosen_line(SOLO)}"
        if self.place:
            return f"{self._buyer_page(full)}{self._chosen_line(BUYER)}"
        return self._results_view()

    def _chosen_line(self, role: str) -> str:
        chosen = self.chosen.get(role)
        if not chosen:
            return ""
        return " [SEP] Chosen: " + "; ".join(f"{name}: {value}" for name, value in chosen.items())

    def _options(self, role: str) -> dict[str, str]:
        session = self.sessions[role]
        labels = {a[len(CLICK):-1].strip().lower() for a in session.actions()
                  if a.startswith(CLICK)} - PRODUCT_BUTTONS - HIDDEN
        names: dict[str, str] = {}
        name: str | None = None
        for part in (p.strip().lower() for p in self._clean(session.observation, True).split("[SEP]")):
            if not part:
                continue
            if part in labels:
                if name:
                    names[part] = name
                continue
            name = part
        return names

    def _already_chosen(self, role: str, command: str) -> str:
        value = command[len(CLICK):-1].strip().lower() if command.startswith(CLICK) else ""
        name = self._options(role).get(value)
        if name and self.chosen[role].get(name) == value:
            return f"{name}: {value} is already chosen. Choose the remaining options or buy now."
        return ""

    def _record_choice(self, role: str, command: str, options: dict[str, str]) -> None:
        value = command[len(CLICK):-1].strip().lower() if command.startswith(CLICK) else ""
        if value in options:
            self.chosen[role][options[value]] = value

    def _shortened(self, agent: str, command: str) -> str:
        limit = self.cfg.search_words
        words = command[len(SEARCH):-1].split()
        if not limit or len(words) <= limit:
            return command
        kept = f"{SEARCH}{' '.join(words[:limit])}]"
        self.notes[agent] = (f"Your search had {len(words)} words; only the first {limit} were "
                             f"used: {kept}. Use at most {limit} words.")
        return kept

    @property
    def goal_text(self) -> str:
        text = self.instruction.strip()
        return text[len("instruction:"):].strip() if text.lower().startswith("instruction:") else text

    def terms(self, agent: str | None = None) -> list[str]:
        visible = ID_TOKEN.sub(" ", self._visible(agent or SOLO, full=True).lower())
        words = re.findall(r"[a-z]{3,}", visible)
        kept = [w for w in dict.fromkeys(words) if w not in STOPWORDS]
        return kept[: self.cfg.max_terms]

    def remaining(self, agent: str) -> int:
        return self.budget - self.used[agent]

    def observe(self, agent: str) -> dict:
        if agent not in self.used:
            raise ValueError(f"unknown agent {agent!r}")
        view = {"agent": agent, "terms": self.terms(agent),
                "observation": self._visible(agent),
                "product": self._opened_by(agent),
                "actions": self._actions_for(agent),
                "steps_left": self.remaining(agent)}
        if agent in self.feedback:
            view["feedback"] = self.feedback[agent]
        elif agent in self.notes:
            view["feedback"] = self.notes[agent]
        return view

    def _opened_by(self, agent: str) -> str | None:
        if agent == BUYER:
            return self.place
        if agent == SOLO:
            return self.product
        return None

    def _searcher_actions(self) -> list[str]:
        available = {a.lower() for a in self.sessions[SEARCHER].actions()}
        if BACK.lower() in available:
            available.add(SEARCH_TEMPLATE.lower())
        return [a for a in (SEARCH_TEMPLATE, NEXT, PREV) if a.lower() in available]

    def _buyer_actions(self) -> list[str]:
        values = [a for a in self.sessions[BUYER].actions()
                  if a.startswith(CLICK) and a[len(CLICK):-1].strip().lower() not in PRODUCT_BUTTONS]
        return [*values, BUY]

    def _actions_for(self, agent: str) -> list[str]:
        if agent not in self.used:
            raise ValueError(f"unknown agent {agent!r}")
        if agent == SEARCHER:
            return [WAIT, *self._searcher_actions()]
        if agent == BUYER:
            if self.place:
                return [WAIT, *self._buyer_actions(), PREV]
            return [WAIT, *[f"{CLICK}{listed}]" for listed in self._listed_ids()]]
        return self.sessions[SOLO].actions()

    def action_schema(self, agent: str) -> dict:
        actions = self._actions_for(agent)
        if agent == SOLO or any(self._open_ended(a) for a in actions):
            return {"type": "object",
                    "properties": {"action": {"type": "string"}},
                    "required": ["action"], "additionalProperties": False}
        return {"type": "object",
                "properties": {"action": {"type": "string", "enum": actions}},
                "required": ["action"], "additionalProperties": False}

    @staticmethod
    def _open_ended(action: str) -> bool:
        if action.startswith(SEARCH):
            return True
        return action.startswith(CLICK) and bool(
            PRODUCT_ID.match(action[len(CLICK):-1].strip().lower()))

    def act(self, agent: str, action: Any) -> bool:
        self.notes.pop(agent, None)
        if agent not in self.used or not isinstance(action, dict) \
                or self.used[agent] >= self.budget or self.done \
                or self.steps >= self.step_cap:
            self.rejected += 1
            return False
        command = action.get("action") if set(action) == {"action"} else None
        if not isinstance(command, str):
            self.rejected += 1
            return False
        if command == WAIT and agent in (SEARCHER, BUYER):
            self.used[agent] += 1
            self.counts[agent]["waits"] += 1
            self.feedback.pop(agent, None)
            return True
        if agent == SEARCHER:
            return self._act_searcher(command)
        if agent == BUYER:
            return self._act_buyer(command)
        return self._act_solo(command)

    def _refuse(self, agent: str, command: str, problem: str) -> bool:
        self.rejected += 1
        self.feedback[agent] = f"Your last action {command} did nothing: {problem}"
        return False

    def _act_searcher(self, command: str) -> bool:
        if command.startswith(SEARCH):
            if SEARCH_TEMPLATE not in self._actions_for(SEARCHER):
                return self._refuse(SEARCHER, command, "there is no way to search from here.")
            if not self._real_search(command):
                return self._refuse(SEARCHER, command,
                                    "write your own search words in place of the placeholder.")
            command = self._shortened(SEARCHER, command)
            words = " ".join(command[len(SEARCH):-1].lower().split())
            if self.page >= 1 and self.query is not None \
                    and words == " ".join(self.query.lower().split()):
                return self._refuse(SEARCHER, command,
                                    "you just made this search. Change the words, move to "
                                    "another results page, or wait[team].")
            session = self.sessions[SEARCHER]
            if SEARCH_TEMPLATE not in session.actions():
                session.step(BACK)
                self.syncs += 1
            self.query = command[len(SEARCH):-1].strip()
            self.page = 1
            self.counts[SEARCHER]["searches"] += 1
            sent = command
        else:
            if command.lower() not in {a.lower() for a in self._actions_for(SEARCHER)}:
                return self._refuse(SEARCHER, command, "choose one of the listed actions.")
            if command.lower() == NEXT.lower():
                self.page += 1
            elif command.lower() == PREV.lower():
                self.page = max(1, self.page - 1)
            sent = command.lower()
        self.sessions[SEARCHER].step(sent)
        self.steps += 1
        self.used[SEARCHER] += 1
        self.feedback.pop(SEARCHER, None)
        return True

    def _act_buyer(self, command: str) -> bool:
        if command.startswith(SEARCH):
            return self._refuse(BUYER, command, "only the searcher can search.")
        if self.place:
            return self._act_buyer_product(command)
        return self._act_buyer_view(command)

    def _act_buyer_view(self, command: str) -> bool:
        offered = {a.lower() for a in self._actions_for(BUYER)}
        if command.lower() not in offered:
            return self._refuse(BUYER, command, "that product is not on the results view.")
        listed = command[len(CLICK):-1].strip().lower()
        self._sync_buyer()
        self.sessions[BUYER].step(f"{CLICK}{listed}]")
        self.place = listed.upper()
        self.chosen[BUYER] = {}
        self.steps += 1
        self.used[BUYER] += 1
        self.counts[BUYER]["products_opened"] += 1
        self.feedback.pop(BUYER, None)
        return True

    def _act_buyer_product(self, command: str) -> bool:
        lowered = command.lower()
        if lowered == PREV.lower():
            self.place = None
            self.chosen[BUYER] = {}
            self.buyer_query = None
            self.used[BUYER] += 1
            self.feedback.pop(BUYER, None)
            return True
        if lowered not in {a.lower() for a in self._actions_for(BUYER)}:
            return self._refuse(BUYER, command, "that label is not on this page.")
        if self._already_chosen(BUYER, lowered):
            return self._refuse(BUYER, command, self._already_chosen(BUYER, lowered))
        options = self._options(BUYER)
        _observation, reward, done = self.sessions[BUYER].step(lowered)
        self._record_choice(BUYER, lowered, options)
        self.steps += 1
        self.used[BUYER] += 1
        self.reward = reward
        self.done = done
        if done:
            self.place = None
        self.feedback.pop(BUYER, None)
        return True

    def _sync_buyer(self) -> None:
        if self.query is None or self.page < 1:
            return
        if (self.buyer_query, self.buyer_page) == (self.query, self.page):
            return
        session = self.sessions[BUYER]
        if SEARCH_TEMPLATE not in session.actions():
            session.step(BACK)
        session.step(f"{SEARCH}{self.query}]")
        for _ in range(max(0, self.page - 1)):
            session.step(NEXT)
        self.buyer_query, self.buyer_page = self.query, self.page
        self.syncs += 1

    def _act_solo(self, command: str) -> bool:
        offered = self._actions_for(SOLO)
        problem = self._problem(command, offered)
        if not problem and command.startswith(SEARCH):
            command = self._shortened(SOLO, command)
        if not problem and self.product:
            problem = self._already_chosen(SOLO, command)
        if problem:
            return self._refuse(SOLO, command, problem)
        lowered = command.lower() if command.startswith(CLICK) else command
        options = self._options(SOLO) if self.product else {}
        before = self.product
        _observation, reward, done = self.sessions[SOLO].step(lowered)
        self.product = self._product_after(lowered, offered)
        if self.product != before:
            self.chosen[SOLO] = {}
        else:
            self._record_choice(SOLO, lowered, options)
        self.steps += 1
        self.used[SOLO] += 1
        self.reward = reward
        self.done = done
        if done:
            self.product = None
        self.feedback.pop(SOLO, None)
        return True

    def _product_after(self, command: str, offered: list[str]) -> str | None:
        label = command[len(CLICK):-1].strip().lower() if command.startswith(CLICK) else ""
        if command in offered and PRODUCT_ID.match(label):
            return label.upper()
        if command.startswith(SEARCH) or RESULTS in self.observation \
                or SEARCH_TEMPLATE in offered:
            return None
        return self.product

    def _problem(self, command: str, offered: list[str]) -> str:
        if not command.startswith((SEARCH, CLICK)) or not command.endswith("]"):
            return "choose one of the listed actions."
        if command.startswith(SEARCH):
            if not self._real_search(command):
                return "write your own search words in place of the placeholder."
            if SEARCH_TEMPLATE not in offered:
                return "you can only search from the search page; click back to search first."
            return ""
        if command.lower() not in {a.lower() for a in offered}:
            return "that label is not on this page. Choose one of the listed actions."
        return ""

    @staticmethod
    def _real_search(command: str) -> bool:
        words = command[len(SEARCH):-1].strip().lower().strip("<>").strip()
        return bool(words) and words not in PLACEHOLDERS

    def score(self) -> float:
        return float(self.reward)

    def breakdown(self) -> dict:
        counts = {"reward": float(self.reward), "done": float(self.done),
                  "steps": self.steps, "steps_left": self.step_cap - self.steps,
                  "budget_left": sum(self.remaining(role) for role in self.roles),
                  "syncs": self.syncs}
        for role, seen in self.counts.items():
            for name, value in seen.items():
                counts[f"{name}_{role}"] = value
        return counts


class FakeSession:

    def __init__(self, prefix: str):
        self.prefix = prefix
        self.instruction = FakeEngine.GOAL
        self.page_text = ""
        self.actions_list: list[str] = []
        self.query: str | None = None
        self.page = 0
        self.product: tuple | None = None
        self.reset()

    def reset(self, goal: int | None = None):
        self.query = None
        self.page = 0
        self.product = None
        self._render_search()
        return self.page_text, self.instruction

    @property
    def observation(self) -> str:
        return self.page_text

    def actions(self) -> list[str]:
        return list(self.actions_list)

    def step(self, command: str):
        lowered = command.lower()
        reward, done = 0.0, False
        if lowered.startswith(SEARCH):
            self.query = command[len(SEARCH):-1].strip()
            self.page = 1
            self.product = None
            self._render_results()
        elif lowered == NEXT.lower():
            if self.page < len(FakeEngine.PAGES):
                self.page += 1
                self._render_results()
        elif lowered == PREV.lower():
            if self.product is not None:
                self.product = None
                self._render_results()
            elif self.page > 1:
                self.page -= 1
                self._render_results()
            else:
                self._render_search()
        elif lowered == BACK.lower():
            self.page = 0
            self.product = None
            self._render_search()
        elif lowered == BUY.lower():
            reward, done = 1.0, True
            self.page_text = "Thank you for shopping"
            self.actions_list = []
        elif lowered.startswith(CLICK):
            self._open(command[len(CLICK):-1].strip())
        return self.page_text, reward, done

    def _open(self, label: str) -> None:
        if self.product is not None:
            return
        for product in FakeEngine.PAGES[self.page - 1] if self.page else ():
            if label.lower() in (product[0].lower(), product[1].lower()):
                self.product = product
                self._render_product(product)
                return

    def _render_search(self) -> None:
        self.page_text = f"WebShop [SEP] Instruction: [SEP] {self.instruction} [SEP] Search"
        self.actions_list = [SEARCH_TEMPLATE]

    def _render_results(self) -> None:
        products = FakeEngine.PAGES[self.page - 1]
        parts = ["Instruction:", self.instruction, "Back to Search",
                 f"Page {self.page} (Total results: {FakeEngine.TOTAL})"]
        labels = ["back to search", "next >"]
        if self.page > 1:
            parts.append("< Prev")
            labels.append("< prev")
        parts.append("Next >")
        for product, title, price, _options in products:
            parts += [product.upper(), title, price]
            labels.append(product)
        self.page_text = " [SEP] ".join(parts)
        self.actions_list = [f"{CLICK}{label}]" for label in labels]

    def _render_product(self, product: tuple) -> None:
        _product, title, price, options = product
        parts = ["Instruction:", self.instruction, "Back to Search", "< Prev", title]
        labels = ["back to search", "< prev", "buy now", "description", "features", "reviews"]
        if options:
            parts.append("size")
            parts += list(options)
            labels += list(options)
        parts += [f"Price: {price}", "Rating: N.A.", "Description", "Features", "Reviews",
                  "Buy Now"]
        self.page_text = " [SEP] ".join(parts)
        self.actions_list = [f"{CLICK}{label}]" for label in labels]


class FakeEngine:

    GOAL = "find a red mug with size: large, and price lower than 30.00 dollars"
    TOTAL = 3
    PAGES = (
        (("b08mug0001", "Red Mug 18 inch", "$17.99", ("18 x 18-inch", "20 inches")),
         ("b08mug0002", "Blue Mug 12 inch", "$9.99 to $12.99", ("12 x 12-inch",))),
        (("b08mug0003", "Green Mug Small", "$5.50", ("small",)),),
    )

    def __init__(self):
        self._sessions: dict[str, FakeSession] = {}

    def session(self, prefix: str = "") -> FakeSession:
        if prefix not in self._sessions:
            self._sessions[prefix] = FakeSession(prefix)
        return self._sessions[prefix]

    def pick_goal(self, index: int | None) -> int | None:
        return index


def demo():
    env = WebShopEnv(WebShopConfig(), rounds=2, local_epochs=6, engine=FakeEngine())
    assert env.roles == (SEARCHER, BUYER), env.roles
    assert env.budget == 12, env.budget

    searcher, buyer = env.observe(SEARCHER), env.observe(BUYER)
    assert "red mug" in searcher["observation"], searcher["observation"]
    assert "instruction" not in buyer["observation"].lower(), "the buyer never sees the instruction"
    assert "red mug" not in buyer["observation"].lower(), "nor any of its words"
    assert buyer["observation"] == NO_RESULTS
    assert searcher["terms"] != buyer["terms"], "each role searches on what it can see"
    assert "sep" not in env.terms(SOLO), "the page separator is never a search term"

    assert buyer["actions"] == [WAIT], "before a search the buyer can only wait"
    assert env.observe(SEARCHER)["actions"] == [WAIT, SEARCH_TEMPLATE]
    assert env.action_schema(SEARCHER)["properties"]["action"].get("enum") is None, \
        "search words are open ended"
    assert not env.act(BUYER, {"action": "search[mug]"}), "the buyer cannot search"
    assert env.rejected == 1 and env.used[BUYER] == 0
    assert env.act(BUYER, {"action": WAIT}) and env.used[BUYER] == 1

    for placeholder in ("search[keywords]", SEARCH_TEMPLATE, "search[ ]"):
        assert not env.act(SEARCHER, {"action": placeholder}), \
            "a search for the placeholder itself is refused, not run"
    assert env.act(SEARCHER, {"action": "search[red mug]"})
    view = env.observe(BUYER)["observation"]
    assert "b08mug0001" in view and "$17.99" in view, view
    assert "Red Mug 18 inch" not in view, "the buyer sees ids and prices, never titles"
    assert "red mug" not in view.lower(), "and never the searcher's query"
    assert f"{CLICK}b08mug0001]" in env.observe(BUYER)["actions"]

    assert env.act(BUYER, {"action": f"{CLICK}b08mug0001]"})
    assert env.syncs == 1, "the buyer caught up with the searcher before opening"
    assert env.used[BUYER] == 2 and env.breakdown()["products_opened_buyer"] == 1, \
        "the sync is not charged to the buyer"
    assert env.steps == 2, "one step for the search, one for the product"
    assert env.observe(BUYER)["product"] == "B08MUG0001"
    opened = env.observe(BUYER)["observation"]
    assert "Price: $17.99" in opened and "18 x 18-inch" in opened, opened
    assert "instruction" not in opened.lower(), "a product page carries no instruction either"

    assert not any(t.startswith(("b08", "mug")) and any(c.isdigit() for c in t)
                   for t in env.observe(BUYER)["terms"]), "a product id is never a term"
    assert not any("mug0" in t for t in env.terms(BUYER))

    assert env.act(BUYER, {"action": PREV})
    assert env.act(BUYER, {"action": f"{CLICK}b08mug0002]"}), \
        "another product from the same results page"
    reopened = env.observe(BUYER)["observation"]
    assert "12 x 12-inch" in reopened and "18 x 18-inch" not in reopened, \
        "the page shown is the product just opened, never the one before"
    assert env.syncs == 2, "going back leaves the buyer's session behind, so it syncs"
    assert env.act(BUYER, {"action": PREV})
    assert env.act(BUYER, {"action": f"{CLICK}b08mug0001]"})
    assert "18 x 18-inch" in env.observe(BUYER)["observation"]

    assert env.act(SEARCHER, {"action": NEXT})
    assert env.observe(BUYER)["product"] == "B08MUG0001", \
        "the buyer stays on its product while the searcher pages on"
    used = env.used[BUYER]
    assert env.act(BUYER, {"action": PREV})
    assert env.syncs == 3 and env.used[BUYER] == used + 1, \
        "going back to the view needs no shop step"
    assert "b08mug0003" in env.observe(BUYER)["observation"], "and shows the searcher's page 2"
    assert f"{CLICK}b08mug0001]" not in env.observe(BUYER)["actions"], \
        "an id from another page is not offered"

    for bad in (f"{CLICK}b08mug0001]", f"{CLICK}buy now]"):
        assert not env.act(BUYER, {"action": bad}), bad
    assert "not on the results view" in env.observe(BUYER)["feedback"]
    assert not env.act(SEARCHER, {"action": f"{CLICK}b08mug0003]"}), \
        "only the buyer opens products"
    assert not env.act(SEARCHER, {"action": BUY}), "and only the buyer buys"

    assert env.act(BUYER, {"action": f"{CLICK}b08mug0003]"})
    assert env.syncs == 4, "the buyer synced again for the new page"
    assert SEARCH_TEMPLATE in env.observe(SEARCHER)["actions"], \
        "the searcher can search again from a results page"
    rejected, page = env.rejected, env.observe(SEARCHER)["observation"]
    assert not env.act(SEARCHER, {"action": "search[Red  MUG]"}), \
        "the search just made is refused, whatever its case or spacing"
    assert env.rejected == rejected + 1 and "just made this search" in \
        env.observe(SEARCHER)["feedback"]
    assert env.observe(SEARCHER)["observation"] == page, "and the page is left as it was"
    assert env.observe(BUYER)["steps_left"] == env.budget - env.used[BUYER], \
        "each agent sees how many steps it has left"
    assert BACK not in env.observe(SEARCHER)["actions"], "so it is never offered back to search"
    steps = env.steps
    assert env.act(SEARCHER, {"action": "search[green mug]"})
    assert env.steps == steps + 1 and env.syncs == 5, \
        "going back to the search page first is a sync, not a step"
    assert env.page == 1 and "b08mug0001" in env._results_view(), \
        "the buyer's view never goes blank between searches"
    assert env.observe(BUYER)["product"] == "B08MUG0003", "and the buyer keeps its product"
    assert env.act(BUYER, {"action": f"{CLICK}small]"})
    assert env.act(BUYER, {"action": BUY})
    assert env.done and env.score() == 1.0, "the score is the buyer's own reward"
    assert env.observe(BUYER)["observation"] == DONE_TEXT
    assert env.observe(SEARCHER)["observation"] == DONE_TEXT
    assert not env.act(BUYER, {"action": BUY}), "a finished episode takes nothing"
    assert env.breakdown()["searches_searcher"] == 2
    assert env.breakdown()["waits_buyer"] == 1

    shop = WebShopEnv(WebShopConfig(), rounds=2, local_epochs=6, engine=FakeEngine())
    assert shop.act(SEARCHER, {"action": "search[red mug with a big handle please]"})
    assert shop.query == "red mug with a big handle", \
        "a search of more than six words runs on its first six"
    assert "only the first 6 were used" in shop.observe(SEARCHER)["feedback"], "and says so"
    assert shop.act(SEARCHER, {"action": WAIT})
    assert "feedback" not in shop.observe(SEARCHER), "the note lasts one turn"
    assert shop.act(SEARCHER, {"action": "search[red mug]"})
    assert shop.act(BUYER, {"action": f"{CLICK}b08mug0001]"})
    assert "Chosen" not in shop.observe(BUYER)["observation"]
    assert shop.act(BUYER, {"action": f"{CLICK}18 x 18-inch]"})
    assert shop.observe(BUYER)["observation"].endswith("Chosen: size: 18 x 18-inch"), \
        "a chosen option is shown, since the shop's own page does not change"
    assert not shop.act(BUYER, {"action": f"{CLICK}18 X 18-inch]"}), "choosing it again is refused"
    assert "already chosen" in shop.observe(BUYER)["feedback"]
    assert shop.act(BUYER, {"action": f"{CLICK}20 inches]"})
    assert shop.observe(BUYER)["observation"].endswith("Chosen: size: 20 inches"), \
        "another value of the same option replaces it"
    assert shop.act(BUYER, {"action": PREV})
    assert shop.act(BUYER, {"action": f"{CLICK}b08mug0001]"})
    assert "Chosen" not in shop.observe(BUYER)["observation"], "a reopened product starts fresh"

    solo = WebShopEnv(WebShopConfig(split=False), rounds=2, local_epochs=4, engine=FakeEngine())
    assert solo.roles == (SOLO,) and solo.budget == 16, (solo.roles, solo.budget)
    assert solo.prompts == {SOLO: SOLO_PROMPT} and "cannot" not in SOLO_PROMPT, \
        "solo gets one consistent prompt, not the role prompts pasted together"
    view = solo.observe(SOLO)["observation"]
    assert view.count("Instruction:") == 1 and "red mug" in view and "welcome" not in view
    assert WAIT not in solo.observe(SOLO)["actions"], "solo is never offered wait"
    assert solo.act(SOLO, {"action": "search[red mug]"})
    assert solo.act(SOLO, {"action": f"{CLICK}b08mug0001]"})
    assert solo.product == "B08MUG0001", "solo tracks the product it opened"
    assert solo.act(SOLO, {"action": f"{CLICK}18 x 18-inch]"})
    assert "Chosen: size: 18 x 18-inch" in solo.observe(SOLO)["observation"]
    assert not solo.act(SOLO, {"action": f"{CLICK}18 x 18-inch]"}), "solo gets the same help"
    assert solo.act(SOLO, {"action": BUY})
    assert solo.score() == 1.0
    assert solo.observe(SOLO)["observation"] == DONE_TEXT, \
        "after the purchase the evaluation page is never shown to any role"

    real = ""
    if (Path(WebShopConfig().root).expanduser() / "web_agent_site").is_dir():
        first = WebShopEnv(WebShopConfig(goal_index=3), rounds=1, local_epochs=1)
        again = WebShopEnv(WebShopConfig(goal_index=3), rounds=1, local_epochs=8)
        other = WebShopEnv(WebShopConfig(goal_index=4), rounds=1, local_epochs=1,
                           engine=first.engine)
        assert first.instruction == again.instruction != other.instruction, \
            "a goal index always gives the same goal, in every arm and both sessions"
        assert first.observe(BUYER)["observation"] == NO_RESULTS
        assert again.act(SEARCHER, {"action": "search[pillow]"})
        view = again.observe(BUYER)["observation"]
        assert "$" in view and "$" in view.split("[SEP]")[-1], view
        assert "Instruction" not in view and "pillow" not in view.lower(), view
        ids = [a for a in again.observe(BUYER)["actions"]
               if a.startswith(CLICK) and PRODUCT_ID.match(a[len(CLICK):-1])]
        assert ids, again.observe(BUYER)["actions"]
        assert again.act(BUYER, {"action": ids[0]})
        assert again.observe(BUYER)["product"] == ids[0][len(CLICK):-1].upper()
        opened = again.observe(BUYER)["observation"]
        assert "Price:" in opened, opened
        assert "Instruction" not in opened, "the buyer's page carries no instruction"
        for option in [a for a in again.observe(BUYER)["actions"]
                       if a.startswith(CLICK) and a not in (BUY, PREV, WAIT)]:
            assert again.act(BUYER, {"action": option}), option
        assert again.act(BUYER, {"action": BUY})
        assert again.done and 0.0 <= again.score() <= 1.0
        real = ", real engine: fixed goals, ids and prices only, a real buy"
    print("webshop env demo ok: the searcher finds and pages, the buyer opens and buys on a "
          f"synced session, neither sees the other's private text, solo keeps both{real}")


if __name__ == "__main__":
    demo()
