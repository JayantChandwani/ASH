"""Env-agnostic harness.

Wraps a heterogeneous multi-agent environment (currently HeMAC via PettingZoo's
AEC API) into a tiny per-transition interface: ``reset()`` / ``step(action)``
returning a single ``(obs, reward, done, info)`` transition for the active agent.

Keeps the rest of ASH (triple extraction, aggregation, RAG) free of any
environment-specific knowledge. To plug in another env (e.g. custom RWARE),
implement the same 4 methods.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType
from typing import Any


@dataclass
class Transition:
    """One agent transition: observation, reward, and whether the episode ended."""

    obs: Any
    reward: float
    done: bool
    info: dict
    agent: str
    action: Any = None


class AgentEnv:
    """Minimal per-agent-step wrapper over a PettingZoo AEC environment."""

    def __init__(self, env_fn: ModuleType, env_kwargs: dict, seed: int = 0):
        self._env = env_fn.env(**env_kwargs)
        self._seed = seed
        self._truncated = False

    @property
    def possible_agents(self):
        return list(self._env.possible_agents)

    def action_space(self, agent: str):
        return self._env.action_space(agent)

    def reset(self) -> None:
        self._env.reset(seed=self._seed)
        self._active = None
        self._truncated = False

    @property
    def truncated(self) -> bool:
        """Whether the last completed episode ended on the agent cycle budget (vs. a terminal outcome)."""
        return self._truncated

    def step(self, action):
        """Execute one action for the currently-selected agent.

        Returns a :class:`Transition`. When ``done`` is True the episode is over
        and the caller should call :meth:`reset`.
        """
        assert self._active is not None, "step() called before first obs; use next()"
        self._env.step(action)
        obs, reward, term, trunc, info = self._env.last()
        done = term or trunc
        t = Transition(obs, reward, done, info, self._active, action)
        self._active = None
        self._truncated = trunc
        return t

    def next(self):
        """Advance turn-order and return the ``(agent, obs)`` of the next actor.

        Returns ``None`` when the episode has ended (all agents done). The
        caller passes the returned obs straight to :meth:`step`.
        """
        if not self._env.agents:
            return None
        agent = self._env.agent_selection
        obs, reward, term, trunc, info = self._env.last()
        if term or trunc:
            return None
        self._active = agent
        return agent, obs

    def roll(self, policy, max_steps: int = 10_000, collect: list | None = None):
        """Run one full episode with ``policy(action_space, obs, agent) -> action``.

        Optionally appends every Transition to ``collect`` (for later triple
        extraction). Returns total reward and step count.
        """
        self.reset()
        total = 0.0
        steps = 0
        while True:
            cur = self.next()
            if cur is None:
                break
            agent, obs = cur
            action = policy(self.action_space(agent), obs, agent)
            t = self.step(action)
            total += t.reward
            steps += 1
            if collect is not None:
                collect.append(t)
            if t.done or steps >= max_steps:
                break
        return total, steps

    def close(self):
        self._env.close()

    def render(self):
        """Return an RGB frame (when the underlying env was built with a render mode)."""
        return self._env.render()


def lazy_load(kind: str):
    """Lazy-load the env adapter module selected by ``settings.env``.

    An adapter is a module under ``ash/envs/`` exposing ``make_env`` /
    ``env_kwargs_from_settings`` plus whatever env-specific callables it needs
    (``semantics_for``, ``obs_query``, ...). Adding an env = a new module + one
    branch here.
    """
    if kind == "hemac":
        from ash.envs import hemac
        return hemac
    raise ValueError(f"unknown env kind: {kind!r}")
