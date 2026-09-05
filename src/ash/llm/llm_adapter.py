"""LLM adapter that maps an observation to an action.

Talks to any OpenAI-compatible endpoint (local Ollama by default; point
``base_url`` at any provider to switch). Two operating modes:

- **Semantic** (default in ``ash.main``): the adapter is given a
  ``semantics_lookup(agent)`` returning named observation fields and a menu of
  named actions (see :data:`ash.envs.hemac.ROLE_SEMANTICS`). The model replies
  with one action line (e.g. ``cruise(-5, 3)``), which is parsed and coerced
  into the agent's action space.
- **Numeric** (no lookup): the observation is serialized as a bare number
  vector and the model replies with raw action values.

Both modes carry ``self.context`` — shared-KG facts injected by the client
before each call — into the prompt as KNOWN FACTS.

The adapter is callable and drop-in compatible with the plain ``policy(...)``
callables used by :meth:`ash.envs.AgentEnv.roll`.
"""

from __future__ import annotations

import re

import numpy as np

from ash.utils.settings import LLMSettings


class LLMAdapter:
    """An LLM-backed action selector.

    Call it like ``adapter(action_space, obs, agent)``.
    """

    def __init__(self, settings: LLMSettings, semantics_lookup=None):
        from openai import OpenAI

        self._client = OpenAI(base_url=settings.base_url, api_key=settings.api_key)
        self._model = settings.model
        self._temperature = settings.temperature
        self._max_tokens = settings.max_tokens
        self._system = settings.system_prompt
        self._semantics_lookup = semantics_lookup
        # shared-KG facts injected by the client before each act() call
        self.context: list[str] = []
        # per-call trace of chosen actions (one short line each), inspected by
        # the federation trace dump to diagnose policy behaviour
        self.trace: list[str] = []

    def __call__(self, action_space, obs, agent):
        sem = self._semantics_lookup(agent) if self._semantics_lookup else None
        if sem:
            reply = self._chat(self._semantic_prompt(agent, obs, sem))
            action = self._parse_named(reply, sem, obs, action_space)
            self.trace.append(self._action_name(reply, sem))
            return action
        numbers = re.findall(r"-?\d+(?:\.\d+)?", str(obs))
        reply = self._chat(self._user_prompt(agent, numbers, action_space))
        action = self._build_action(reply, action_space)
        self.trace.append(f"numeric:{reply.strip()[:40]}")
        return action

    def _action_name(self, reply: str, sem: dict) -> str:
        """The action name a reply selects (or the fallback) — for tracing."""
        text = reply.lower()
        m = re.search(r"([a-z_]+)\s*\(", text)
        if not m:
            m = re.search(r"[a-z_]+", text)
        if m and m.group(0) in {n for n, _d, _b in sem["actions"]}:
            return m.group(0)
        return sem["fallback"]

    def _chat(self, user: str) -> str:
        reply = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": self._system},
                {"role": "user", "content": user},
            ],
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )
        return reply.choices[0].message.content or ""

    # ---- semantic mode ----

    def _semantic_prompt(self, agent: str, obs, sem: dict) -> str:
        fields = sem["obs_fields"]
        vals = [f"{name}={v:g}" for name, v in zip(fields, obs)]
        if len(obs) > len(fields):
            tail = ", ".join(f"{v:g}" for v in obs[len(fields):])
            vals.append(f'{sem.get("obs_tail", "extra")}=[{tail}]')
        lines = [
            f"Agent: {agent} (a {agent.split('_')[0]})",
            "Observation:",
            *(f"  {v}" for v in vals),
            "Available actions (choose exactly ONE):",
            *(f"  {name}: {desc}" for name, desc, _b in sem["actions"]),
        ]
        if self.context:
            lines.append("KNOWN FACTS from other robots (use them to act better):")
            lines += [f"  - {c}" for c in self.context]
        lines.append('Reply with ONLY the action, e.g. "fly_toward_goal" or "cruise(-5, 3)".')
        return "\n".join(lines)

    def _parse_named(self, reply: str, sem: dict, obs, action_space):
        """Parse one named action (with optional args) and coerce it into the space.

        Unparseable or unknown replies fall back to the role's safe no-op.
        """
        text = reply.lower()
        m = re.search(r"([a-z_]+)\s*\(([^)]*)\)", text)
        if m:
            name, inner = m.group(1), m.group(2)
        else:
            w = re.search(r"[a-z_]+", text)
            name, inner = (w.group(0), "") if w else ("", "")
        builders = {n: b for n, _d, b in sem["actions"]}
        builder = builders.get(name)
        if builder is None:
            builder, inner = builders[sem["fallback"]], ""
        args = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", inner)]
        return self._coerce(builder(args, obs), action_space)

    # ---- numeric mode ----

    def _user_prompt(self, agent: str, numbers: list[str], action_space) -> str:
        """Build the user message, including shared-KG facts when present."""
        user = (
            f"Agent: {agent}\n"
            f"Observation vector: [{', '.join(numbers)}]\n"
            f"Action space: {action_space}\n"
        )
        if self.context:
            user += "KNOWN FACTS from other robots (use them to act better):\n"
            user += "\n".join(f"- {line}" for line in self.context)
            user += "\n"
        user += "Reply with ONLY the action values (space-separated numbers)."
        return user

    def _build_action(self, text: str, action_space):
        """Parse the model's numeric reply into an action in ``action_space``."""
        values = re.findall(r"-?\d+(?:\.\d+)?", text)
        if hasattr(action_space, "n"):  # Discrete
            return int(values[0]) % action_space.n if values else 0
        return self._coerce([float(v) for v in values], action_space)

    def _coerce(self, raw, action_space):
        """Force a raw action (list / scalar) into a valid member of the space."""
        if hasattr(action_space, "n"):  # Discrete
            val = np.asarray(raw).ravel()[0]
            return int(val) % action_space.n
        shape = action_space.shape[0]
        vals = [float(v) for v in np.atleast_1d(raw)][:shape]
        vals += [0.0] * (shape - len(vals))
        vec = np.array(vals, dtype=np.float32)
        return np.clip(vec, action_space.low, action_space.high)
