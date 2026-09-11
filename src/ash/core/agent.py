"""LLM agent that maps an observation to an action.

Talks to any OpenAI-compatible endpoint (local Ollama by default; point
``base_url`` at any provider to switch). Every agent runs in **semantic
mode**: a ``semantics_lookup(agent)`` must return the role's semantics — its
``purpose`` (the system prompt), named observation fields, and a menu of named
actions (see :data:`ash.envs.hemac.ROLE_SEMANTICS`). The model replies with
one action line (e.g. ``cruise(-5, 3)``), which is parsed and coerced into the
agent's action space. KG facts injected by the client (``self.context``)
appear in the prompt as KNOWN FACTS.

No numeric fallback: role semantics are mandatory (an agent without defined
role semantics is a definition gap and fails loudly).

The agent is callable and drop-in compatible with the plain ``policy(...)``
callables used by :meth:`ash.envs.AgentEnv.roll`.
"""

from __future__ import annotations

import re

import numpy as np

from ash.utils.settings import LLMSettings


class LLMAgent:
    """An LLM-backed action selector.

    Call it like ``adapter(action_space, obs, agent)``.
    """

    def __init__(self, settings: LLMSettings, semantics_lookup):
        from openai import OpenAI

        self._client = OpenAI(base_url=settings.base_url, api_key=settings.api_key)
        self._model = settings.model
        self._temperature = settings.temperature
        self._max_tokens = settings.max_tokens
        self._semantics_lookup = semantics_lookup
        # shared-KG facts injected by the client before each act() call
        self.context: list[str] = []
        # per-call trace of chosen actions (one short line each)
        self.trace: list[str] = []

    def __call__(self, action_space, obs, agent):
        sem = self._semantics_lookup(agent)
        if sem is None:
            raise KeyError(
                f"no role semantics defined for {agent!r} — every agent must "
                "define role semantics (purpose, display_name, obs_fields, actions)")
        # the role's purpose (static identity knowledge) is the system prompt,
        # numbered with the agent's instance; the KG supplies only dynamic,
        # situational facts
        system = (f'{sem["purpose"]} You are {sem["display_name"]} '
                  f'{agent.split("_")[-1]} (id: {agent}).')
        reply = self._chat(self._semantic_prompt(agent, obs, sem), system)
        name, action = self._parse_named(reply, sem, obs, action_space)
        self.trace.append(name)
        return action

    def _chat(self, user: str, system: str) -> str:
        reply = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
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
            f"Agent: {agent} (a {sem.get('display_name', agent.split('_')[0])})",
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
        """Parse one named action (with optional args); return ``(name, action)``.

        Unparseable or unknown replies fall back to the role's safe no-op; the
        returned name (post-fallback) feeds the action trace.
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
            builder, name, inner = builders[sem["fallback"]], sem["fallback"], ""
        args = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", inner)]
        return name, self._coerce(builder(args, obs), action_space)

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
