"""In-process Client implementation for the HeMAC testbed.

A :class:`SimClient` is a per-agent view over the ONE shared environment: it
acts for exactly one agent, privately records that agent's transitions, and
distils them into triples at :meth:`share` time. The shared env and the episode
loop live in the orchestrator (:mod:`ash.fl.simulation.federation`), not here.

Only distilled triples ever leave via :meth:`share` — raw transitions are
consumed (dropped) at extraction time.
"""

from __future__ import annotations

from ash.envs import AgentEnv, Transition
from ash.fl.client import Client
from ash.triple import Triple, render


class SimClient(Client):
    """One agent of the shared world."""

    def __init__(self, name: str, env: AgentEnv, policy, extractor=None):
        self.name = name  # agent name, e.g. "drone_0"
        self._env = env  # shared env — used only for action spaces
        self.policy = policy
        self.local_kg: list[Triple] = []
        self._shared_context: list[Triple] = []
        self._transitions: list[Transition] = []
        self._extractor = extractor or rule_based_extract
        # cumulative stats across rounds (fleet metric source)
        self.orders = 0
        self.total_reward = 0.0
        self.agent_steps = 0

    # ---- Client interface ----

    def act(self, obs, agent) -> object:
        """Act, giving the policy any shared-KG context it can consume.

        Policies opt in by exposing a ``context`` attribute (e.g. LLMAdapter);
        plain-callable policies (scripted/random) ignore it.
        """
        if self._shared_context and hasattr(self.policy, "context"):
            self.policy.context = render(self._shared_context)
        return self.policy(self._env.action_space(agent), obs, agent)

    def record(self, transition: Transition) -> None:
        """Record one of this agent's own transitions (ignored if another agent's)."""
        if transition.agent != self.name:
            return
        self._transitions.append(transition)
        self.total_reward += transition.reward
        self.agent_steps += 1
        if transition.reward >= 10:
            self.orders += 1

    def share(self) -> list[Triple]:
        """Distil recorded transitions into triples; consume the raw data."""
        triples = self._extractor(self._transitions, self.name)
        self.local_kg.extend(triples)
        self._transitions.clear()
        return triples

    def query(self, state) -> list[Triple]:
        return self._shared_context

    # ---- helpers ----

    def set_shared_context(self, triples: list[Triple]) -> None:
        """Inject triples retrieved from the shared KG (by the round loop)."""
        self._shared_context = triples


def rule_based_extract(transitions: list[Transition], source: str) -> list[Triple]:
    """Phase-1 rule-based triple extraction from raw transitions.

    Distills a small, deterministic set of triples from each transition that
    carries a non-zero reward (a meaningful event). Kept deliberately simple and
    role-agnostic; the LLM-based extractor is the later, richer replacement.
    """
    triples: list[Triple] = []
    seen = set()
    for t in transitions:
        if abs(t.reward) < 1e-6:
            continue
        pred, obj = _event(t)
        key = ("target", pred, obj)
        if key in seen:
            continue
        seen.add(key)
        triples.append(Triple("target", pred, obj, confidence=min(abs(t.reward) / 100.0, 1.0), source=source))
    return triples


def _event(t: Transition) -> tuple[str, str]:
    if t.reward > 0:
        return "yields_reward", "approaching_target"
    return "costs", "leaving_search_area"
