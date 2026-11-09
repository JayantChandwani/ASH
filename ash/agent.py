from __future__ import annotations

import json
from dataclasses import dataclass

from ash.llm_providers import LiteLLMProvider


@dataclass
class AgentConfig:
    history_turns: int = 10
    solo_history_turns: int = -1


class Agent:

    def __init__(self, role: str, system_prompt: str, provider: LiteLLMProvider,
                 history_turns: int = 0):
        self.role = role
        self.system_prompt = system_prompt
        self.provider = provider
        self.history_turns = history_turns
        self.thread: list[dict] = []
        self.calls = 0
        self.fallbacks = 0

    def decide(self, observation: dict, knowledge: str, schema: dict) -> dict | None:
        user = json.dumps(observation, indent=2)
        if knowledge:
            user += f"\n\nEdges and facts the team has published:\n{knowledge}"
        self.calls += 1
        turn = {"role": "user", "content": user}
        raw = self.provider.chat(
            [{"role": "system", "content": self.system_prompt}, *self.thread, turn],
            schema=schema)
        if self.history_turns != 0:
            self.thread += [turn, {"role": "assistant", "content": raw}]
        if self.history_turns > 0:
            self.thread = self.thread[-2 * self.history_turns:]
        try:
            action = json.loads(raw)
        except ValueError:
            action = None
        if not isinstance(action, dict):
            self.fallbacks += 1
            return None
        return action


def demo():
    from ash.llm_providers import LiteLLMProvider

    class Scripted(LiteLLMProvider):
        def __init__(self, reply):
            super().__init__("scripted")
            self.reply = reply
            self.seen: list = []

        def chat(self, messages, temperature=None, schema=None):
            self.seen.append(messages)
            return self.reply if isinstance(self.reply, str) else json.dumps(self.reply)

    model = Scripted({"inspect": "n0"})
    agent = Agent("scout", "you are the scout", model)
    assert agent.decide({"agent": "scout", "terms": ["n0"]}, "published edges",
                        {"type": "object"}) == {"inspect": "n0"}
    assert agent.calls == 1 and agent.fallbacks == 0
    sent = model.seen[0]
    assert sent[0] == {"role": "system", "content": "you are the scout"}
    assert "published edges" in sent[1]["content"]

    quiet = Scripted({"inspect": "n1"})
    Agent("scout", "p", quiet).decide({"agent": "scout"}, "", {"type": "object"})
    assert "Edges and facts" not in quiet.seen[0][1]["content"]

    for bad in ("not json", ["a", "list"], '"a string"'):
        failing = Agent("committer", "p", Scripted(bad))
        assert failing.decide({}, "", {"type": "object"}) is None
        assert failing.fallbacks == 1 and failing.calls == 1

    stateless = Scripted({"inspect": "n0"})
    once = Agent("scout", "p", stateless)
    for step in range(3):
        once.decide({"step": step}, "", {"type": "object"})
    assert [len(m) for m in stateless.seen] == [2, 2, 2] and once.thread == [], \
        "history_turns=0 keeps today's stateless prompt"

    remembering = Scripted({"inspect": "n0"})
    mem = Agent("scout", "p", remembering, history_turns=2)
    for step in range(4):
        mem.decide({"step": step}, "", {"type": "object"})
    assert [len(m) for m in remembering.seen] == [2, 4, 6, 6], "at most 2 past turns are replayed"
    last = remembering.seen[-1]
    assert [m["role"] for m in last] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert '"step": 1' in last[1]["content"] and '"step": 3' in last[-1]["content"], \
        "the oldest turns are dropped first"
    assert last[2]["content"] == '{"inspect": "n0"}', "the agent sees its own past replies"

    everything = Scripted({"inspect": "n0"})
    full = Agent("solo", "p", everything, history_turns=-1)
    for step in range(5):
        full.decide({"step": step}, "", {"type": "object"})
    assert [len(m) for m in everything.seen] == [2, 4, 6, 8, 10], "a negative window keeps every turn"

    print("agent demo ok: prompt, knowledge, schema, fallbacks, history window, full history")


if __name__ == "__main__":
    demo()
