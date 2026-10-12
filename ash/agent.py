from __future__ import annotations

import json

from ash.llm_providers import LiteLLMProvider


class Agent:

    def __init__(self, role: str, system_prompt: str, provider: LiteLLMProvider):
        self.role = role
        self.system_prompt = system_prompt
        self.provider = provider
        self.calls = 0
        self.fallbacks = 0

    def decide(self, observation: dict, knowledge: str, schema: dict) -> dict | None:
        user = json.dumps(observation, indent=2)
        if knowledge:
            user += f"\n\nEdges and facts the team has published:\n{knowledge}"
        self.calls += 1
        raw = self.provider.chat(
            [{"role": "system", "content": self.system_prompt},
             {"role": "user", "content": user}], schema=schema)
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
    assert agent.decide({"agent": "scout", "nodes": ["n0"]}, "published edges",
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

    print("agent demo ok: prompt, knowledge, schema, fallbacks")


if __name__ == "__main__":
    demo()
