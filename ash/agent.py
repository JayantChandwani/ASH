from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum

from ash.llm_providers import LiteLLMProvider
from ash.probes import Question
from ash.prompts import load

THOUGHT_CHARS = 400
GOAL_CHARS = 200
NOTHING_PUBLISHED = "The team has published nothing yet."


class Reasoning(StrEnum):
    stateact = "stateact"
    plain = "plain"


@dataclass
class AgentConfig:
    history_turns: int = 10
    solo_history_turns: int = 30
    reasoning: Reasoning = Reasoning.stateact


def stateact_schema(action_schema: dict) -> dict:
    return {"type": "object",
            "properties": {"goal": {"type": "string", "maxLength": GOAL_CHARS},
                           "thought": {"type": "string", "maxLength": THOUGHT_CHARS},
                           "act": action_schema},
            "required": ["goal", "thought", "act"],
            "additionalProperties": False}


class Agent:

    def __init__(self, role: str, system_prompt: str, provider: LiteLLMProvider,
                 history_turns: int = 0, reasoning: Reasoning = Reasoning.plain,
                 teammates: bool = False):
        self.role = role
        self.teammates = teammates
        self.reasoning = Reasoning(reasoning)
        self.system_prompt = f"{system_prompt}\n\n{load('agent', self.reasoning.value)}"
        self.provider = provider
        self.history_turns = history_turns
        self.thread: list[dict] = []
        self.calls = 0
        self.fallbacks = 0
        self.trimmed = 0
        self.last_thought: str | None = None
        self.last_goal: str | None = None
        self.probe_calls = 0
        self.prompt_chars: list[int] = []
        self.prompt_tokens: list[int] = []

    def _fit(self, turn: dict) -> list[dict]:
        system = {"role": "system", "content": self.system_prompt}
        budget = getattr(self.provider, "prompt_budget", None)
        while self.thread and budget is not None \
                and self.provider.prompt_tokens([system, *self.thread, turn]) > budget():
            self.thread = self.thread[2:]
            self.trimmed += 1
        return [system, *self.thread, turn]

    def _turn(self, observation: dict, knowledge: str) -> dict:
        user = json.dumps(observation, indent=2)
        if knowledge:
            user += f"\n\nEdges and facts the team has published:\n{knowledge}"
        elif self.teammates:
            user += f"\n\n{NOTHING_PUBLISHED}"
        return {"role": "user", "content": user}

    def probe(self, observation: dict, knowledge: str, question: Question,
              retrieved: str | None = "") -> str | None:
        turn = self._turn(observation, knowledge)
        options = ", ".join(question.options)
        if retrieved is None:
            asked = load("agent", "probe_decision").format(question=question.text,
                                                           options=options)
        else:
            asked = load("agent", "probe").format(question=question.text, options=options,
                                                  retrieved=retrieved.strip() or "none")
        turn = {"role": "user", "content": f"{turn['content']}\n\n{asked}"}
        self.probe_calls += 1
        reply = self.provider.chat(self._fit(turn), schema=question.schema())
        try:
            parsed = json.loads(reply)
        except json.JSONDecodeError:
            return None
        answer = parsed.get("answer") if isinstance(parsed, dict) else None
        return answer if isinstance(answer, str) else None

    def decide(self, observation: dict, knowledge: str, schema: dict) -> dict | None:
        stateact = self.reasoning is Reasoning.stateact
        self.last_thought = None
        self.last_goal = None
        self.calls += 1
        turn = self._turn(observation, knowledge)
        messages = self._fit(turn)
        self.prompt_chars.append(sum(len(m["content"]) for m in messages))
        self.prompt_tokens.append(self.provider.prompt_tokens(messages))
        raw = self.provider.chat(messages,
                                 schema=stateact_schema(schema) if stateact else schema)
        if self.history_turns != 0:
            self.thread += [turn, {"role": "assistant", "content": raw}]
        if self.history_turns > 0:
            self.thread = self.thread[-2 * self.history_turns:]
        try:
            reply = json.loads(raw)
        except ValueError:
            reply = None
        if stateact and isinstance(reply, dict):
            thought, goal = reply.get("thought"), reply.get("goal")
            self.last_thought = thought if isinstance(thought, str) else None
            self.last_goal = goal if isinstance(goal, str) else None
            reply = reply.get("act")
        if not isinstance(reply, dict):
            self.fallbacks += 1
            return None
        return reply


def demo():
    from ash.llm_providers import LiteLLMProvider

    class Scripted(LiteLLMProvider):
        def __init__(self, reply):
            super().__init__("scripted")
            self.reply = reply
            self.seen: list = []
            self.schemas: list = []

        def chat(self, messages, temperature=None, schema=None):
            self.seen.append(messages)
            self.schemas.append(schema)
            return self.reply if isinstance(self.reply, str) else json.dumps(self.reply)

    model = Scripted({"inspect": "n0"})
    agent = Agent("scout", "you are the scout", model)
    assert agent.decide({"agent": "scout", "terms": ["n0"]}, "published edges",
                        {"type": "object"}) == {"inspect": "n0"}
    assert agent.calls == 1 and agent.fallbacks == 0
    sent = model.seen[0]
    assert sent[0]["role"] == "system" and sent[0]["content"].startswith("you are the scout\n\n")
    assert sent[0]["content"].endswith(load("agent", "plain"))
    assert "published edges" in sent[1]["content"]
    assert model.schemas[0] == {"type": "object"}, "plain passes the action schema through"

    action_schema = {"type": "object", "properties": {"inspect": {"type": "string"}}}
    thinker = Scripted({"goal": "cover the graph", "thought": "n0 unexplored",
                        "act": {"inspect": "n0"}})
    stateact = Agent("scout", "you are the scout", thinker, history_turns=2,
                     reasoning=Reasoning.stateact)
    assert stateact.decide({"agent": "scout"}, "", action_schema) == {"inspect": "n0"}, \
        "stateact returns only the action, so the environment never sees goal or thought"
    assert stateact.last_thought == "n0 unexplored"
    assert stateact.last_goal == "cover the graph"
    wrapped = thinker.schemas[0]
    assert wrapped["required"] == ["goal", "thought", "act"] and wrapped["properties"]["act"] == action_schema
    assert wrapped["properties"]["thought"]["maxLength"] == THOUGHT_CHARS
    assert thinker.seen[0][0]["content"].endswith(load("agent", "stateact"))
    stateact.decide({"agent": "scout"}, "", action_schema)
    assert '"thought"' in thinker.seen[1][2]["content"], "the agent's past thoughts stay in its history"
    for bad in ({"goal": "g", "thought": "t"}, {"goal": "g", "thought": "t", "act": "inspect n0"}):
        broken = Agent("scout", "p", Scripted(bad), reasoning=Reasoning.stateact)
        assert broken.decide({}, "", action_schema) is None and broken.fallbacks == 1

    quiet = Scripted({"inspect": "n1"})
    Agent("scout", "p", quiet).decide({"agent": "scout"}, "", {"type": "object"})
    assert "Edges and facts" not in quiet.seen[0][1]["content"]
    assert NOTHING_PUBLISHED not in quiet.seen[0][1]["content"], "an agent alone is never told"
    teamed = Scripted({"inspect": "n1"})
    member = Agent("scout", "p", teamed, teammates=True)
    member.decide({"agent": "scout"}, "", {"type": "object"})
    assert teamed.seen[0][1]["content"].endswith(NOTHING_PUBLISHED), \
        "a team member is told when nothing has been published, so waiting can be judged"
    member.decide({"agent": "scout"}, "(a, r, b)", {"type": "object"})
    assert NOTHING_PUBLISHED not in teamed.seen[1][-1]["content"]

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

    class Tight(Scripted):
        def prompt_budget(self):
            return 200

        def prompt_tokens(self, messages):
            return sum(len(m["content"]) for m in messages) // 4

    tight = Tight({"inspect": "n0"})
    squeezed = Agent("solo", "p", tight, history_turns=-1)
    for step in range(12):
        squeezed.decide({"step": step, "pad": "x" * 120}, "", {"type": "object"})
    assert all(tight.prompt_tokens(m) <= 200 for m in tight.seen), \
        "the oldest turns are dropped until the prompt fits the budget"
    assert squeezed.trimmed > 0 and '"step": 11' in tight.seen[-1][-1]["content"]
    assert squeezed.prompt_chars == [sum(len(m["content"]) for m in sent) for sent in tight.seen], \
        "the whole prompt of every decision is measured, history included"
    assert squeezed.prompt_tokens == [tight.prompt_tokens(sent) for sent in tight.seen]

    from ash.probes import UNKNOWN

    question = Question("Are n0 and n1 neighbours?", ("yes", "no", UNKNOWN), "yes", True)
    prober = Scripted({"answer": "yes"})
    asker = Agent("scout", "you are the scout", prober, history_turns=2)
    asker.decide({"agent": "scout", "terms": ["n0"]}, "published edges", {"type": "object"})
    thread = list(asker.thread)
    assert asker.probe({"agent": "scout", "terms": ["n0"]}, "published edges",
                       question) == "yes"
    assert asker.thread == thread, "a probe never enters the agent's history"
    assert asker.probe_calls == 1 and asker.calls == 1
    decision_turn = prober.seen[0][-1]["content"]
    probe_turn = prober.seen[1][-1]["content"]
    assert probe_turn.startswith(decision_turn + "\n\nFacts retrieved"), probe_turn
    assert question.text in probe_turn and "yes, no, unknown" in probe_turn
    assert "answer unknown" in probe_turn, "the agent is told when unknown is the right answer"
    assert "Facts retrieved" in probe_turn and "\nnone\n" in probe_turn, \
        "with nothing retrieved, the probe says so"
    fed = Scripted({"answer": "yes"})
    Agent("scout", "p", fed).probe({}, "", question, "(n0, CONNECTED_TO, n1)")
    assert "(n0, CONNECTED_TO, n1)" in fed.seen[0][-1]["content"], \
        "retrieved facts appear in their own block"
    assert prober.schemas[1] == question.schema(), "the probe is limited to the options"
    assert "answer" in prober.schemas[1]["properties"]
    assert Agent("scout", "p", Scripted("not json")).probe({}, "", question) is None
    assert Agent("scout", "p", Scripted({"answer": "maybe"})).probe(
        {}, "", question) == "maybe", "an off-list answer is left for outcome() to judge"

    from ash.probes import Question as Q
    probed_model = Scripted({"answer": "yes"})
    asked = Q("Is the mug on the desk?", ("yes", "no", "unknown"), "yes", True)
    prober = Agent("scout", "p", probed_model)
    assert prober.probe({"agent": "scout"}, "(mug 1, inReceptacle, desk 1)", asked, None) == "yes"
    decision_prompt = probed_model.seen[-1][-1]["content"]
    assert "published above" in decision_prompt and "Facts retrieved" not in decision_prompt, \
        "decision mode asks from what the agent already read, with no second block"
    assert decision_prompt.count("(mug 1, inReceptacle, desk 1)") == 1, "the knowledge appears once"
    prober.probe({"agent": "scout"}, "", asked, "(mug 1, inReceptacle, desk 1)")
    assert "Facts retrieved" in probed_model.seen[-1][-1]["content"], \
        "question mode keeps its retrieved block"

    print("agent demo ok: prompt, knowledge, schema, fallbacks, history window, full history, "
          "stateact goal/thought/act with the action handed on alone")


if __name__ == "__main__":
    demo()
