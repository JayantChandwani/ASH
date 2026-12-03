from __future__ import annotations

import json
from typing import Any

from ash.kg import Triple
from ash.memory import Upload, count_tokens, fact_text, prompt_body

SYSTEM = "You are an AI assistant that determines which facts contradict each other."
SCHEMA = {"type": "object",
          "properties": {"contradicted_facts": {"type": "array", "items": {"type": "string"}}},
          "required": ["contradicted_facts"],
          "additionalProperties": False}


def invalidate_prompt() -> str:
    return prompt_body("zep_invalidate.txt")


class ZepStyleMemory:

    def __init__(self, llm: Any) -> None:
        self.llm = llm
        self.items: dict[str, dict] = {}
        self.sources: dict[str, set[str]] = {}
        self.next_id = 0
        self.calls = 0
        self.tokens = 0
        self.broken = 0
        self.invalidated = 0
        self.expired_new = 0

    def apply(self, round_id: int, uploads: list[Upload]) -> None:
        for upload in uploads:
            self._apply_one(upload)

    def triples(self) -> set[Triple]:
        return set(self.valid().values())

    def valid(self) -> dict[str, Triple]:
        return {key: item["fact"] for key, item in self.items.items()
                if item["invalid_at"] is None}

    def expired(self) -> dict[str, int]:
        return {key: item["invalid_at"] for key, item in self.items.items()
                if item["invalid_at"] is not None}

    def disputed(self) -> set[tuple[str, str]]:
        return set()

    def snapshot(self) -> dict:
        nodes = [{"id": key, "label": fact_text(item["fact"])[:40],
                  "text": fact_text(item["fact"]),
                  "triple": [item["fact"].subject, item["fact"].predicate, item["fact"].object],
                  "valid_at": item["valid_at"], "invalid_at": item["invalid_at"],
                  "sources": sorted(self.sources.get(key, ()))}
                 for key, item in self.items.items()]
        return {"nodes": nodes, "edges": []}

    def _related(self, fact: Triple) -> dict[str, dict]:
        return {key: item for key, item in self.items.items()
                if item["invalid_at"] is None
                and (item["fact"].subject == fact.subject
                     or item["fact"].object == fact.object)}

    def _ids(self, reply: str) -> list[str]:
        try:
            parsed = json.loads(reply)
        except json.JSONDecodeError:
            self.broken += 1
            return []
        if not isinstance(parsed, dict) or not isinstance(parsed.get("contradicted_facts"), list):
            self.broken += 1
            return []
        return [str(key) for key in parsed["contradicted_facts"]]

    def _apply_one(self, upload: Upload) -> None:
        live = self._related(upload.fact)
        contradicted: list[str] = []
        if live:
            existing = "\n".join(f"id={key} round={item['valid_at']} fact={fact_text(item['fact'])}"
                                 for key, item in sorted(live.items()))
            user = (invalidate_prompt()
                    .replace("{context['existing_edges']}", existing)
                    .replace("{context['new_edge']}",
                             f"round={upload.round_seen} fact={fact_text(upload.fact)}"))
            messages = [{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": user}]
            reply = self.llm.chat(messages, temperature=0.0, schema=SCHEMA)
            self.calls += 1
            self.tokens += count_tokens(self.llm, messages, reply)
            contradicted = [key for key in self._ids(reply) if key in live]
        newer = sorted(self.items[key]["valid_at"] for key in contradicted
                       if self.items[key]["valid_at"] > upload.round_seen)
        key = f"z{self.next_id}"
        self.items[key] = {"fact": upload.fact, "valid_at": upload.round_seen,
                           "invalid_at": newer[0] if newer else None}
        self.sources[key] = {upload.source}
        self.next_id += 1
        if newer:
            self.expired_new += 1
        for old in contradicted:
            if self.items[old]["valid_at"] < upload.round_seen:
                self.items[old]["invalid_at"] = upload.round_seen
                self.invalidated += 1


def demo():
    class Scripted:
        def __init__(self, replies: list[str]) -> None:
            self.replies = list(replies)
            self.prompts: list[str] = []

        def chat(self, messages, temperature=None, schema=None) -> str:
            self.prompts.append(messages[-1]["content"])
            return self.replies.pop(0)

    mug_desk = Triple("mug 1", "inReceptacle", "desk 1")
    mug_held = Triple("mug 1", "holds", "executor")
    mug_fridge = Triple("mug 1", "inReceptacle", "fridge 1")

    model = Scripted([json.dumps({"contradicted_facts": ["z9"]}),
                      json.dumps({"contradicted_facts": ["z0", "z1"]})])
    memory = ZepStyleMemory(model)
    memory.apply(0, [Upload("scout", mug_desk, 0)])
    assert memory.triples() == {mug_desk}
    assert memory.calls == 0, "nothing to compare against, so no call"
    assert model.prompts == [], "and nothing is sent"

    memory.apply(1, [Upload("executor", mug_held, 1)])
    assert memory.triples() == {mug_desk, mug_held}, \
        "an id that was not offered is ignored, so nothing is invalidated"
    memory.apply(2, [Upload("executor", mug_fridge, 2)])
    assert memory.triples() == {mug_fridge}, "the fridge invalidated both earlier places"
    assert memory.items["z0"]["invalid_at"] == 2 and memory.items["z1"]["invalid_at"] == 2
    assert memory.invalidated == 2 and memory.calls == 2
    assert memory.expired() == {"z0": 2, "z1": 2}, "the earlier facts are kept, not deleted"
    assert memory.sources["z0"] == {"scout"}

    assert "id=z0 round=0 fact=(mug 1, inReceptacle, desk 1)" in model.prompts[1], \
        model.prompts[1]
    assert "<NEW FACT>" in model.prompts[1] and "{context['new_edge']}" not in model.prompts[1], \
        "the template is filled in before it is sent"

    broken = Scripted(["not json"])
    quiet = ZepStyleMemory(broken)
    quiet.apply(0, [Upload("scout", mug_desk, 0)])
    quiet.apply(1, [Upload("executor", mug_held, 1)])
    assert quiet.broken == 1 and quiet.invalidated == 0, "a broken reply invalidates nothing"
    assert quiet.triples() == {mug_desk, mug_held}, "and stores both, keeping the newer one"

    unrelated = Scripted([json.dumps({"contradicted_facts": []})])
    elsewhere = ZepStyleMemory(unrelated)
    elsewhere.apply(0, [Upload("scout", Triple("pen 1", "inReceptacle", "desk 1"), 0)])
    elsewhere.apply(1, [Upload("scout", Triple("cup 1", "inReceptacle", "shelf 1"), 1)])
    assert elsewhere.calls == 0, "a fact sharing neither subject nor object is never compared"

    late_model = Scripted([json.dumps({"contradicted_facts": ["z0"]})])
    late = ZepStyleMemory(late_model)
    late.apply(0, [Upload("executor", mug_fridge, 2)])
    late.apply(1, [Upload("scout", mug_desk, 0)])
    assert late.triples() == {mug_fridge}, \
        "as in Graphiti: a fact older than the one it contradicts is the one expired"
    assert late.items["z1"]["invalid_at"] == 2 and late.items["z0"]["invalid_at"] is None
    assert late.expired_new == 1 and late.invalidated == 0

    tied = ZepStyleMemory(Scripted([json.dumps({"contradicted_facts": ["z0"]})]))
    tied.apply(0, [Upload("scout", mug_desk, 1), Upload("executor", mug_fridge, 1)])
    assert tied.triples() == {mug_desk, mug_fridge}, "same time: Graphiti expires neither"

    print("zep_baseline memory demo ok: only related valid facts are shown, contradicted ids "
          "are invalidated from that round, and a broken reply invalidates nothing")


if __name__ == "__main__":
    demo()
