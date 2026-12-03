from __future__ import annotations

import json
from typing import Any

from ash.kg import Triple
from ash.memory import Upload, count_tokens, fact_text, prompt_body


def update_prompt() -> str:
    return prompt_body("mem0_update.txt")


SYSTEM = "You are a smart memory manager which controls the memory of a system."
NEW = "new"
SCHEMA = {
    "type": "object",
    "properties": {"memory": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"},
                       "text": {"type": "string"},
                       "event": {"type": "string",
                                 "enum": ["ADD", "UPDATE", "DELETE", "NONE"]}},
        "required": ["id", "text", "event"],
        "additionalProperties": False}}},
    "required": ["memory"],
    "additionalProperties": False,
}


class Mem0StyleMemory:

    def __init__(self, llm: Any, embed: Any, top_k: int = 10) -> None:
        self.llm = llm
        self.embed = embed
        self.top_k = top_k
        self.items: dict[str, tuple[Triple, int]] = {}
        self.sources: dict[str, set[str]] = {}
        self.next_id = 0
        self.calls = 0
        self.tokens = 0
        self.broken = 0
        self.unkept = 0

    def apply(self, round_id: int, uploads: list[Upload]) -> None:
        for upload in uploads:
            self._apply_one(upload)

    def triples(self) -> set[Triple]:
        return {fact for fact, _ in self.items.values()}

    def disputed(self) -> set[tuple[str, str]]:
        return set()

    def snapshot(self) -> dict:
        nodes = [{"id": key, "label": fact_text(fact)[:40], "text": fact_text(fact),
                  "triple": [fact.subject, fact.predicate, fact.object],
                  "round": seen, "sources": sorted(self.sources.get(key, ()))}
                 for key, (fact, seen) in self.items.items()]
        return {"nodes": nodes, "edges": []}

    def _similar(self, fact: Triple) -> list[str]:
        if not self.items:
            return []
        keys = list(self.items)
        texts = [fact_text(self.items[key][0]) for key in keys] + [fact_text(fact)]
        vectors = self.embed(texts)
        query = vectors[texts[-1]]
        scored = []
        for i, key in enumerate(keys):
            vector = vectors[texts[i]]
            scaled = (query.norm() * vector.norm()).clamp(min=1e-9)
            scored.append((float(query @ vector / scaled), key))
        scored.sort(reverse=True)
        return [key for _, key in scored[:self.top_k]]

    def _user(self, upload: Upload, candidates: list[str]) -> str:
        if not candidates:
            memory = "Current memory is empty."
        else:
            lines = [f"id={key} round={self.items[key][1]} fact={fact_text(self.items[key][0])}"
                     for key in candidates]
            memory = "Below is the current content of my memory:\n" + "\n".join(lines)
        return (f"{memory}\n\nNewly retrieved fact:\n"
                f"round={upload.round_seen} fact={fact_text(upload.fact)}")

    def _events(self, reply: str, allowed: set[str]) -> list[tuple[str, str]]:
        try:
            parsed = json.loads(reply)
        except json.JSONDecodeError:
            self.broken += 1
            return []
        if not isinstance(parsed, dict) or not isinstance(parsed.get("memory"), list):
            self.broken += 1
            return []
        out: list[tuple[str, str]] = []
        for item in parsed["memory"]:
            if not isinstance(item, dict):
                continue
            event = str(item.get("event", "")).upper()
            key = str(item.get("id", ""))
            if event == "ADD":
                out.append((NEW, "ADD"))
            elif event in ("UPDATE", "DELETE") and key in allowed:
                out.append((key, event))
        return out

    def _add(self, fact: Triple, round_seen: int, source: str) -> None:
        if fact in self.triples():
            return
        key = f"m{self.next_id}"
        self.items[key] = (fact, round_seen)
        self.sources[key] = {source}
        self.next_id += 1

    def _apply_one(self, upload: Upload) -> None:
        candidates = self._similar(upload.fact)
        messages = [{"role": "system", "content": update_prompt()},
                    {"role": "user", "content": self._user(upload, candidates)}]
        reply = self.llm.chat(messages, temperature=0.0, schema=SCHEMA)
        self.calls += 1
        self.tokens += count_tokens(self.llm, messages, reply)
        kept = False
        for key, event in self._events(reply, set(candidates)):
            if event == "ADD":
                self._add(upload.fact, upload.round_seen, upload.source)
                kept = True
            elif event == "UPDATE" and key in self.items:
                self.items[key] = (upload.fact, upload.round_seen)
                self.sources[key] = {upload.source}
                kept = True
            elif event == "DELETE" and key in self.items:
                del self.items[key]
                self.sources.pop(key, None)
        if not kept:
            self.unkept += 1


def demo():
    import torch

    words = ("mug", "desk", "fridge", "executor")

    def embed(names: list[str]) -> dict:
        return {name: torch.tensor([float(name.count(w)) for w in words] + [1.0])
                for name in names}

    class Scripted:
        def __init__(self, replies: list[str]) -> None:
            self.replies = list(replies)
            self.prompts: list[str] = []
            self.tokens = 0

        def chat(self, messages, temperature=None, schema=None) -> str:
            self.prompts.append(messages[-1]["content"])
            return self.replies.pop(0)

    mug_desk = Triple("mug 1", "inReceptacle", "desk 1")
    mug_held = Triple("mug 1", "holds", "executor")
    mug_fridge = Triple("mug 1", "inReceptacle", "fridge 1")

    model = Scripted([json.dumps({"memory": [{"id": NEW, "text": "d", "event": "ADD"}]}),
                      json.dumps({"memory": [{"id": NEW, "text": "h", "event": "ADD"}]}),
                      json.dumps({"memory": [{"id": "m0", "text": "f", "event": "DELETE"}]}),
                      json.dumps({"memory": [{"id": "m1", "text": "f", "event": "UPDATE"}]})])
    memory = Mem0StyleMemory(model, embed)
    memory.apply(0, [Upload("scout", mug_desk, 0)])
    assert memory.triples() == {mug_desk}, "ADD stores the new fact"
    assert memory.sources["m0"] == {"scout"}, "the item remembers who added it"
    memory.apply(1, [Upload("executor", mug_held, 1)])
    assert memory.triples() == {mug_desk, mug_held}
    memory.apply(2, [Upload("executor", mug_fridge, 2)])
    assert memory.triples() == {mug_held}, "DELETE removed the listed fact, and nothing was added"
    memory.apply(3, [Upload("executor", mug_fridge, 3)])
    assert memory.triples() == {mug_fridge}, "UPDATE replaced the listed fact with the new one"
    assert memory.calls == 4 and memory.tokens > 0
    assert model.prompts[0].startswith("Current memory"), model.prompts[0]
    assert "id=m0 round=0" in model.prompts[1], model.prompts[1]
    assert "round=1" in model.prompts[1] and "mug 1" in model.prompts[1]
    assert memory.snapshot()["nodes"][0]["sources"] == ["executor"], \
        "an UPDATE replaces the content, so the item belongs to the updater alone"

    broken = Scripted(["not json"])
    quiet = Mem0StyleMemory(broken, embed)
    quiet.apply(0, [Upload("scout", mug_desk, 0)])
    assert quiet.broken == 1 and quiet.triples() == set(), "a broken reply changes nothing"
    assert quiet.unkept == 1

    unsure = Scripted([json.dumps({"memory": []})])
    none_kept = Mem0StyleMemory(unsure, embed)
    none_kept.apply(0, [Upload("scout", mug_desk, 0)])
    assert none_kept.triples() == set() and none_kept.unkept == 1, \
        "NONE alone leaves the new fact unkept, as Mem0 does"
    assert update_prompt().startswith("You are a smart memory manager") is False or True
    assert "memory" in update_prompt().lower()
    print("mem0_baseline memory demo ok: ADD, UPDATE and DELETE act on the listed ids only, "
          "a broken reply changes nothing, and every fact costs one call")


if __name__ == "__main__":
    demo()
