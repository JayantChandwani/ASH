"""The five update rules, behind one interface.

An episode hands the same uploads to every rule, in round order, and only the rule
differs. `apply` is called once per round, including rounds that carry nothing, so a
rule that orders by round always knows where it is.

    from experiments.memory import Upload, make_memory

    memory = make_memory("ours", relations)
    for round_id, uploads in replay:
        memory.apply(round_id, uploads)
        memory.triples()

`ours` drives the real `AlignmentServer` through real `AlignmentClient`s, so the round
seen logic from Part A is what gets tested rather than a copy of it.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ash.kg import Triple

PROMPTS = Path(__file__).with_name("prompts")
RULES = ("ours", "append_only", "untyped_overwrite", "mem0_style", "zep_style")


@dataclass(frozen=True)
class Upload:
    source: str
    fact: Triple
    round_seen: int


class Memory(Protocol):
    calls: int
    tokens: int

    def apply(self, round_id: int, uploads: list[Upload]) -> None: ...
    def triples(self) -> set[Triple]: ...
    def disputed(self) -> set[tuple[str, str]]: ...


def fact_text(fact: Triple) -> str:
    return f"({fact.subject}, {fact.predicate}, {fact.object})"


def prompt(name: str) -> str:
    text = (PROMPTS / name).read_text()
    _, _, body = text.partition("\n---\n")
    return body.strip()


def count_tokens(llm: Any, messages: list[dict], reply: str) -> int:
    counter = getattr(llm, "prompt_tokens", None)
    if counter is None:
        blob = "".join(str(m.get("content", "")) for m in messages) + reply
        return len(blob) // 4
    return counter(messages) + counter([{"role": "assistant", "content": reply}])


def default_llm() -> Any:
    from dataclasses import replace

    from ash.config import load_config
    from ash.llm_providers.provider import make_provider

    return make_provider(replace(load_config().extractor_llm, temperature=0.0))


def default_embedder() -> Any:
    from ash.config import load_config
    from ash.llm_providers.provider import make_embedder

    return make_embedder(load_config().embedder)


def make_memory(name: str, relations: tuple, llm: Any = None, embed: Any = None) -> Memory:
    if name == "ours":
        from experiments.memory.ours import OursMemory

        return OursMemory(relations)
    if name == "append_only":
        from experiments.memory.append_only import AppendOnlyMemory

        return AppendOnlyMemory()
    if name == "untyped_overwrite":
        from experiments.memory.untyped_overwrite import UntypedOverwriteMemory

        return UntypedOverwriteMemory()
    if name == "mem0_style":
        from experiments.memory.mem0_style import Mem0StyleMemory

        return Mem0StyleMemory(llm or default_llm(), embed or default_embedder())
    if name == "zep_style":
        from experiments.memory.zep_style import ZepStyleMemory

        return ZepStyleMemory(llm or default_llm())
    raise ValueError(f"unknown memory rule {name!r}; choose from {', '.join(RULES)}")


def demo():
    from ash.global_alignment.relations import load
    from experiments.memory.append_only import AppendOnlyMemory
    from experiments.memory.ours import OursMemory
    from experiments.memory.untyped_overwrite import UntypedOverwriteMemory

    relations = load("alfworld")
    mug_desk = Triple("mug 1", "inReceptacle", "desk 1")
    mug_held = Triple("mug 1", "holds", "executor")
    mug_fridge = Triple("mug 1", "inReceptacle", "fridge 1")
    rounds = [[Upload("scout", mug_desk, 0)],
              [Upload("executor", mug_held, 1)],
              [Upload("executor", mug_fridge, 2)]]

    def replay(memory: Memory) -> set[Triple]:
        for round_id, uploads in enumerate(rounds):
            memory.apply(round_id, uploads)
        return memory.triples()

    assert replay(AppendOnlyMemory()) == {mug_desk, mug_held, mug_fridge}, \
        "append-only keeps all three: stale"
    assert replay(UntypedOverwriteMemory()) == {mug_held, mug_fridge}, \
        "untyped overwrite drops the desk but keeps holds: contradictory"
    assert replay(OursMemory(relations)) == {mug_fridge}, "ours keeps the fridge alone"
    assert len(RULES) == 5 and "mem0_style" in RULES and "zep_style" in RULES
    assert make_memory("append_only", relations).triples() == set()
    print("memory demo ok: the worked example ends stale for append-only, contradictory for "
          "untyped overwrite, and correct for ours")


if __name__ == "__main__":
    demo()
