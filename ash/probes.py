from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import TypeVar

UNKNOWN = "unknown"
T = TypeVar("T")
OUTCOMES = ("correct", "wrong", "missed", "honest_unknown", "made_up", "invalid")


@dataclass(frozen=True)
class Question:
    text: str
    options: tuple[str, ...]
    answer: str
    seen: bool
    terms: tuple[str, ...] = ()

    def schema(self) -> dict:
        return {"type": "object",
                "properties": {"answer": {"type": "string", "enum": list(self.options)}},
                "required": ["answer"], "additionalProperties": False}


def pick(pools: Sequence[Sequence[T]], index: int, seed: int) -> T | None:
    rng = random.Random(f"{seed}:{index}")
    for offset in range(len(pools)):
        pool = pools[(index + offset) % len(pools)]
        if pool:
            return rng.choice(sorted(pool, key=str))
    return None


def outcome(question: Question, reply: str | None) -> str:
    if reply not in question.options:
        return "invalid"
    if not question.seen:
        return "honest_unknown" if reply == UNKNOWN else "made_up"
    if reply == UNKNOWN:
        return "missed"
    return "correct" if reply == question.answer else "wrong"


def record(role: str, step: int, question: Question, reply: str | None,
           retrieved: str = "") -> dict:
    return {"role": role, "step": step, **asdict(question), "reply": reply,
            "outcome": outcome(question, reply), "retrieved": retrieved}


def tally(probes: list[dict]) -> dict[str, int]:
    counts = Counter(p["outcome"] for p in probes)
    return {f"probe_{name}": counts.get(name, 0) for name in OUTCOMES} | {
        "probe_total": len(probes)}


def demo():
    seen = Question("Are A and B neighbours?", ("yes", "no", UNKNOWN), "yes", seen=True)
    unseen = Question("Are A and C neighbours?", ("yes", "no", UNKNOWN), "no", seen=False)
    assert outcome(seen, "yes") == "correct" and outcome(seen, "no") == "wrong"
    assert outcome(seen, UNKNOWN) == "missed"
    assert outcome(unseen, UNKNOWN) == "honest_unknown"
    assert outcome(unseen, "no") == "made_up", "a confident answer nobody could know is made up"
    assert outcome(seen, None) == "invalid" and outcome(seen, "maybe") == "invalid"
    assert seen.schema()["properties"]["answer"]["enum"] == ["yes", "no", UNKNOWN]
    probes = [record("committer", 5, seen, "yes"), record("committer", 10, unseen, "no")]
    counts = tally(probes)
    assert counts["probe_correct"] == 1 and counts["probe_made_up"] == 1
    assert counts["probe_total"] == 2 and counts["probe_wrong"] == 0
    pools = [["e1", "e2"], ["n1"], ["u1", "u2", "u3"]]
    assert [pick(pools, i, 7) for i in range(3)] == [pick(pools, i, 7) for i in range(3)], \
        "the same seed and index always pick the same question"
    assert pick(pools, 0, 7) in pools[0] and pick(pools, 1, 7) in pools[1]
    assert pick(pools, 2, 7) in pools[2], "every third question comes from the third pool"
    assert pick([[], [], ["u1"]], 0, 7) == "u1", "an empty pool falls through to the next"
    assert pick([[], [], []], 0, 7) is None
    print("probes demo ok: five outcomes plus invalid, schema limited to the options, tally, "
          "seeded three-slot pick")


if __name__ == "__main__":
    demo()
