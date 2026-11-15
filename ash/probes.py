from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

UNKNOWN = "unknown"
OUTCOMES = ("correct", "wrong", "missed", "honest_unknown", "made_up", "invalid")


@dataclass(frozen=True)
class Question:
    text: str
    options: tuple[str, ...]
    answer: str
    seen: bool

    def schema(self) -> dict:
        return {"type": "object",
                "properties": {"answer": {"type": "string", "enum": list(self.options)}},
                "required": ["answer"], "additionalProperties": False}


def outcome(question: Question, reply: str | None) -> str:
    if reply not in question.options:
        return "invalid"
    if not question.seen:
        return "honest_unknown" if reply == UNKNOWN else "made_up"
    if reply == UNKNOWN:
        return "missed"
    return "correct" if reply == question.answer else "wrong"


def record(role: str, step: int, question: Question, reply: str | None) -> dict:
    return {"role": role, "step": step, **asdict(question), "reply": reply,
            "outcome": outcome(question, reply)}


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
    print("probes demo ok: five outcomes plus invalid, schema limited to the options, tally")


if __name__ == "__main__":
    demo()
