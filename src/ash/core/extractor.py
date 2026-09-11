"""Knowledge extraction: turning a client's private experience into shareable items.

One :class:`Extractor` interface, two implementations over the same pipeline
(transcript -> LLM -> parse):

- **KGExtractor**: distils the transcript into knowledge triples
  ``(subject, predicate, object, confidence)`` anchored to the shared-goal
  schema (targets, obstacles, battery, outcomes) — the structured artifact.
- **TextExtractor**: the LLM writes plain-sentence memory notes instead — the
  "shared textual memory" baseline arm (B2).

No guardrails (research surface): endpoint/API failures raise loudly; a model
reply that parses to nothing means the client shares nothing that round. The
rule-based extractor below is a standalone extraction kind (``kind: "rule"``),
not a hidden fallback.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from ash.envs import Transition
from ash.triple import Triple
from ash.utils.settings import ExtractionSettings, LLMSettings

# --------------------------------------- rule-based extractor (standalone kind)


def _event(t: Transition) -> tuple[str, str]:
    if t.reward > 0:
        return "yields_reward", "approaching_target"
    return "costs", "leaving_search_area"


def rule_based_extract(transitions: list[Transition], source: str) -> list[Triple]:
    """Deterministic triples from transitions with a non-zero (eventful) reward.

    Deliberately simple and role-agnostic; usable as the extraction kind
    ``"rule"`` when no LLM is wanted.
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


# --------------------------------------- shared transcript


def transcript(transitions, source: str, max_events: int) -> str:
    """Compress the client's transitions into a short text transcript.

    Only eventful transitions (non-zero reward) are shown, capped at
    ``max_events`` — a 600-step episode would not fit in the prompt.
    """
    eventful = [t for t in transitions if abs(t.reward) >= 1e-6]
    lines = [f"agent={source} total_steps={len(transitions)} events={len(eventful)}"]
    for t in eventful[:max_events]:
        obs = ", ".join(f"{v:.0f}" for v in list(t.obs)[:4])
        lines.append(f"reward={t.reward:+.0f} obs=[{obs}]")
    if len(eventful) > max_events:
        lines.append(f"... and {len(eventful) - max_events} more events")
    return "\n".join(lines)


# --------------------------------------- the Extractor interface


class Extractor(ABC):
    """Interface for turning private experience into shareable items.

    Call it like ``extractor(transitions, agent_name) -> list`` — a list of
    :class:`~ash.triple.Triple` (KG arms) or plain ``str`` notes (text arm).
    Subclasses supply the system prompt and the reply parser; this base owns
    the LLM client and the template flow.

    No guardrails: extraction is a research surface, so failures (endpoint
    down, malformed API response) propagate loudly instead of being swapped
    for fallback data. A model reply that parses to nothing is *not* an error
    — the client simply shares nothing that round.
    """

    def __init__(self, llm: LLMSettings, extraction: ExtractionSettings):
        from openai import OpenAI

        self._client = OpenAI(base_url=llm.base_url, api_key=llm.api_key)
        self._model = llm.model
        self._temperature = llm.temperature
        self._extraction = extraction

    @abstractmethod
    def _system_prompt(self) -> str: ...

    @abstractmethod
    def _parse(self, text: str, source: str) -> list: ...

    def __call__(self, transitions, source: str) -> list:
        if not transitions:
            return []
        reply = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": self._system_prompt()},
                {"role": "user", "content": transcript(
                    transitions, source, self._extraction.max_events)},
            ],
            temperature=self._temperature,
            max_tokens=self._extraction.max_tokens,
        )
        return self._parse(reply.choices[0].message.content or "", source)


# --------------------------------------- KGExtractor (proposed method)

SYSTEM_PROMPT = (
    "You extract knowledge triples from a warehouse robot's episode experience. "
    "The warehouse is a search grid: observers scan for targets, quadcopters "
    "fly to find and deliver them (limited battery), provisioners recharge "
    "quadcopters from the road network. Rewards: +10 target found, +25 "
    "delivered, -10 left the search area, -20 collision or off the map.\n"
    "Output ONLY lines in this exact format, no prose, no numbering:\n"
    "(subject, predicate, object, confidence)\n"
        "Extract THREE kinds of knowledge:\n"
        "1. World facts: how the warehouse behaves, e.g. (low_battery, reduces, "
        "delivery_speed, 0.8).\n"
        "2. Strategy insights: actionable advice distilled from what worked or "
        "what failed — what a robot SHOULD do or avoid given a situation, e.g.\n"
        "  (low_battery, recommends, return_to_base_before_far_targets, 0.9)\n"
        "  (dense_obstacle_area, avoids, direct_approach, 0.85)\n"
        "  (target_near_base, recommends, prioritize_closest_target, 0.8)\n"
        "3. Historical events: record where things happened and what the "
        "outcome was, e.g. (west_corridor, yields, frequent_targets, 0.7), "
        "(narrow_passage, costs, slow_delivery, 0.6).\n"
    "Strategy predicates: recommends, avoids, requires_first. Keep subject "
    "and object as short snake_case concepts (e.g. target, obstacle, "
    "low_battery) or behaviours. Facts about specific robots are fine when "
    "informative, e.g. (drone_0, found, target_in_west_corridor, 0.9) — but "
    "never invent target identifiers: this warehouse does not number targets, "
    "so describe targets by location or situation instead (target_near_base, "
    "target_in_dense_area).\n"
    "Quality: only emit facts another robot could act on. Never emit numbers "
    "as subjects or objects (e.g. 'grid yields 25' is garbage), never restate "
    "the scoring rules as facts (e.g. 'target yields high_reward' is trivial), "
    "and never pair a concept with a bare number (e.g. 'battery low 20').\n"
    "confidence is a number between 0.0 and 1.0 reflecting how sure you are "
    "(prefer values above 0.2; near-zero means too uncertain to share)."
)


class KGExtractor(Extractor):
    """Extracts triples ``(s, p, o, confidence)`` — world facts AND strategy insights."""

    def _system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def _parse(self, text: str, source: str) -> list[Triple]:
        return parse_triples(text, source, self._extraction.max_triples)


# --------------------------------------- TextExtractor (B2 baseline)

NOTE_PROMPT = (
    "You write memory notes for a warehouse robot to share with OTHER robots.\n"
    "The warehouse is a search grid: observers scan for targets, quadcopters "
    "fly to find and deliver them (limited battery), provisioners recharge "
    "quadcopters from the road network.\n"
    "Write at most {n} SHORT one-sentence notes: what you observed about the "
    "world (targets, obstacles, battery, roads) and what worked or what "
    "failed — practical advice other robots can act on.\n"
    "Output ONLY the notes, one per line, no numbering, no bullets. Never "
    "mention robot names like drone_0."
)


class TextExtractor(Extractor):
    """Writes plain-sentence memory notes — the shared artifact is free text.

    Returns ``list[str]``: no triple structure, no confidence. Content mirrors
    the KG arms so the comparison isolates the *representation*.
    """

    def _system_prompt(self) -> str:
        return NOTE_PROMPT.format(n=self._extraction.max_triples)

    def _parse(self, text: str, source: str) -> list[str]:
        return parse_notes(text, source, self._extraction.max_triples)


def parse_notes(text: str, source: str, max_notes: int) -> list[str]:
    """Parse free-text memory notes out of model output (one per line).

    Guards: drop very short lines, agent-name echoes, and duplicates.
    """
    notes: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        note = line.strip().lstrip("-•*").strip()
        if len(note) < 12 or source in note or note.lower() in seen:
            continue
        seen.add(note.lower())
        notes.append(note)
        if len(notes) >= max_notes:
            break
    return notes


# --------------------------------------- triple parsing helpers (KG arm)


_TRIPLE_RE = re.compile(r"\(([^()]+)\)")

# Utility filter: triples whose subject/object is a bare number (the model
# mangling reward events into facts, e.g. "grid yields 25") or a vacuous
# concept that is true by definition ("target yields high_reward") carry no
# actionable knowledge and are dropped at parse time.
_NUMERIC = re.compile(r"^\d+(_points)?$")
_VACUOUS_OBJECTS = {"reward", "high_reward", "positive_reward", "low_reward",
                    "points", "more", "less", "good", "bad"}


def _useful(s: str, obj: str) -> bool:
    if _NUMERIC.match(s) or _NUMERIC.match(obj):
        return False
    return obj not in _VACUOUS_OBJECTS


def _clean(part: str) -> str:
    """Normalise one s/p/o field to snake_case; empty if nothing usable."""
    return re.sub(r"[^a-z0-9_]", "", part.strip().lower().replace(" ", "_"))


def parse_triples(text: str, source: str, max_triples: int) -> list[Triple]:
    """Parse ``(s, p, o[, c])`` triples out of model output; ignore malformed lines.

    Accepts both parenthesized lines ``(a, b, c, 0.9)`` and bare comma-separated
    lines ``a, b, c, 0.9`` — small models often drop the parentheses.
    """
    triples: list[Triple] = []
    seen: set[tuple[str, str, str]] = set()
    groups = _TRIPLE_RE.findall(text)
    if groups:
        candidates = [g.split(",") for g in groups]
    else:
        candidates = [ln.split(",") for ln in text.splitlines() if "," in ln]
    for parts in candidates:
        parts = [p.strip().strip("'\"") for p in parts]
        if len(parts) < 3:
            continue
        s, pred, obj = _clean(parts[0]), _clean(parts[1]), _clean(parts[2])
        if not (s and pred and obj):
            continue
        confidence = 0.8  # model omitted it
        if len(parts) >= 4:
            try:
                confidence = min(max(float(parts[3]), 0.0), 1.0)
            except ValueError:
                pass
        # Junk guard: drop self-loops, zero-confidence inventions, and
        # low-utility facts (numeric mangles, vacuous concepts). Robot names
        # as subjects are ALLOWED — role-specific facts like
        # (drone_0, found, target_in_west_corridor) are useful social knowledge.
        if s == obj or confidence <= 0.0 or not _useful(s, obj):
            continue
        if (s, pred, obj) in seen:
            continue
        seen.add((s, pred, obj))
        triples.append(Triple(s, pred, obj, confidence=confidence, source=source))
        if len(triples) >= max_triples:
            break
    return triples


def make_extractor(settings):
    """Pick the extractor from settings: rule-based, KG, or text."""
    kind = settings.extraction.kind
    if kind == "rule":
        return rule_based_extract
    if kind == "text":
        return TextExtractor(settings.llm, settings.extraction)
    return KGExtractor(settings.llm, settings.extraction)


def demo() -> None:
    """Self-check: parsing + transcript on fabricated transitions."""
    text = (
        "Sure! Here are the triples:\n"
        "(low_battery, reduces, drone_range, 0.91)\n"
        "(low battery, increases, collision risk, 2.3)\n"  # normalised + clipped
        "(bad line without parens\n"
        "(only, two)\n"
        "(low_battery, reduces, drone_range, 0.5)\n"  # duplicate key
        "(drone_0, requires, search_area_edge, 0.0)\n"  # conf 0.0
        "(provisioner_0, enables, provisioner_0, 1.0)\n"  # self-loop
        "(grid, yields, 25, 1.0)\n"  # numeric mangle
        "(target, yields, high_reward, 0.9)\n"  # vacuous object
        "(drone_0, found, target_in_west_corridor, 0.9)\n"  # robot fact: kept
    )
    ts = parse_triples(text, "drone_0", max_triples=10)
    keys = [t.key() for t in ts]
    assert ("low_battery", "reduces", "drone_range") in keys
    assert ("low_battery", "increases", "collision_risk") in keys
    assert ("drone_0", "requires", "search_area_edge") not in keys  # conf 0.0
    assert ("provisioner_0", "enables", "provisioner_0") not in keys  # self-loop
    assert ("grid", "yields", "25") not in keys  # numeric mangle dropped
    assert ("target", "yields", "high_reward") not in keys  # vacuous dropped
    assert ("drone_0", "found", "target_in_west_corridor") in keys  # robot fact kept
    assert len(ts) == 3  # malformed + duplicate + junk + low-utility dropped
    assert ts[1].confidence == 1.0  # 2.3 clipped

    notes = parse_notes(
        "- Targets often appear near the base\n"
        "* Charging takes about 40 steps\n"
        "drone_0 should fly carefully\n"
        "Targets cluster near obstacles\n",
        "drone_0", max_notes=10,
    )
    assert notes == [
        "Targets often appear near the base",
        "Charging takes about 40 steps",
        "Targets cluster near obstacles",
    ], notes

    trs = [
        Transition(obs=[12.0, 3.0], reward=10.0, done=False, info={}, agent="drone_0"),
        Transition(obs=[0.0, 0.0], reward=0.0, done=False, info={}, agent="drone_0"),
        Transition(obs=[5.0, 1.0], reward=-20.0, done=False, info={}, agent="drone_0"),
    ]
    line = transcript(trs, "drone_0", max_events=5)
    assert "events=2" in line and "total_steps=3" in line
    assert "reward=+10" in line and "reward=-20" in line
    assert "reward=+0" not in line
    print("extractor demo OK")
    for t in ts:
        print("  ", t)


if __name__ == "__main__":
    demo()
