"""LLM-based triple extraction from a client's local transitions.

Prompts the configured OpenAI-compatible endpoint to distil an episode
transcript into knowledge triples ``(subject, predicate, object, confidence)``
anchored to the shared-goal schema (targets, search area, battery, outcomes).

Falls back to the rule-based extractor on ANY failure (endpoint offline,
malformed reply), so a federation round never breaks because of the model.
"""

from __future__ import annotations

import re

from ash.fl.simulation.sim_client import rule_based_extract
from ash.triple import Triple
from ash.utils.settings import ExtractionSettings, LLMSettings, Settings

SYSTEM_PROMPT = (
    "You extract knowledge triples from a warehouse robot's episode experience. "
    "The warehouse is a search grid: observers scan for targets, drones fly to "
    "find and deliver them (limited battery), provisioners recharge drones. "
    "Rewards: +10 target found, +25 delivered, -10 left the search area, "
    "-20 collision or off the map.\n"
    "Output ONLY lines in this exact format, no prose, no numbering:\n"
    "(subject, predicate, object, confidence)\n"
    "Rules: subject and object are short snake_case CONCEPTS (e.g. target, "
    "obstacle, low_battery, search_area_edge) — never robot names like "
    "drone_0. predicate is a relation (requires, increases, reduces, yields, "
    "enables, causes); confidence is a number between 0.0 and 1.0 reflecting "
    "how sure you are (prefer values above 0.2; near-zero means too uncertain "
    "to share).\n"
    "Good cross-robot examples:\n"
    "(heavy_fragile_item, requires, slow_route, 0.85)\n"
    "(low_battery, reduces, delivery_speed, 0.8)\n"
    "(dense_obstacle_area, increases, collision_risk, 0.9)\n"
    "(target_near_base, reduces, delivery_distance, 0.75)"
)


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


_TRIPLE_RE = re.compile(r"\(([^()]+)\)")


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
        # Junk guard: small models echo the agent name, write self-loops, or mark
        # near-zero confidence on invented facts — none of that is shareable.
        if s == source or s == obj or confidence <= 0.0:
            continue
        if (s, pred, obj) in seen:
            continue
        seen.add((s, pred, obj))
        triples.append(Triple(s, pred, obj, confidence=confidence, source=source))
        if len(triples) >= max_triples:
            break
    return triples


class LLMExtractor:
    """Callable extractor with the same signature as ``rule_based_extract``."""

    def __init__(self, llm: LLMSettings, extraction: ExtractionSettings):
        from openai import OpenAI

        self._client = OpenAI(base_url=llm.base_url, api_key=llm.api_key)
        self._model = llm.model
        self._temperature = llm.temperature
        self._extraction = extraction

    def __call__(self, transitions, source: str) -> list[Triple]:
        if not transitions:
            return []
        try:
            reply = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": transcript(
                        transitions, source, self._extraction.max_events)},
                ],
                temperature=self._temperature,
                max_tokens=self._extraction.max_tokens,
            )
            text = reply.choices[0].message.content or ""
            triples = parse_triples(text, source, self._extraction.max_triples)
            if triples:
                return triples
        except Exception:
            # LLM is best-effort: never let extraction break a federation round.
            pass
        return rule_based_extract(transitions, source)


def make_extractor(settings: Settings):
    """Pick the extractor from settings: rule-based, or LLM with rule fallback."""
    if settings.extraction.kind == "rule":
        return rule_based_extract
    return LLMExtractor(settings.llm, settings.extraction)


def demo() -> None:
    """Self-check: parsing + transcript on fabricated transitions."""
    text = (
        "Sure! Here are the triples:\n"
        "(low_battery, reduces, drone_range, 0.91)\n"
        "(low battery, increases, collision risk, 2.3)\n"  # normalised + clipped
        "(bad line without parens\n"
        "(only, two)\n"
        "(low_battery, reduces, drone_range, 0.5)\n"  # duplicate key
        "(drone_0, requires, search_area_edge, 0.0)\n"  # agent-echo + conf 0.0
        "(provisioner_0, enables, provisioner_0, 1.0)\n"  # self-loop
    )
    ts = parse_triples(text, "drone_0", max_triples=10)
    keys = [t.key() for t in ts]
    assert ("low_battery", "reduces", "drone_range") in keys
    assert ("low_battery", "increases", "collision_risk") in keys
    assert ("drone_0", "requires", "search_area_edge") not in keys
    assert ("provisioner_0", "enables", "provisioner_0") not in keys
    assert len(ts) == 2  # malformed + duplicate + junk dropped
    assert ts[1].confidence == 1.0  # 2.3 clipped

    from ash.envs import Transition

    trs = [
        Transition(obs=[12.0, 3.0], reward=10.0, done=False, info={}, agent="drone_0"),
        Transition(obs=[0.0, 0.0], reward=0.0, done=False, info={}, agent="drone_0"),
        Transition(obs=[5.0, 1.0], reward=-20.0, done=False, info={}, agent="drone_0"),
    ]
    line = transcript(trs, "drone_0", max_events=5)
    assert "events=2" in line and "total_steps=3" in line
    assert "reward=+10" in line and "reward=-20" in line
    assert "reward=+0" not in line
    print("extractor demo OK:")
    for t in ts:
        print("  ", t)


if __name__ == "__main__":
    demo()
