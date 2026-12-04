from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from enum import StrEnum

from ash.extractor import ExtractorLayout, Unit, role_head, steps_text
from ash.llm_providers import LiteLLMProvider
from ash.logger import get_logger
from ash.prompts import load

log = get_logger(__name__)

SYSTEM_PROMPT = load("notes")
FRAMING_KEYS = frozenset({"agent"})
NOTES_SCHEMA = {
    "type": "object",
    "properties": {"notes": {"type": "array", "items": {"type": "string"}}},
    "required": ["notes"],
    "additionalProperties": False,
}


class WriterKind(StrEnum):
    llm = "llm"
    raw = "raw"


def normalized(text: str) -> str:
    return " ".join(text.lower().split())


class NotesWriter:

    def __init__(self, llm: LiteLLMProvider, window: int = 4,
                 contexts: Mapping[str, str] | None = None,
                 layout: str = ExtractorLayout.newest, role_context: bool = False,
                 ignore_keys: Iterable[str] = ("terms", "score", "feedback", "steps_left"), note_chars: int = 60):
        self.llm = llm
        self.note_chars = note_chars
        self.too_long = 0
        self.retries = 0
        self.window = window
        self.contexts = dict(contexts or {})
        self.layout = ExtractorLayout(layout)
        self.role_context = role_context
        self.ignore_keys = tuple(ignore_keys)
        self.units: dict[str, list[Unit]] = {}
        self.last_seen: dict[str, dict] = {}
        self.written: dict[str, set[str]] = {}

    def observe(self, agent: str, round_id: int, observation: dict,
                action: dict | None = None) -> list[str]:
        visible = {k: v for k, v in observation.items()
                   if k not in self.ignore_keys and k not in FRAMING_KEYS}
        self.units.setdefault(agent, []).append(
            Unit(round_id, self.last_seen.get(agent), action, visible))
        self.last_seen[agent] = visible
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": self._prompt(agent)}]
        reply = self.llm.chat(messages, schema=NOTES_SCHEMA)
        notes = self._notes(agent, reply)
        long = [n for n in notes if self._too_long(n)]
        if long:
            self.retries += 1
            retry = self.llm.chat([*messages, {"role": "assistant", "content": reply},
                                   {"role": "user", "content": self._shorter(long)}],
                                  schema=NOTES_SCHEMA)
            notes = [n for n in notes if not self._too_long(n)] + self._notes(agent, retry)
        written = self.written.setdefault(agent, set())
        fresh = []
        for text in notes:
            if self._too_long(text):
                self.too_long += 1
                log.debug("note over %d characters dropped: %r", self.note_chars, text)
                continue
            if text and normalized(text) not in written:
                written.add(normalized(text))
                fresh.append(text)
        return fresh

    def _notes(self, agent: str, reply: str) -> list[str]:
        try:
            parsed = json.loads(reply)
        except json.JSONDecodeError:
            parsed = None
        if not isinstance(parsed, dict) or not isinstance(parsed.get("notes"), list):
            log.warning("notes(%s): reply was not the expected JSON", agent)
            return []
        return [" ".join(str(note).split()) for note in parsed["notes"]]

    def _too_long(self, text: str) -> bool:
        return len(text) > self.note_chars > 0

    def _shorter(self, long: list[str]) -> str:
        listed = "\n".join(f"- {n}" for n in long)
        return (f"These notes are longer than {self.note_chars} characters and would be "
                f"thrown away:\n{listed}\nRewrite them as shorter notes, one fact each, "
                f"each at most {self.note_chars} characters. Reply with only the rewritten notes.")

    def _prompt(self, agent: str) -> str:
        units = self.units.get(agent, [])[-self.window:]
        context = self.contexts.get(agent, "") if self.role_context else ""
        limit = (f"\n\nEach note must be at most {self.note_chars} characters long; "
                 "a longer note is thrown away." if self.note_chars > 0 else "")
        return f"{role_head(context)}{steps_text(units, self.layout, 'write notes')}{limit}"


def demo():
    class Scripted(LiteLLMProvider):
        def __init__(self, replies: list[str]):
            self.replies = list(replies)
            self.prompts: list[str] = []

        def chat(self, messages, temperature=None, schema=None):
            assert schema == NOTES_SCHEMA
            self.prompts.append(messages[-1]["content"])
            return self.replies.pop(0)

    llm = Scripted(['{"notes": ["Mug 1 lies on desk 1.", "Desk 1 holds nothing else."]}',
                    '{"notes": ["mug 1 lies  on desk 1.", "Key 1 lies on desk 1."]}',
                    "not json", '{"notes": "one string"}',
                    '{"notes": ["Key 1 sits inside drawer 3, right next to a pen 2, a pencil 1 and a cd 3.", "Pen 2 lies in drawer 3."]}',
                    '{"notes": ["Key 1 sits inside drawer 3.", "Pencil 1 lies in drawer 3, right beside a cd 3, a pen 2 and a small key 4."]}'])
    writer = NotesWriter(llm, contexts={"scout": "find the key"})
    first = writer.observe("scout", 0, {"agent": "scout", "text": "On the desk 1, you see a mug 1.",
                                        "score": 0.5, "terms": ["desk 1"]})
    assert first == ["Mug 1 lies on desk 1.", "Desk 1 holds nothing else."]
    second = writer.observe("scout", 1, {"agent": "scout", "text": "You see a key 1."},
                            {"action": "look"})
    assert second == ["Key 1 lies on desk 1."], "a note already written is not written again"
    assert "0.5" not in llm.prompts[0] and "terms" not in llm.prompts[0], \
        "the score and the term list never reach the writer"
    assert "scout" not in llm.prompts[0], \
        "the agent's own name is framing, so the writer never sees it"
    assert "framing, not facts" in SYSTEM_PROMPT and "waiting or idle" in SYSTEM_PROMPT, \
        "and the prompt forbids noting the framing"
    assert "Newest step (write notes only from this)" in llm.prompts[1]
    assert "find the key" not in llm.prompts[0], "no task prompt by default, as for the extractor"
    assert "Relations" not in llm.prompts[0], "notes are free text: no relation list"
    assert writer.observe("scout", 2, {"agent": "scout", "text": "x"}) == []
    assert writer.observe("scout", 3, {"agent": "scout", "text": "y"}) == []
    assert "at most 60 characters" in llm.prompts[0], "the writer is told the limit"
    capped = writer.observe("scout", 4, {"agent": "scout", "text": "z"})
    assert writer.retries == 1 and "longer than 60 characters" in llm.prompts[-1], \
        "a note over the limit gets one retry, with the long notes named"
    assert capped == ["Pen 2 lies in drawer 3.", "Key 1 sits inside drawer 3."], capped
    assert writer.too_long == 1, "a note still over the limit after the retry is dropped whole"
    print("notes writer demo ok: same step layout as the extractor, new notes only, "
          "no score, bad replies give nothing, notes over the length limit dropped")


if __name__ == "__main__":
    demo()
