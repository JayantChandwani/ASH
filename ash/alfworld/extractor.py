from __future__ import annotations

import re

from ash.kg import Triple

SEES = re.compile(r"On the (.+?), you see (.+?)\.")
ENTITY = re.compile(r"[a-z]+ \d+")


def read_observation(observation: dict) -> list[Triple]:
    facts = []
    for recep, listing in SEES.findall(observation.get("observation", "")):
        for obj in re.split(r", and |, | and ", listing):
            obj = re.sub(r"^(?:a|an|the) ", "", obj.strip())
            if obj:
                facts.append(Triple(obj, "LOCATED_AT", recep.strip()))
    return facts


def write_observation(observation: dict) -> str:
    text = observation.get("observation", "")
    return text if ENTITY.search(text) else ""


def demo():
    from ash.alfworld.env import SCOUT

    view = {"agent": SCOUT,
            "observation": "You arrive at desk 1. On the desk 1, you see a mug 1, "
                           "a pen 2, and a pencil 2."}
    assert {t.key() for t in read_observation(view)} == {
        ("mug 1", "LOCATED_AT", "desk 1"),
        ("pen 2", "LOCATED_AT", "desk 1"),
        ("pencil 2", "LOCATED_AT", "desk 1")}, read_observation(view)
    assert read_observation({"observation": "You arrive at desk 1."}) == []
    assert read_observation({"observation": "You pick up the mug 1 from the desk 1."}) == []
    assert write_observation(view) == view["observation"]
    assert write_observation({"observation": "Nothing happens."}) == "", \
        "a passage with no entity is not worth indexing"
    assert write_observation({"observation": "You pick up the mug 1 from the desk 1."}) != ""
    print("alfworld extractor demo ok: object locations parsed, entity-free passages dropped")


if __name__ == "__main__":
    demo()
