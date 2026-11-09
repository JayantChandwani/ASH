from __future__ import annotations

import re

from ash.kg import Triple

SURFACE = re.compile(r"On the (?P<recep>.+?), you see (?P<items>.+?)\.")
OPENED = re.compile(r"The (?P<recep>.+?) is open\. In it, you see (?P<items>.+?)\.")
CLOSED = re.compile(r"The (?P<recep>.+?) is closed\.")
PICK = re.compile(r"You pick up the (?P<obj>.+?) from the (?P<recep>.+?)\.")
MOVE = re.compile(r"You move the (?P<obj>.+?) to the (?P<recep>.+?)\.")
CARRY = re.compile(r"You are carrying: (?P<items>.+?)\.")
HEAT = re.compile(r"You heat the (?P<obj>.+?) using the (?P<recep>.+?)\.")
COOL = re.compile(r"You cool the (?P<obj>.+?) using the (?P<recep>.+?)\.")
CLEAN = re.compile(r"You clean the (?P<obj>.+?) using the (?P<recep>.+?)\.")
TOGGLE = re.compile(r"You turn on the (?P<obj>.+?)\.")
SLICE = re.compile(r"You sliced the (?P<obj>.+?) with the (?P<tool>.+?)\.")
NORMAL = re.compile(r"This is a normal (?P<recep>.+?)\. In it, you see (?P<items>.+?)\.")

PLACED = ("inReceptacle", "inReceptacleObject")
LISTING = (SURFACE, OPENED, NORMAL)


def listing(text: str) -> list[str]:
    text = (text or "").strip().strip("[]").strip()
    if not text or text.rstrip(".").strip().lower() in ("nothing", "none"):
        return []
    parts = re.split(r",\s*and\s+|,\s*|\s+and\s+", text)
    return [re.sub(r"^(?:a|an|the|some)\s+", "", p.strip()).strip(" .")
            for p in parts if p.strip()]


def read_observation(observation: dict) -> list[Triple]:
    text = observation.get("observation", "")
    agent = str(observation.get("agent", "agent"))
    facts: list[Triple] = []
    for pattern in LISTING:
        for match in pattern.finditer(text):
            recep = match.group("recep").strip()
            relation = "inReceptacleObject" if pattern is NORMAL else "inReceptacle"
            for obj in listing(match.group("items")):
                facts.append(Triple(obj, relation, recep))
    for match in OPENED.finditer(text):
        facts.append(Triple(match.group("recep").strip(), "opened", "True"))
    for match in CLOSED.finditer(text):
        facts.append(Triple(match.group("recep").strip(), "opened", "False"))
    for match in CARRY.finditer(text):
        for obj in listing(match.group("items")):
            facts.append(Triple(obj, "holds", agent))
    for match in PICK.finditer(text):
        facts.append(Triple(match.group("obj").strip(), "holds", agent))
    for match in MOVE.finditer(text):
        facts.append(Triple(match.group("obj").strip(), "inReceptacle",
                            match.group("recep").strip()))
    for match in HEAT.finditer(text):
        facts.append(Triple(match.group("obj").strip(), "isHot", "True"))
    for match in COOL.finditer(text):
        facts.append(Triple(match.group("obj").strip(), "isCool", "True"))
    for match in CLEAN.finditer(text):
        facts.append(Triple(match.group("obj").strip(), "isClean", "True"))
    for match in TOGGLE.finditer(text):
        facts.append(Triple(match.group("obj").strip(), "isToggled", "True"))
    for match in SLICE.finditer(text):
        facts.append(Triple(match.group("obj").strip(), "isSliced", "True"))
    return facts


def revise_observation(observation: dict, own: dict) -> list[Triple]:
    text = observation.get("observation", "")
    agent = str(observation.get("agent", "agent"))
    stale: list[Triple] = []
    for pattern in LISTING:
        for match in pattern.finditer(text):
            recep = match.group("recep").strip()
            present = set(listing(match.group("items")))
            relation = "inReceptacleObject" if pattern is NORMAL else "inReceptacle"
            stale += [t for t in own.values()
                      if t.predicate == relation and t.object == recep
                      and t.subject not in present]
    for match in CARRY.finditer(text):
        present = set(listing(match.group("items")))
        stale += [t for t in own.values()
                  if t.predicate == "holds" and t.object == agent and t.subject not in present]
    if "You are not carrying anything." in text:
        stale += [t for t in own.values() if t.predicate == "holds" and t.object == agent]
    return list({t.key(): t for t in stale}.values())


def write_observation(observation: dict) -> str:
    return observation.get("observation", "")


def demo():
    from ash.alfworld.env import SCOUT

    def read(text: str, agent: str = SCOUT) -> set[tuple[str, str, str]]:
        return {t.key() for t in read_observation({"agent": agent, "observation": text})}

    assert read("On the desk 1, you see a mug 1, a pen 2, and a pencil 2.") == {
        ("mug 1", "inReceptacle", "desk 1"),
        ("pen 2", "inReceptacle", "desk 1"),
        ("pencil 2", "inReceptacle", "desk 1")}, "a surface listing"
    assert read("The drawer 1 is open. In it, you see a key 1 and a cd 2.") == {
        ("key 1", "inReceptacle", "drawer 1"),
        ("cd 2", "inReceptacle", "drawer 1"),
        ("drawer 1", "opened", "True")}, "an open container lists its contents"
    assert read("The drawer 1 is closed.") == {("drawer 1", "opened", "False")}
    assert read("On the desk 1, you see nothing.") == set(), "an empty listing makes no fact"
    assert read("The drawer 1 is open. In it, you see nothing.") == {
        ("drawer 1", "opened", "True")}, "an open but empty container"

    assert read("You pick up the mug 1 from the desk 1.") == {
        ("mug 1", "holds", SCOUT)}, "picking up means carrying, not location"
    assert read("You move the mug 1 to the desk 2.") == {
        ("mug 1", "inReceptacle", "desk 2")}
    assert read("You are carrying: [a mug 1, a key 1].") == {
        ("mug 1", "holds", SCOUT), ("key 1", "holds", SCOUT)}
    assert read("You are not carrying anything.") == set()
    assert read("You heat the mug 1 using the microwave 1.") == {("mug 1", "isHot", "True")}
    assert read("You cool the apple 1 using the fridge 1.") == {("apple 1", "isCool", "True")}
    assert read("You clean the mug 1 using the sinkbasin 1.") == {("mug 1", "isClean", "True")}
    assert read("You turn on the desklamp 1.") == {("desklamp 1", "isToggled", "True")}
    assert read("You sliced the apple 1 with the knife 1.") == {("apple 1", "isSliced", "True")}
    assert read("This is a normal fridge 1. In it, you see a mug 1.") == {
        ("mug 1", "inReceptacleObject", "fridge 1")}
    assert read("You arrive at desk 1.") == set(), "arriving says nothing about contents"

    own = {t.key(): t for t in read_observation(
        {"agent": SCOUT,
         "observation": "On the desk 1, you see a mug 1 and a pen 2."})}
    assert len(own) == 2
    stale = {t.key() for t in revise_observation(
        {"agent": SCOUT, "observation": "On the desk 1, you see a mug 1."}, own)}
    assert stale == {("pen 2", "inReceptacle", "desk 1")}, \
        "a full listing retracts objects that have left, and keeps the ones still there"
    empty = {t.key() for t in revise_observation(
        {"agent": SCOUT, "observation": "On the desk 1, you see nothing."}, own)}
    assert empty == {("mug 1", "inReceptacle", "desk 1"), ("pen 2", "inReceptacle", "desk 1")}, \
        "an empty listing clears the whole receptacle"

    carried = {t.key(): t for t in read_observation(
        {"agent": SCOUT, "observation": "You are carrying: [a mug 1, a pen 2]."})}
    dropped = {t.key() for t in revise_observation(
        {"agent": SCOUT, "observation": "You are carrying: [a mug 1]."}, carried)}
    assert dropped == {("pen 2", "holds", SCOUT)}
    assert {t.key() for t in revise_observation(
        {"agent": SCOUT, "observation": "You are not carrying anything."}, carried)} == {
        ("mug 1", "holds", SCOUT), ("pen 2", "holds", SCOUT)}

    assert revise_observation({"agent": SCOUT, "observation": "On the bed 1, you see a mug 1."},
                              own) == [], "another receptacle says nothing about desk 1"

    view = {"observation": "On the desk 1, you see a mug 1."}
    assert write_observation(view) == view["observation"]
    assert write_observation({"observation": "Nothing happens."}) == "Nothing happens."
    print("alfworld extractor demo ok: surfaces, containers, closed, pickup, move, inventory, "
          "heat, cool, clean, toggle, slice, and a full listing retracts what has left")


if __name__ == "__main__":
    demo()
