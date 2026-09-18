"""Rule-based experience -> triples for HeMAC observations. No LLM.

Shared vocabulary (used by any extraction arm):
  canon()   canonicalize an entity string (alias map = Phase-1 synonymy stand-in)
  zone_of() quantize absolute coords into a shared 4x4 grid zone entity
  clean()   junk guard: drop self-loops, empties, duplicates
  fields()  HeMAC raw obs vector -> labeled fields

Observation schemas (verified against the hemac package):

- observer  (11): [target_detected (+-1000), target_x, target_y, orientation,
                   self_x, self_y, 0, 0, 0, 0, 0]
- drone     (11): [goal_dx, goal_dy, charge_frac, base_dx, base_dy,
                   obstacle_right, obstacle_up, obstacle_left, obstacle_down,
                   other_drone_dx, other_drone_dy]   (offsets clipped +-50)
- provisioner (8): [target_x, target_y, drone_dx, drone_dy (clipped +-100),
                   open_east, open_north, open_west, open_south]
"""
from __future__ import annotations

import re

import numpy as np

from ash.knowledge import Triple

ALIASES = {
    "goal": "target", "poi": "target", "object": "target",
    "home": "base", "battery": "charge",
}
ZONE = 250  # 1000x1000 world -> 4x4 grid


def canon(name: str) -> str:
    """Canonicalize an entity string: lowercase, collapse space, alias."""
    s = re.sub(r"\s+", " ", name.strip().lower())
    return ALIASES.get(s, s)


def zone_of(x: float, y: float) -> str:
    """Quantize absolute world coords into a shared zone entity."""
    return f"zone_{int(x // ZONE)}_{int(y // ZONE)}"


def clean(triples: list[Triple]) -> list[Triple]:
    """Junk guard: drop self-loops, empties, duplicates."""
    seen: set[tuple[str, str, str]] = set()
    out = []
    for t in triples:
        if t.subject == t.object or not t.subject or not t.object:
            continue
        if t.key() in seen:
            continue
        seen.add(t.key())
        out.append(t)
    return out


def fields(role: str, obs) -> dict:
    """HeMAC raw observation vector -> labeled fields (one dict per role)."""
    o = [float(v) for v in obs]
    if role == "observer":
        return {"target_detected": o[0] > 0, "target_x": o[1], "target_y": o[2],
                "self_x": o[4], "self_y": o[5]}
    if role == "drone":
        return {"goal_dx": o[0], "goal_dy": o[1], "charge_frac": o[2],
                "base_dx": o[3], "base_dy": o[4],
                "obstacles": {"right": o[5], "up": o[6], "left": o[7], "down": o[8]},
                "other_drone_dx": o[9], "other_drone_dy": o[10]}
    # provisioner
    return {"target_x": o[0], "target_y": o[1], "drone_dx": o[2], "drone_dy": o[3],
            "open_directions": [d for d, v in
                                zip(("east", "north", "west", "south"), o[4:8]) if v > 0.5]}


class RuleExtractor:
    """Arm 1: direct structured-obs -> triples. Zero LLM cost."""

    def __init__(self, pois: list[tuple[str, float, float]] | None = None):
        """``pois``: named target anchors [(name, x, y)] for position->id lookup."""
        self.pois = pois or []

    def extract(self, role: str, agent: str, obs, action=None) -> list[Triple]:
        """One observation step -> cleaned triples (confidence 1.0: measured)."""
        f = fields(role, obs)
        t: list[Triple] = []

        if role == "observer":
            if f["target_detected"]:
                poi = min(self.pois, key=lambda p: abs(p[1] - f["target_x"]) + abs(p[2] - f["target_y"]))[0] \
                    if self.pois else "target"
                t += [Triple(agent, "detects", poi),
                      Triple(poi, "located_in", zone_of(f["target_x"], f["target_y"]))]
            t.append(Triple(agent, "located_in", zone_of(f["self_x"], f["self_y"])))

        elif role == "drone":
            t.append(Triple(agent, "charge",
                            "empty" if f["charge_frac"] < 1 / 3
                            else "half" if f["charge_frac"] < 2 / 3 else "full"))
            for thing, dx, dy in (("target", f["goal_dx"], f["goal_dy"]),
                                  ("base", f["base_dx"], f["base_dy"])):
                r = abs(dx) + abs(dy)
                t.append(Triple(agent, "at" if r < 20 else "near" if r < 100 else "far", thing))
            for d, dist in f["obstacles"].items():
                if dist < 25:
                    t.append(Triple(agent, "sees_obstacle", d))
            r = abs(f["other_drone_dx"]) + abs(f["other_drone_dy"])
            if 0.5 < r < 100:  # rel pos (0,0) is HeMAC echoing the drone itself
                t.append(Triple(agent, "near", "drone"))

        else:  # provisioner
            for d in f["open_directions"]:
                t.append(Triple(agent, "can_go", d))
            t.append(Triple("target", "located_in", zone_of(f["target_x"], f["target_y"])))
            if abs(f["drone_dx"]) + abs(f["drone_dy"]) < 100:
                t.append(Triple(agent, "near", "drone"))

        return clean(t)


def demo():
    """Self-check: one hand-built observation per role + junk-guard cases."""
    ex = RuleExtractor(pois=[("target_1", 700.0, 600.0)])

    d = ex.extract("drone", "drone_0", np.array([10, 20, 0.5, -5, 5, 3, 200, 3, 3, 15, -10], np.float32))
    keys = {t.key() for t in d}
    assert ("drone_0", "charge", "half") in keys, keys
    assert ("drone_0", "near", "target") in keys, keys
    assert ("drone_0", "at", "base") in keys, keys               # |dx|+|dy| = 10
    assert ("drone_0", "sees_obstacle", "right") in keys, keys
    assert ("drone_0", "sees_obstacle", "left") in keys, keys
    assert ("drone_0", "near", "drone") in keys, keys
    assert not any(t.key() == ("drone_0", "sees_obstacle", "up") for t in d), keys
    # self-echo: rel pos (0,0) means the "other drone" is itself
    d2 = ex.extract("drone", "drone_0", np.array([10, 20, 0.5, -5, 5, 3, 200, 3, 3, 0, 0], np.float32))
    assert not any(t.key() == ("drone_0", "near", "drone") for t in d2)

    o = ex.extract("observer", "observer_0", np.array([1000, 700, 600, 90, 200, 200] + [0] * 5, np.float32))
    okeys = {t.key() for t in o}
    assert ("observer_0", "detects", "target_1") in okeys, okeys
    assert ("target_1", "located_in", zone_of(700, 600)) in okeys, okeys
    assert ("observer_0", "located_in", zone_of(200, 200)) in okeys, okeys

    o2 = ex.extract("observer", "observer_0", np.array([-1000, 0, 0, 90, 200, 200] + [0] * 5, np.float32))
    assert not any("detects" == t.predicate for t in o2), o2

    p = ex.extract("provisioner", "provisioner_0", np.array([700, 600, -30, 40, 1, 0, 1, 0], np.float32))
    pkeys = {t.key() for t in p}
    assert ("provisioner_0", "can_go", "east") in pkeys, pkeys
    assert ("provisioner_0", "can_go", "west") in pkeys, pkeys
    assert ("target", "located_in", zone_of(700, 600)) in pkeys, pkeys

    junk = clean([Triple("a", "sees", "a"), Triple("a", "sees", "b"), Triple("a", "sees", "b")])
    assert len(junk) == 1 and junk[0].key() == ("a", "sees", "b"), junk

    assert canon("Goal") == "target" and canon("POI") == "target"
    print("extractor demo ok:",
          f"drone={len(d)}, observer={len(o)}, provisioner={len(p)} triples")


if __name__ == "__main__":
    demo()
