"""LLM agents for HeMAC: role-bound action menu + mission brief + LLM decision.

One ``Agent`` per env agent. The LLM picks a *semantic* action ("fly_toward_goal");
the agent layer translates it to the role's numeric action (e.g. a thrust vector
computed from the drone's own observation). On LLM failure: fallback policy.
"""
from __future__ import annotations

import json
import urllib.request

from ash.extractor import fields

OLLAMA_URL = "http://localhost:11434/api/chat"

# Verified against hemac source. Drone is continuous [vx, vy, recharge]:
# vx>0 east, vy>0 north; recharge>0 drains/hovers while trying to charge
# (works within charging_distance of base or any provisioner).
MENUS = {
    "observer": {"turn_right": 0, "turn_left": 1, "go_straight": 2},
    "provisioner": {"stay": 0, "go_east": 1, "go_north": 2, "go_west": 3, "go_south": 4},
    "drone": ["hover", "charge", "fly_toward_goal", "fly_to_base"],
}
FALLBACK = {"observer": "turn_right", "provisioner": "stay", "drone": "hover"}

ROLE_PURPOSE = {
    "observer": "You always move forward; your only controls are steering. "
                "Sweep the area to find targets — a detection is communicated to the drones automatically.",
    "drone": "You fly to targets to pick them up, then carry them to the base. "
             "Battery drains while flying. You can recharge near the base or near a provisioner.",
    "provisioner": "You drive on roads between intersections. Drones can recharge when near you, "
                   "so position yourself where drones need you (e.g. between base and the search area).",
}
TEAM = ("Team goal: find and deliver targets. "
        "The observer scans for targets and its detections reach the drones. "
        "The drone picks up targets and delivers them at the base. "
        "The provisioner is a road vehicle whose presence lets drones recharge.")


def describe(role: str, f: dict) -> str:
    """Labeled obs fields -> short English situation report for the LLM."""
    if role == "observer":
        seen = (f"Target detected at ({f['target_x']:.0f}, {f['target_y']:.0f})."
                if f["target_detected"] else "No target in view.")
        return f"{seen} You are at ({f['self_x']:.0f}, {f['self_y']:.0f})."
    if role == "drone":
        dirs = []
        for name, dx, dy in (("target", f["goal_dx"], f["goal_dy"]),
                             ("base", f["base_dx"], f["base_dy"])):
            compass = (f"{abs(dx):.0f} east" if dx > 0 else f"{abs(dx):.0f} west" if dx < 0 else "")
            compass += (f", {abs(dy):.0f} north" if dy > 0 else f", {abs(dy):.0f} south" if dy < 0 else "")
            dirs.append(f"{name}: {compass or 'here'}")
        near = [d for d, v in f["obstacles"].items() if v < 25]
        other = ("Another drone is nearby." if abs(f["other_drone_dx"]) + abs(f["other_drone_dy"]) < 100
                 else "No other drone near.")
        return (f"Battery {f['charge_frac']:.0%}. Target offset — {dirs[0]}. Base offset — {dirs[1]}. "
                f"Obstacles close: {', '.join(near) or 'none'}. {other}")
    # provisioner
    return (f"Target at ({f['target_x']:.0f}, {f['target_y']:.0f}). "
            f"Closest drone offset: ({f['drone_dx']:.0f}, {f['drone_dy']:.0f}). "
            f"Roads open: {', '.join(f['open_directions']) or 'none'}.")


def chat(model: str, messages: list[dict], temperature: float = 0.6) -> str:
    """Minimal ollama /api/chat call (stdlib only)."""
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps({"model": model, "messages": messages, "stream": False,
                         "options": {"temperature": temperature}}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["message"]["content"]


class Agent:
    """One LLM-driven agent in the HeMAC world."""

    def __init__(self, name: str, model: str = "qwen2.5:7b", chat_fn=chat,
                 temperature: float = 0.6):
        self.name = name
        self.role = name.split("_")[0]     # observer / drone / provisioner
        self.model = model
        self.chat_fn = chat_fn
        self.temperature = temperature
        self.menu = MENUS[self.role]
        self.fallbacks = 0                 # count of decisions the LLM failed to make
        self.system = (
            f"You are {name}, the {self.role} in a warehouse search-and-rescue team. {ROLE_PURPOSE[self.role]}\n"
            f"{TEAM}\n\nYour action menu (reply with EXACTLY one of these names, nothing else):\n"
            + "\n".join(f"- {a}" for a in self.menu))

    def decide(self, obs, knowledge: str | None = None) -> object:
        """Observation (+ optional recalled knowledge) -> numeric action."""
        f = fields(self.role, obs)
        situation = describe(self.role, f)
        if knowledge:
            situation += f"\n\nWhat the team knows that may help:\n{knowledge}"
        try:
            reply = self.chat_fn(self.model, [
                {"role": "system", "content": self.system},
                {"role": "user", "content": situation}], self.temperature)
            flat = reply.lower().replace("_", " ")
            act = next(a for a in self.menu if a.replace("_", " ") in flat)
        except Exception:
            act = None
        if act is None:                    # LLM down / unparseable -> safe fallback
            self.fallbacks += 1
            act = FALLBACK[self.role]
        return self._numeric(act, f)

    def _numeric(self, act: str, f: dict) -> object:
        """Semantic action -> env action (int, or drone thrust vector)."""
        if self.role == "drone":
            if act == "hover":
                return [0.0, 0.0, 0.0]
            if act == "charge":
                return [0.0, 0.0, 1.0]
            dx, dy = (f["goal_dx"], f["goal_dy"]) if act == "fly_toward_goal" else (f["base_dx"], f["base_dy"])
            n = max((abs(dx) + abs(dy)) / 10.0, 1e-6)   # L1-normalize to speed 10
            return [float(dx) / n, float(dy) / n, 0.0]
        return self.menu[act]


def demo():
    """Self-check with a scripted LLM (no network): menu parsing, numeric
    conversion, fallback on garbage."""
    import numpy as np

    scripted = iter(["I think fly_toward_goal is best.", "charge", "GO STRAIGHT please",
                     "banana", "stay"])
    fake = lambda model, messages, temperature=0.6: next(scripted)

    a = Agent("drone_0", chat_fn=fake)
    obs = np.array([10, 20, 0.5, -5, 5, 3, 200, 3, 3, 0, 0], np.float32)
    v = a.decide(obs)
    assert isinstance(v, list) and len(v) == 3 and v[2] == 0.0, v          # fly_toward_goal
    v2 = a.decide(obs)
    assert v2 == [0.0, 0.0, 1.0], v2                                       # charge

    o = Agent("observer_0", chat_fn=fake)
    assert o.decide(np.zeros(11, np.float32)) == 2, "go_straight -> 2"
    o.decide(np.zeros(11, np.float32))
    assert o.fallbacks == 1                                                # "banana" -> fallback

    p = Agent("provisioner_0", chat_fn=fake)
    assert p.decide(np.zeros(8, np.float32)) == 0                          # stay

    print("agent demo ok: menus + numeric conversion + fallback all pass")


if __name__ == "__main__":
    demo()
