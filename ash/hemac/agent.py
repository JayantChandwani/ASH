"""LLM agents for HeMAC: role-bound action menu + mission brief + LLM decision.

One ``Agent`` per env agent. The LLM picks a *semantic* action ("fly_toward_goal");
the agent layer translates it to the role's numeric action (e.g. a thrust vector
computed from the drone's own observation). On LLM failure: fallback policy.

Typed output: every decision call sends a per-role JSON schema (action enum =
the role's menu) so the backend constrains decoding — invalid actions are
impossible, not merely unlikely. Serving backend (ollama/vllm) comes from the
global config via ``ash.llm_providers``.
"""
from __future__ import annotations

import json

from ash.hemac.extractor import fields
from ash.llm_providers import chat as provider_chat, load_config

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
    "observer": "Sweep for moving targets; turn before the map edge. "
                "On a detection, fly near a building — your report only reaches the drones there.",
    "drone": "Chase the reported target direction; touch it to pick up (one at a time), "
             "then fly back to the base to deliver. No fresh report -> patrol mid-map, don't crowd "
             "the other drone. Keep clearance from obstacles; hitting one ends the episode. "
             "Battery below 40% -> recharge at the base or near the provisioner.",
    "provisioner": "Stay on roads. Drones recharge and deliver near you — "
                   "hold on the road closest to where drones fly, usually between base and centre. "
                   "Reported target positions are stale; do not chase them.",
}
TEAM = "Targets move and respawn; reported positions may be stale."


def describe(role: str, f: dict, info: dict | None = None) -> str:
    """Labeled obs fields -> short English situation report for the LLM.

    Decision-first and honest: clipped/missing offsets are reported as stale
    or unknown, obstacle clearances as numbers, pickup events as instructions.
    """
    if role == "observer":
        seen = (f"TARGET at ({f['target_x']:.0f}, {f['target_y']:.0f})."
                if f["target_detected"] else "No target in view.")
        x, y = f["self_x"], f["self_y"]
        edge = (x < 50 or x > 450 or y < 50 or y > 450)
        warn = " Map edge close — turn." if edge else ""
        return f"{seen} Pos ({x:.0f},{y:.0f}).{warn}"
    if role == "drone":
        gx, gy = f["goal_dx"], f["goal_dy"]
        if abs(gx) + abs(gy) < 2:
            target = "No target report."
        else:
            ew = f"{abs(gx):.0f}E" if gx > 0 else f"{abs(gx):.0f}W" if gx < 0 else ""
            ns = f"{abs(gy):.0f}N" if gy > 0 else f"{abs(gy):.0f}S" if gy < 0 else ""
            rough = " (rough, may be stale)" if (abs(gx) >= 50 or abs(gy) >= 50) else ""
            target = f"Target ~{', '.join(z for z in (ew, ns) if z) or 'here'}{rough}."
        bx, by = f["base_dx"], f["base_dy"]
        ew = f"{abs(bx):.0f}E" if bx > 0 else f"{abs(bx):.0f}W" if bx < 0 else ""
        ns = f"{abs(by):.0f}N" if by > 0 else f"{abs(by):.0f}S" if by < 0 else ""
        base = f"Base {', '.join(z for z in (ew, ns) if z) or 'here'}."
        near = sorted(((d, v) for d, v in f["obstacles"].items()), key=lambda kv: kv[1])
        obstacles = "Obstacles: " + (", ".join(f"{d} {v:.0f}" for d, v in near[:2] if v < 60)
                                     or "clear") + "."
        carrying = " Just picked up a target — RETURN TO BASE." if (info or {}).get("success") else ""
        return (f"Bat {f['charge_frac']:.0%}. {target}{carrying} "
                f"{base} {obstacles}")
    # provisioner
    return (f"Drone {f['drone_dx']:+.0f},{f['drone_dy']:+.0f} rel. "
            f"Reported target ({f['target_x']:.0f},{f['target_y']:.0f}) (stale). "
            f"Open roads: {', '.join(f['open_directions']) or 'none'}.")


def action_schema(menu) -> dict:
    """Per-role decision schema: `action` is enum-constrained to the menu.

    Action-only (no reasoning field): the reply is ~10 tokens, so decisions
    are fast; the strategy lives in the system prompt.
    """
    return {"type": "object",
            "properties": {"action": {"type": "string", "enum": list(menu)}},
            "required": ["action"]}


class Agent:
    """One LLM-driven agent in the HeMAC world."""

    def __init__(self, name: str, model: str | None = None, chat_fn=provider_chat,
                 temperature: float = 0.6, typed: bool = True):
        self.name = name
        self.role = name.split("_")[0]     # observer / drone / provisioner
        self.model = model or load_config()["model"]
        self.chat_fn = chat_fn
        self.temperature = temperature
        self.typed = typed
        # typed=False: no schema -> free-text replies parsed heuristically
        self.schema = action_schema(MENUS[self.role]) if typed else None
        self.menu = MENUS[self.role]
        self.fallbacks = 0                 # count of decisions the LLM failed to make
        self.system = (
            f"You are {name}, the {self.role} in a warehouse search-and-rescue team. {ROLE_PURPOSE[self.role]}\n"
            f"{TEAM}\n\nYour action menu (reply with EXACTLY one of these names, nothing else):\n"
            + "\n".join(f"- {a}" for a in self.menu))

    def step_menu(self, f: dict) -> list:
        """Per-decision action menu: only actions that make sense right now.

        drone: 'fly_toward_goal' offered only when a real target offset exists
        (exactly zero means no target was ever communicated). provisioner:
        only directions the road network currently allows (HeMAC ignores
        closed directions, but asking for them wastes the decision).
        Collision guard: a thrust direction that would reduce an obstacle
        clearance below ~30 px (3 steps of travel) is excluded outright.
        """
        if self.role == "drone":
            menu = ["hover", "charge"]
            if not self._into_tight(f["goal_dx"], f["goal_dy"], f) \
                    and abs(f["goal_dx"]) + abs(f["goal_dy"]) >= 10:
                menu.append("fly_toward_goal")
            if not self._into_tight(f["base_dx"], f["base_dy"], f):
                menu.append("fly_to_base")
            return menu or ["hover"]
        if self.role == "provisioner":
            return ["stay"] + [f"go_{d}" for d in f["open_directions"]]
        x, y = f["self_x"], f["self_y"]
        if x < 60 or x > 440 or y < 60 or y > 440:      # near edge: must turn
            return ["turn_right", "turn_left"]
        return list(self.menu)

    def _into_tight(self, dx: float, dy: float, f: dict) -> bool:
        """True if moving along (dx, dy) would enter a tight quadrant."""
        o = f["obstacles"]
        if dx > 1 and o["right"] < 30: return True
        if dx < -1 and o["left"] < 30: return True
        if dy > 1 and o["up"] < 30: return True
        if dy < -1 and o["down"] < 30: return True
        return False

    def decide(self, obs, knowledge: str | None = None,
               info: dict | None = None) -> object:
        """Observation (+ optional recalled knowledge) -> numeric action."""
        f = fields(self.role, obs)
        situation = describe(self.role, f, info)
        if knowledge:
            situation += f"\n\nWhat the team knows that may help:\n{knowledge}"
        menu = self.step_menu(f)
        system = (
            f"You are {self.name}, the {self.role}. {ROLE_PURPOSE[self.role]} {TEAM}\n"
            f"Choose exactly one action: {', '.join(menu)}.")
        schema = action_schema(menu) if self.typed else None
        try:
            reply = self.chat_fn(self.model, [
                {"role": "system", "content": system},
                {"role": "user", "content": situation}], self.temperature,
                schema)
            try:
                act = json.loads(reply).get("action")     # typed path
            except Exception:
                flat = reply.lower().replace("_", " ")    # free-text path
                act = next((a for a in menu if a.replace("_", " ") in flat), None)
            if act not in menu:
                act = None
        except Exception:
            act = None
        if act is None:                    # LLM down / unparseable -> safe fallback
            self.fallbacks += 1
            act = FALLBACK[self.role]
            if act not in menu:            # fallback must be legal this step
                act = menu[0]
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

    scripted = iter(['{"action": "fly_toward_goal", "reason": "target is near"}',
                     "charge", "GO STRAIGHT please", "banana", "stay"])
    fake = lambda model, messages, temperature=0.6, schema=None: next(scripted)

    a = Agent("drone_0", chat_fn=fake)
    assert a.schema["properties"]["action"]["enum"] == MENUS["drone"]     # typed schema per role
    obs = np.array([10, 20, 0.5, -5, 5, 3, 200, 3, 3, 0, 0], np.float32)
    v = a.decide(obs)
    assert isinstance(v, list) and len(v) == 3 and v[2] == 0.0, v          # JSON reply -> fly_toward_goal
    v2 = a.decide(obs)
    assert v2 == [0.0, 0.0, 1.0], v2                                       # free-text reply -> charge

    o = Agent("observer_0", chat_fn=fake)
    mid = np.array([0, 0, 0, 90, 250, 250, 0, 0, 0, 0, 0], np.float32)
    assert o.decide(mid) == 2, "go_straight -> 2"
    o.decide(mid)
    assert o.fallbacks == 1                                                # "banana" -> fallback

    p = Agent("provisioner_0", chat_fn=fake)
    assert p.decide(np.zeros(8, np.float32)) == 0                          # stay

    print("agent demo ok: menus + numeric conversion + fallback all pass")


if __name__ == "__main__":
    demo()
