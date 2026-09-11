"""HeMAC environment adapter.

Maps HeMAC's concrete agent names (observer_0, drone_0, provisioner_0) onto the
env-agnostic :class:`~ash.envs.AgentEnv`, and derives the primary metric
(orders) from episode bookkeeping.

Env-agnosticism rule: nothing outside this module knows about HeMAC.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from hemac import HeMAC_v0

from ash.envs import AgentEnv
from ash.utils.settings import HemacSettings

# HeMAC configures the ROOT logger (via coloredlogs) and logs its full config
# at INFO on every env construction; the adapter quiets its own library
logging.getLogger().setLevel(logging.WARNING)

# Each role's action-space shape differs -> the heterogeneous premise.
# HeMAC names the agents drone_N / observer_N / provisioner_N; in ASH the
# canonical role name is "quadcopter" (HeMAC's own term for that agent type).
ROLE_ACTION_HINTS = {
    "quadcopter": "Box(3,)",
    "observer": "Discrete",
    "provisioner": "Discrete",
}

POI_TEMPLATE = {"speed": 1.0, "dimension": [8, 8], "spawn_mode": "random"}


def env_kwargs_from_settings(env: HemacSettings) -> dict:
    """Translate type-safe env settings into HeMAC's keyword arguments."""
    return dict(
        area_size=tuple(env.area_size),
        max_cycles=env.max_cycles,
        n_observers=env.n_observers,
        n_drones=env.n_drones,
        n_provisioners=env.n_provisioners,
        min_obstacles=env.min_obstacles,
        max_obstacles=env.max_obstacles,
        obstacle_positions=env.obstacle_positions,
        rescuing_targets=env.rescuing_targets,
        drone_config={
            "drones_starting_pos": [list(p) for p in env.drone_starting_pos],
            "drone_max_speed": env.drone_max_speed,
            "drone_max_charge": env.drone_max_charge,
            "discrete_action_space": False,
        },
        poi_config=[dict(POI_TEMPLATE) for _ in range(env.n_targets)],
        render_mode="rgb_array" if env.render else None,
    )


@dataclass
class EpisodeResult:
    """Per-episode outcome: primary metric (orders) + raw reward per role."""

    total_reward: float
    steps: int
    orders: int
    reward_by_role: dict[str, float]


def make_env(env_kwargs: dict, seed: int = 0) -> AgentEnv:
    """Build a HeMAC-backed :class:`AgentEnv`."""
    obstacle_positions = env_kwargs.pop("obstacle_positions", [])
    return _HemacAgentEnv(HeMAC_v0, env_kwargs, seed=seed, obstacle_positions=obstacle_positions)


class _HemacAgentEnv(AgentEnv):
    """AgentEnv with HeMAC fixes: deterministic seeding + fixed obstacles.

    HeMAC seeds its randomizer from OS entropy at construction and the
    pettingzoo wrapper chain drops the ``reset(seed=...)`` kwarg, so identical
    seeds otherwise give different layouts every episode (and across runs).
    Re-seeding the raw env on every reset makes spawns reproducible; when
    ``obstacle_positions`` are configured, they override HeMAC's random
    obstacle generation entirely (specs: ``[x, y]`` or ``[x, y, w, h]`` in
    world coordinates; placement is not road/base-checked — choose wisely).
    """

    def __init__(self, env_fn, env_kwargs: dict, seed: int, obstacle_positions: list):
        super().__init__(env_fn, env_kwargs, seed=seed)
        self._obstacle_positions = obstacle_positions

    def reset(self) -> None:
        raw = self._env
        while not hasattr(raw, "_seed") and hasattr(raw, "env"):  # wrapper chain -> raw env
            raw = raw.env
        # Re-seed EVERY rng holder: HeMAC's reset only re-points its own
        # randomizer; the world and each POI keep the entropy-seeded one they
        # were constructed with, so obstacles/POI spawns stay nondeterministic.
        raw._seed(seed=self._seed)
        raw.env.randomizer = raw.randomizer
        raw.env.world.randomizer = raw.randomizer
        for goal in raw.env.goals:
            goal.randomizer = raw.randomizer
        super().reset()
        if self._obstacle_positions:
            import pygame
            from hemac.helpers.helper import world_ref_to_game_ref

            world = raw.env.world
            world.clear_obstacles()
            for spec in self._obstacle_positions:
                x, y = float(spec[0]), float(spec[1])
                w, h = (float(spec[2]), float(spec[3])) if len(spec) > 2 else (60.0, 60.0)
                rect = pygame.Rect(0, 0, w, h)
                rect.center = world_ref_to_game_ref((x, y), world.area)
                world.obstacles.append(rect)


def summarize(env: AgentEnv, total_reward: float, steps: int, orders: int) -> EpisodeResult:
    """Roll episode numbers into the primary metric (orders delivered/found)."""
    reward_by_role: dict[str, float] = {a.split("_")[0]: 0.0 for a in env.possible_agents}
    return EpisodeResult(
        total_reward=total_reward,
        steps=steps,
        orders=orders,
        reward_by_role=reward_by_role,
    )


# --- semantic interface for LLM agents --------------------------------------
# Named observation fields and named actions per role, so LLM-backed agents can
# reason in words instead of raw number vectors. Builders map parsed args +
# observation to a raw action; the LLM adapter coerces it into the agent's
# action space (clip for Box, modulo for Discrete). HeMAC-specific by design —
# this module is the only place allowed to know the env's semantics.


def _arg(args: list[float], i: int, default: float) -> float:
    return args[i] if len(args) > i else default


ROLE_SEMANTICS = {
    "quadcopter": {
        "display_name": "Quadcopter",
        "purpose": (
            "You are a quadcopter: chase communicated targets and pick them up, "
            "then deliver by passing near the base or the provisioner. Avoid "
            "obstacles and the search-area boundary — a single collision ends "
            "the mission for everyone. Recharge when the battery runs low."
        ),
        "obs_fields": [
            "to_goal_x",  # x offset to the communicated goal (-50..50)
            "to_goal_y",  # y offset to the goal
            "battery",  # charge level 0..1 (0 = cannot move)
            "to_base_x",  # x offset to the charging base (-50..50)
            "to_base_y",
            "clear_right",  # distance to nearest obstacle/edge per direction (75 = clear)
            "clear_up",
            "clear_left",
            "clear_down",
        ],
        "obs_tail": "other_drones_rel_pos",
        "actions": [
            ("fly_toward_goal", "fly at full speed toward the last communicated goal",
             lambda a, o: [o[0], o[1], 0.0]),
            ("fly_to_base", "fly back toward the charging base",
             lambda a, o: [o[3], o[4], 0.0]),
            ("cruise", "fly with your own velocity offsets dx, dy (each -10..10); use to steer around obstacles",
             lambda a, o: [_arg(a, 0, 0.0), _arg(a, 1, 0.0), 0.0]),
            ("charge", "dock at the base to recharge your battery",
             lambda a, o: [0.0, 0.0, 1.0]),
            ("hover", "hold position (zero velocity)",
             lambda a, o: [0.0, 0.0, 0.0]),
        ],
        "fallback": "hover",
    },
    "observer": {
        "display_name": "Observer",
        "purpose": (
            "You are an observer: sweep the search area continuously and "
            "communicate target positions to the quadcopters — they cannot "
            "find targets without you. Stay inside the map at all times."
        ),
        "obs_fields": [
            "goal_seen",  # 1000 = target in view, -1000 = none seen yet
            "goal_x",  # world x of the spotted target (0 until seen)
            "goal_y",
            "heading",  # your heading in radians
            "self_x",
            "self_y",
        ],
        "obs_tail": "padding",
        "actions": [
            ("turn_right", "turn your sensor cone to the right", lambda a, o: 0),
            ("turn_left", "turn your sensor cone to the left", lambda a, o: 1),
            ("go_straight", "keep flying straight ahead", lambda a, o: 2),
        ],
        "fallback": "go_straight",
    },
    "provisioner": {
        "display_name": "Provisioner",
        "purpose": (
            "You are a provisioner: drive the road network and stay near the "
            "quadcopters — they deliver their targets by passing close to you, "
            "and you recharge them when they reach you."
        ),
        "obs_fields": [
            "goal_x",  # communicated goal position
            "goal_y",
            "to_drone_x",  # x offset to the closest drone (-100..100)
            "to_drone_y",
            "can_go_right",  # 1 = that road direction is available
            "can_go_up",
            "can_go_left",
            "can_go_down",
        ],
        "actions": [
            ("stay", "stand still", lambda a, o: 0),
            ("go_right", "drive right along the road", lambda a, o: 1),
            ("go_up", "drive up along the road", lambda a, o: 2),
            ("go_left", "drive left along the road", lambda a, o: 3),
            ("go_down", "drive down along the road", lambda a, o: 4),
        ],
        "fallback": "stay",
    },
}


def semantics_for(agent: str):
    """Return the agent's role semantic interface (or None if unknown)."""
    role = {"drone": "quadcopter"}.get(agent.split("_")[0], agent.split("_")[0])
    return ROLE_SEMANTICS.get(role)


def obs_query(agent: str, obs) -> str:
    """Observation-derived retrieval query: the tokens a KG search should match.

    Named fields give base coverage ("battery", "goal", ...); value-dependent
    qualifiers add the situation-specific concepts ("low_battery" when the
    battery field is low, "obstacle" when clearances shrink). HeMAC-specific by
    design — same rule as everything else in this module.
    """
    role = {"drone": "quadcopter"}.get(agent.split("_")[0], agent.split("_")[0])
    sem = ROLE_SEMANTICS.get(role)
    if not sem:
        return agent
    v = {name: float(val) for name, val in zip(sem["obs_fields"], obs)}
    if role == "quadcopter":
        toks = {"goal", "target", "delivery"}
        if v.get("battery", 1.0) < 0.3:
            toks |= {"low_battery", "charge"}
        if min((v.get(k, 75.0) for k in ("clear_right", "clear_up", "clear_left", "clear_down")),
               default=75.0) < 25.0:
            toks.add("obstacle")
    elif role == "observer":
        toks = {"target", "search", "area"}
        if v.get("goal_seen", -1000.0) > 0:
            toks.add("detected")
    else:  # provisioner
        toks = {"charge", "drone", "battery"}
        if max(abs(v.get("to_drone_x", 100.0)), abs(v.get("to_drone_y", 100.0))) < 30.0:
            toks.add("recharge")
    return " ".join(sorted(toks))
