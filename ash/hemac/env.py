"""Custom HeMAC environment with tweakable positions.

Coordinate convention: all positions are ENU world coords (x=east, y=north),
matching HeMAC's internal ``.x, .y`` attributes.  Conversion to Pygame game
coords happens inside via ``world_ref_to_game_ref``.

POI (target) positions are handled at construction time via HeMAC's native
``poi_config`` with ``spawn_mode="fixed"``.  Everything else is patched onto
the env **after** ``reset()`` (obstacles, agents, base).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Literal

import pygame
from hemac import HeMAC_v0
from hemac.helpers.helper import world_ref_to_game_ref


@dataclass
class HemacConfig:
    area_size: tuple[int, int] = (1000, 1000)
    max_cycles: int = 300
    n_drones: int = 1
    n_observers: int = 1
    n_provisioners: int = 1
    # None = HeMAC random default; list = fixed positions in ENU world coords.
    drone_positions: list[tuple[int, int]] | None = None
    observer_positions: list[tuple[int, int]] | None = None
    # provisioners are road-bound, so their position is a road-node id (1..7)
    provisioner_node_ids: list[int] | None = None
    # (wx, wy, width, height)
    obstacle_positions: list[tuple[int, int, int, int]] | None = None
    # (wx, wy) — passed to HeMAC at construction (native fixed-spawn support)
    poi_positions: list[tuple[int, int]] | None = None
    poi_speed: float | None = None       # None = HeMAC default (12!); SoTA uses 1.0
    poi_spawn_mode: Literal["fixed", "random"] = "fixed"
    n_poi: int | None = None             # count when using random-spawn POIs
    observer_comm_range: int = 150       # HeMAC default; SoTA eval uses 300
    min_obstacles: int = 2
    max_obstacles: int = 3
    rescuing_targets: bool = False       # True = Complex Fleet: carry + retrieve
    drone_max_speed: float | None = None
    drone_max_charge: float | None = None
    # single base position
    base_position: tuple[int, int] | None = None
    render_mode: Literal["rgb_array", "human"] = "human"
    seed: int = 0

    @classmethod
    def from_json(cls, path: str | Path) -> HemacConfig:
        """Load a config from JSON. Missing keys keep dataclass defaults; unknown keys raise."""
        data = json.loads(Path(path).read_text())
        valid = {f.name for f in fields(cls)}
        unknown = set(data) - valid
        if unknown:
            raise ValueError(f"unknown keys in {path}: {sorted(unknown)} (valid: {sorted(valid)})")
        return cls(**data)


def make_env(cfg: HemacConfig):
    """Build HeMAC, reset once, apply all fixed positions, return AEC env."""
    poi_config = None
    n_poi = cfg.n_poi or (len(cfg.poi_positions) if cfg.poi_positions else 0)
    if n_poi:
        poi_config = []
        for i in range(n_poi):
            p: dict = {"spawn_mode": cfg.poi_spawn_mode}
            if cfg.poi_speed is not None:
                p["speed"] = cfg.poi_speed
            if cfg.poi_spawn_mode == "fixed":
                p["starting_pos"] = list(cfg.poi_positions[i])
            poi_config.append(p)

    drone_config = None
    if cfg.drone_max_speed is not None or cfg.drone_max_charge is not None:
        drone_config = {"drones_starting_pos": []}
        if cfg.drone_max_speed is not None:
            drone_config["drone_max_speed"] = cfg.drone_max_speed
        if cfg.drone_max_charge is not None:
            drone_config["drone_max_charge"] = cfg.drone_max_charge

    env = HeMAC_v0.env(
        max_cycles=cfg.max_cycles,
        area_size=cfg.area_size,
        n_drones=cfg.n_drones,
        n_observers=cfg.n_observers,
        n_provisioners=cfg.n_provisioners,
        poi_config=poi_config,
        observer_comm_range=cfg.observer_comm_range,
        min_obstacles=cfg.min_obstacles,
        max_obstacles=cfg.max_obstacles,
        rescuing_targets=cfg.rescuing_targets,
        drone_config=drone_config,
        render_mode=cfg.render_mode,
    )
    env.reset(seed=cfg.seed)
    apply_positions(env, cfg)
    return env


def apply_positions(env, cfg: HemacConfig):
    """Patch an already-reset env with fixed positions.

    Safe to call after any ``env.reset()`` (re-applies on repeated resets).
    """
    inner = env.unwrapped.env          # the HeMAC instance inside RawEnv
    area = inner.area                  # pygame.Rect(0, 0, s_width, s_height)

    # --- obstacles ----------------------------------------------------------
    if cfg.obstacle_positions is not None:
        inner.world.clear_obstacles()
        for ox, oy, w, h in cfg.obstacle_positions:
            rect = pygame.Rect(0, 0, w, h)
            rect.center = tuple(world_ref_to_game_ref([ox, oy], area))
            inner.world.obstacles.append(rect)

    # --- base ---------------------------------------------------------------
    if cfg.base_position is not None:
        inner.world.base.center = tuple(world_ref_to_game_ref(list(cfg.base_position), area))

    # --- agents: drone / observer (free 2D positions) ------------------------
    for agent, name in zip(inner.agents_list, inner.agents):
        if "provisioner" in name:
            continue
        positions = cfg.drone_positions if "drone" in name else cfg.observer_positions
        if positions is None:
            continue

        idx = int(name.split("_")[-1])
        if idx >= len(positions):
            continue

        wx, wy = positions[idx]
        agent.x = wx
        agent.y = wy
        agent.rect.center = world_ref_to_game_ref([wx, wy], area)
        agent.sensor.update_poly_points(
            (agent.rect.centerx, agent.rect.centery),
            agent.orientation, agent.altitude)

    # --- provisioners (road-bound: placed by road-node id) -------------------
    if cfg.provisioner_node_ids is not None:
        nodes = inner.world.roads["nodes"]
        for agent, name in zip(inner.agents_list, inner.agents):
            if "provisioner" not in name:
                continue
            idx = int(name.split("_")[-1])
            if idx >= len(cfg.provisioner_node_ids):
                continue
            node_id = cfg.provisioner_node_ids[idx]
            if node_id not in nodes:
                raise ValueError(
                    f"provisioner_node_ids[{idx}]={node_id}: not a road node (valid: {sorted(nodes)})")
            wx, wy = nodes[node_id]
            agent.x, agent.y = wx, wy
            agent.last_node = node_id
            agent.current_edge = None     # at an intersection; edge picked on first move
            agent.rect.center = world_ref_to_game_ref([wx, wy], area)
            inner.world.provisioners[agent.id] = (agent.x, agent.y)
            agent.sensor.update_poly_points(
                (agent.rect.centerx, agent.rect.centery),
                agent.orientation, agent.altitude)


def test_hemac(cfg: HemacConfig):
    def gentle_policy(agent) -> object:
        """Hardcoded minimal-activity policy: drone hovers, observer circles in place,
        provisioner stays put."""
        if "drone" in agent:
            return [0.0, 0.0, 0.0]      # no thrust, no recharge -> hover
        if "observer" in agent:
            return 0                    # turn right every step -> tight orbit, never exits area
        return 0                        # provisioner: stay

    env = make_env(cfg)

    steps = 0
    for agent in env.agent_iter():
        if steps >= cfg.max_cycles * (cfg.n_observers + cfg.n_drones + cfg.n_provisioners):
            break
        observation, reward, termination, truncation, info = env.last()
        if termination or truncation:
            action = None
        else:
            # this is where you would insert your policy
            action = gentle_policy(agent)
        env.step(action)
        steps += 1
    env.close()


if __name__ == "__main__":
    cfg = HemacConfig.from_json(Path(__file__).parent.parent / "configs" / "hemac" / "default.json")
    test_hemac(cfg)
