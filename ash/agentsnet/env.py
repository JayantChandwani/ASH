from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, cast

import networkx as nx

SCOUT = "scout"
COMMITTER = "committer"
ROLES: tuple[str, ...] = (SCOUT, COMMITTER)


@dataclass
class EnvConfig:
    task: str = "vertex_cover"
    graph_model: str = "ws"
    graph_size: int = 8
    graph_index: int = 0
    seed: int = 42


def load_graph(cfg: EnvConfig) -> nx.Graph:
    from datasets import load_dataset
    from networkx.readwrite import json_graph

    rows = cast(Any, load_dataset("disco-eth/AgentsNet", split="train"))
    where = f"{cfg.graph_model}_{cfg.graph_size}_{cfg.graph_index}"
    for row in rows:
        if row["graph_generator"] == cfg.graph_model and row["num_nodes"] == cfg.graph_size \
                and row["index"] == cfg.graph_index:
            try:
                data = json.loads(row["graph"])["graph"]
            except (KeyError, json.JSONDecodeError) as err:
                raise ValueError(f"malformed graph row: {where}") from err
            return json_graph.node_link_graph(data, edges="links")
    raise ValueError(f"graph not found: {where}")
