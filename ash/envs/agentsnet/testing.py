from __future__ import annotations

import json

import networkx as nx

from ash.envs.agentsnet.env import EnvConfig, load_graph
from ash.env import Env


def test_graph() -> nx.Graph:
    return load_graph(EnvConfig())


def check_task_env(env: Env) -> None:
    assert env.rounds >= 1 and env.local_epochs >= 1
    assert set(env.prompts) == set(env.roles), (env.prompts, env.roles)
    assert set(env.used) == set(env.roles), (env.used, env.roles)
    assert env.rejected == 0
    assert 0.0 <= env.score() <= 1.0
    for role in env.roles:
        json.dumps(env.observe(role))
        schema = env.action_schema(role)
        assert isinstance(schema, dict), schema
        assert schema.get("type") == "object" or "anyOf" in schema, schema
