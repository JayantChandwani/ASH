from __future__ import annotations

from collections.abc import Callable

from ash.agentsnet.env import EnvConfig
from ash.agentsnet.tasks.vertex_cover import VertexCoverEnv
from ash.env import Env

TaskFactory = Callable[..., Env]

TASKS: dict[str, TaskFactory] = {
    "vertex_cover": VertexCoverEnv,
}


def make_env(cfg: EnvConfig, **kwargs) -> Env:
    return TASKS[cfg.task](cfg, **kwargs)


def demo():
    from ash.agentsnet.testing import check_task_env, test_graph

    graph = test_graph()
    env = make_env(EnvConfig(task="vertex_cover"), rounds=2, local_epochs=2, graph=graph)
    assert type(env) is VertexCoverEnv
    check_task_env(env)
    print(f"agentsnet registry demo ok: {len(TASKS)} task(s): {sorted(TASKS)}")


if __name__ == "__main__":
    demo()
