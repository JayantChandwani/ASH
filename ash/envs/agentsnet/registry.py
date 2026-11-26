from __future__ import annotations

from collections.abc import Callable

from ash.envs.agentsnet.env import EnvConfig, GraphTaskEnv
from ash.envs.agentsnet.tasks.matching import MatchingEnv
from ash.envs.agentsnet.tasks.vertex_cover import VertexCoverEnv

TaskFactory = Callable[..., GraphTaskEnv]

TASKS: dict[str, TaskFactory] = {
    "vertex_cover": VertexCoverEnv,
    "matching": MatchingEnv,
}


def make_env(cfg: EnvConfig, **kwargs) -> GraphTaskEnv:
    return TASKS[cfg.task](cfg, **kwargs)


def demo():
    from ash.envs.agentsnet.testing import check_task_env, test_graph

    graph = test_graph()
    for name, kind in TASKS.items():
        for split in (True, False):
            env = make_env(EnvConfig(task=name, split=split), rounds=2, local_epochs=2,
                           graph=graph)
            assert type(env) is kind
            check_task_env(env)
            assert env.budget == 4 * (1 if split else len(env.roles) + 1), \
                (name, split, env.budget)
    print(f"agentsnet registry demo ok: {len(TASKS)} task(s) in split and solo: {sorted(TASKS)}")


if __name__ == "__main__":
    demo()
