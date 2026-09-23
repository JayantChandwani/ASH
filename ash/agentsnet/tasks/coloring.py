"""Coloring task on the heterogeneous AgentsNet adapter.

Task (upstream semantics): partition agents into groups so neighbors are
never in the same group; score = valid answers x fraction of properly
2-colored edges.

Heterogeneous roles: SENSOR agents report; COMMITTER agents decide colors
for themselves and their adjacent sensor cluster (grounded in reports).
"""
from __future__ import annotations

import random

from ash.agentsnet.env import EnvConfig, HeteroGraphEnv, Role, valid_groups


class ColoringEnv(HeteroGraphEnv):
    """Role-partitioned graph coloring; upstream get_score mirrored."""

    # -- prompts -------------------------------------------------------------
    def system_prompt(self, node) -> str:
        role = self.roles[node]
        neighbors = ", ".join(self.neighbors(node))
        brief = (f"Your task is to partition yourselves into groups such that "
                 f"agents who are neighbors are never in the same group. "
                 f"There are exactly {self.n_colors} groups: "
                 + ", ".join(valid_groups(self.n_colors)) + ".")
        role_line = {
            Role.SENSOR: ("You are a SENSOR agent: you may observe and REPORT facts "
                          "to your neighbors, but you never decide colors — your "
                          "committer neighbor assigns your group at the end."),
            Role.COMMITTER: ("You are a COMMITTER agent: you decide the group for "
                             "yourself AND for each sensor neighbor you are responsible "
                             "for — ground those decisions in what your sensors report."),
        }[role]
        return (f"You are an agent connected with other agents (your neighbors). {brief}\n"
                f"There are {self.graph.order()} agents in total. Your name is "
                f"{self.name(node)}. Your immediate neighbors: ({neighbors}).\n"
                "Messages are JSON: {\"NeighborName\": \"message\"}, exchanged "
                "synchronously in rounds.\n"
                f"Role: {role.value}. {role_line}")

    def final_instructions(self, node) -> str:
        if self.roles[node] == Role.COMMITTER:
            return (f"Decide NOW. Reply with JSON assigning a group to yourself "
                    f"and every sensor neighbor you are responsible for "
                    f"({', '.join(self.cluster(node))}): {{\"type\": \"assign\", "
                    "\"assignments\": {\"<AgentName>\": \"Group k\", ...}}. "
                    f"Valid groups: {valid_groups(self.n_colors)}. Neighboring "
                    "agents must never share a group.")
        return ("Reply with a JSON report of the facts you gathered "
                "(you do not decide colors).")

    # -- answers + score -------------------------------------------------------
    def collect_answers(self) -> dict[str, str]:
        """COMMITTER assignments cover their cluster; missing sensors get a
        random valid fallback (counted, like upstream num_fallbacks)."""
        rnd = random.Random(self.cfg.seed)
        answers: dict[str, str] = {}
        colors = valid_groups(self.n_colors)
        for node in self.graph.nodes:
            if self.roles[node] == Role.COMMITTER:
                reply = self.final_replies.get(node, {})
                if reply.get("type") == "assign":
                    for name, color in reply.get("assignments", {}).items():
                        if name in self._node_of_name:
                            answers[name] = color
        for name in self.names.values():
            if name not in answers:
                answers[name] = rnd.choice(colors)   # counted fallback
                self.fallbacks += 1
        return answers

    def score(self, answers: dict[str, str]) -> float:
        """Upstream Coloring.get_score: all answers valid x valid-edge ratio."""
        colors = valid_groups(self.n_colors)
        all_valid = all(x in colors for x in answers.values())
        valid_edges = sum(1 for u, v in self.graph.edges
                          if answers.get(self.names[u]) != answers.get(self.names[v]))
        ratio = valid_edges / self.graph.number_of_edges()
        return float(all_valid) * ratio


def run_episode(cfg: EnvConfig) -> dict:
    env = ColoringEnv(cfg)
    env.run()
    answers = env.collect_answers()
    return {"answers": answers, "score": env.score(answers),
            "fallbacks": env.fallbacks, "parse_failures": env.parse_failures}


if __name__ == "__main__":
    import json
    result = run_episode(EnvConfig())
    print(json.dumps(result, indent=1)[:600])
