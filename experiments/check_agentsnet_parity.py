"""Scoring parity with upstream AgentsNet, answer set by answer set.

We borrow AgentsNet's tasks, so our scorers must give the same number as
upstream's own ``get_score`` on every answer. This pulls each upstream scorer
out of ``~/opt/AgentsNet/LiteralMessagePassing.py`` and compares it with ours
on every answer set of a batch of small graphs, including missing (None) and
out-of-range answers. Where upstream divides by zero (vertex cover with no
coordinator) ours must return 0.0.

Run from the repo root:  conda run -n qmul python experiments/check_agentsnet_parity.py
Skips when upstream is not on this machine.
"""
import ast
import itertools
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import networkx as nx

from ash.agentsnet.tasks import coloring, consensus, leader_election, matching, vertex_cover

UPSTREAM = Path.home() / "opt" / "AgentsNet"
PINNED_COMMIT = "269f576"


def upstream_scorers() -> dict:
    """Upstream ``get_score`` per class name, lifted out of the source."""
    tree = ast.parse((UPSTREAM / "LiteralMessagePassing.py").read_text())
    shared: dict = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "score_vertex_cover":
            exec(compile(ast.Module([node], []), "upstream", "exec"), shared)
    scorers = {}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        for item in node.body:
            if isinstance(item, ast.FunctionDef) and item.name == "get_score":
                namespace = dict(shared)
                exec(compile(ast.Module([item], []), "upstream", "exec"), namespace)
                scorers[node.name] = namespace["get_score"]
    return scorers


def small_graphs() -> dict[str, nx.Graph]:
    iso = nx.Graph()
    iso.add_nodes_from(range(4))
    iso.add_edges_from([(0, 1), (1, 2)])
    graphs = {"path4": nx.path_graph(4), "path5": nx.path_graph(5),
              "cycle5": nx.cycle_graph(5), "star5": nx.star_graph(4),
              "triangle": nx.complete_graph(3), "K4": nx.complete_graph(4),
              "paw": nx.Graph([(0, 1), (1, 2), (0, 2), (2, 3)]), "isolated": iso}
    for g in graphs.values():
        nx.set_node_attributes(g, dict(zip(g.nodes, "ABCDE", strict=False)), "name")
    return graphs


def alphabet(task: str, g: nx.Graph) -> list:
    names = [g.nodes[n]["name"] for n in g.nodes]
    return {"vertex_cover": ["Yes", "No", "Maybe", None],
            "consensus": ["0", "1", "2", None],
            "leader_election": ["Yes", "No", "Maybe", None],
            "coloring": [*coloring.valid_groups(coloring.n_colors(g)), "Group 9", None],
            "matching": [*names, "None", "Zed", None]}[task]


def ours(task: str, g: nx.Graph, answers: list) -> float:
    if task == "coloring":
        return coloring.get_score(g, answers, coloring.valid_groups(coloring.n_colors(g)))
    module = {"vertex_cover": vertex_cover, "consensus": consensus,
              "leader_election": leader_election, "matching": matching}[task]
    return module.get_score(g, answers)


CLASS_OF = {"vertex_cover": "VertexCover", "consensus": "Consensus",
            "leader_election": "LeaderElection", "coloring": "Coloring",
            "matching": "Matching"}


def main() -> int:
    if not (UPSTREAM / "LiteralMessagePassing.py").exists():
        print(f"skipped: {UPSTREAM} not found")
        return 0
    commit = subprocess.run(["git", "-C", str(UPSTREAM), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    print(f"upstream commit {commit} (pinned {PINNED_COMMIT})"
          + ("" if commit == PINNED_COMMIT else "  <- DIFFERENT, rerun against the pin"))

    scorers = upstream_scorers()
    failed = False
    for task, cls in CLASS_OF.items():
        checked = crashes = mismatches = 0
        examples = []
        for gname, g in small_graphs().items():
            fake = SimpleNamespace(
                graph=g, colors=coloring.valid_groups(coloring.n_colors(g)))
            for answers in itertools.product(alphabet(task, g), repeat=g.number_of_nodes()):
                answers = list(answers)
                checked += 1
                try:
                    want = scorers[cls](fake, answers)
                except ZeroDivisionError:
                    crashes += 1
                    want = 0.0
                got = ours(task, g, answers)
                if abs(want - got) > 1e-9:
                    mismatches += 1
                    if len(examples) < 3:
                        examples.append((gname, answers, want, got))
        failed |= mismatches > 0
        print(f"{task:16s} answer sets: {checked:6d}  upstream crashes: {crashes:3d}  "
              f"mismatches: {mismatches}")
        for example in examples:
            print("   e.g. graph, answers, upstream, ours:", example)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
