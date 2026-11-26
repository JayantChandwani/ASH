"""Scoring parity with upstream AgentsNet, answer set by answer set.

We borrow AgentsNet's tasks, so our scorers must give the same number as
upstream's own ``get_score`` on every answer. This lifts upstream's scorer out
of ``~/opt/AgentsNet/LiteralMessagePassing.py`` and compares it with ours on
every answer set of a batch of small graphs, including missing (None) and
out-of-range answers. Where upstream divides by zero (vertex cover with no
coordinator) ours must return 0.0.

Upstream cannot be imported: its module needs langchain and langgraph. Only the
needed functions are lifted, and they need nothing but ``self.graph``.

Matching's answers are node names, so its alphabet is every name plus ``None``
(abstain) plus a Python ``None`` (no answer yet). Including the Python ``None``
is deliberate: upstream compares it against the string ``"None"``, so it falls
into the "named something that is not a neighbour" branch, and ours must agree.

Run from the repo root:  conda run -n qmul python experiments/check_agentsnet_parity.py
Skips when upstream is not on this machine.
"""
import ast
import importlib
import importlib.util
import itertools
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from types import SimpleNamespace

import networkx as nx

UPSTREAM = Path.home() / "opt" / "AgentsNet"
PINNED_COMMIT = "269f576"

TASKS = {
    "vertex_cover": ("VertexCover", ("score_vertex_cover",)),
    "matching": ("Matching", ()),
}


def lifted_source(class_name: str, helpers: tuple[str, ...]) -> str:
    source = (UPSTREAM / "LiteralMessagePassing.py").read_text()
    tree = ast.parse(source)
    nodes = [n for n in tree.body
             if isinstance(n, ast.FunctionDef) and n.name in helpers]
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            nodes += [item for item in node.body
                      if isinstance(item, ast.FunctionDef) and item.name == "get_score"]
    if len(nodes) != len(helpers) + 1:
        raise ValueError(f"expected {helpers} plus {class_name}.get_score upstream")
    return "\n\n".join(textwrap.dedent(ast.get_source_segment(source, n) or "")
                       for n in nodes)


def upstream_scorer(class_name: str, helpers: tuple[str, ...]):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "upstream_scorer.py"
        path.write_text(lifted_source(class_name, helpers))
        spec = importlib.util.spec_from_file_location("upstream_scorer", path)
        if spec is None or spec.loader is None:
            raise ImportError("cannot load the lifted upstream scorer")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.get_score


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


def alphabet(task: str, graph: nx.Graph) -> list:
    if task == "matching":
        return [graph.nodes[n]["name"] for n in graph.nodes] + ["None", None]
    return ["Yes", "No", "Maybe", None]


def main() -> int:
    if not (UPSTREAM / "LiteralMessagePassing.py").exists():
        print(f"skipped: {UPSTREAM} not found")
        return 0
    commit = subprocess.run(["git", "-C", str(UPSTREAM), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    print(f"upstream commit {commit} (pinned {PINNED_COMMIT})"
          + ("" if commit == PINNED_COMMIT else "  <- DIFFERENT, rerun against the pin"))
    print()

    failed = False
    for task, (class_name, helpers) in TASKS.items():
        want_fn = upstream_scorer(class_name, helpers)
        module = importlib.import_module(f"ash.envs.agentsnet.tasks.{task}")
        checked = crashes = mismatches = 0
        examples = []
        for gname, g in small_graphs().items():
            fake = SimpleNamespace(graph=g)
            for answers in itertools.product(alphabet(task, g), repeat=g.number_of_nodes()):
                answers = list(answers)
                checked += 1
                try:
                    want = want_fn(fake, answers)
                except ZeroDivisionError:
                    crashes += 1
                    want = 0.0
                got = module.get_score(g, answers)
                if abs(want - got) > 1e-9:
                    mismatches += 1
                    if len(examples) < 3:
                        examples.append((gname, answers, want, got))
        failed |= mismatches > 0
        print(f"{task:14s} answer sets: {checked:7d}  upstream crashes: {crashes:4d}  "
              f"mismatches: {mismatches}")
        for example in examples:
            print("   e.g. graph, answers, upstream, ours:", example)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
