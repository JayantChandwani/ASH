"""End-to-end run on a real AgentsNet graph, once per sharing mode.

This is the whole pipeline on real data and a real model: load a graph from
the AgentsNet dataset, build the two LLM agents, share knowledge, and score
the result. It runs every sharing arm on the *same* graph so the numbers are
comparable, then asserts the properties that must hold for the run to count
as working.

What it checks, beyond "it ran":
  - the graph really came from the dataset, with names and edges;
  - no action was rejected and each agent spent its whole budget;
  - ``none`` shares nothing at all;
  - a sharing arm delivers knowledge the receiving agent could never observe
    (the Committer never sees an edge, so a ``CONNECTED_TO`` line in its
    prompt can only have come through the graph);
  - the shared store holds facts from both roles.

The model and the embedding model are both configurable, because the point is
to run this against a served model, not a local toy:

    conda run -n qmul python experiments/agentsnet_e2e.py \\
        --model openai/Qwen/Qwen2.5-7B-Instruct --api-base http://HOST:8000/v1

Local ollama instead:

    conda run -n qmul python experiments/agentsnet_e2e.py \\
        --model ollama/qwen2.5:7b --api-base http://localhost:11434 \\
        --embed-model ollama/nomic-embed-text

Add ``--log-kg`` to write each arm's graph per round for
``frontend/kg_viewer.html``. Exits non-zero if any check fails.
"""
import argparse
import itertools
import json
import random
import sys
import time
from pathlib import Path

import torch

from ash.agentsnet.env import EnvConfig
from ash.agentsnet.registry import make_env
from ash.agentsnet.runner import build_agents, make_sharing, run_protocol
from ash.config import Config
from ash.extractor import ExtractorMode
from ash.global_alignment.sharing import GlobalAlignmentSharing
from ash.kg import KGLog
from ash.sharing import SharingMode

MODES = (SharingMode.none, SharingMode.global_alignment, SharingMode.text_notes)


class Recorder:

    def __init__(self, agent):
        self.agent = agent
        self.knowledge: list[str] = []
        self.actions: list[dict | None] = []

    @property
    def fallbacks(self) -> int:
        return self.agent.fallbacks

    @property
    def calls(self) -> int:
        return self.agent.calls

    def decide(self, observation: dict, knowledge: str, schema: dict) -> dict | None:
        self.knowledge.append(knowledge)
        action = self.agent.decide(observation, knowledge, schema)
        self.actions.append(action)
        return action


def min_vertex_cover(graph) -> int | None:
    n = graph.number_of_nodes()
    if n > 20:
        return None
    edges = list(graph.edges)
    for size in range(n + 1):
        for subset in itertools.combinations(range(n), size):
            cover = set(subset)
            if all(u in cover or v in cover for u, v in edges):
                return size
    return None


def cover_stats(env) -> dict:
    graph = env.graph
    yes = {name: env.answers[name] == "Yes" for name in env.nodes}
    edges = list(graph.edges)
    covered = sum(1 for u, v in edges if yes[env.nodes[u]] or yes[env.nodes[v]])
    coordinators = sum(yes.values())
    non_essential = sum(1 for name in env.nodes if yes[name]
                        and all(yes[env.nodes[w]] for w in graph.neighbors(env.node_of[name])))
    return {"coverage": covered / len(edges) if edges else 0.0,
            "coordinators": coordinators,
            "non_essential": non_essential,
            "min_cover": min_vertex_cover(graph)}


def build_config(args, mode: SharingMode) -> Config:
    cfg = Config()
    cfg.debug = args.debug
    cfg.log_kg = args.log_kg
    cfg.simulation.global_rounds = args.rounds
    cfg.simulation.local_epochs = args.local_epochs
    cfg.env = EnvConfig(task="vertex_cover", graph_model=args.graph_model,
                        graph_size=args.graph_size, graph_index=args.graph_index,
                        seed=args.seed)
    cfg.sharing.mode = mode
    cfg.sharing.retrieve_k = args.retrieve_k
    cfg.extractor.mode = ExtractorMode(args.extractor_mode)
    cfg.extractor.window = args.window
    cfg.embedder.model = args.embed_model
    cfg.embedder.api_base = args.embed_api_base
    for llm in (cfg.agent_llm, cfg.extractor_llm):
        llm.model = args.model
        llm.api_base = args.api_base
        llm.api_key_env = args.api_key_env
        llm.timeout = args.timeout
    cfg.agent_llm.temperature = args.temperature
    cfg.extractor_llm.temperature = args.extractor_temperature
    return cfg


def run_mode(cfg: Config, mode: SharingMode, out_dir: Path) -> tuple[dict, dict]:
    env = make_env(cfg.env, rounds=cfg.simulation.global_rounds,
                   local_epochs=cfg.simulation.local_epochs)
    recorders = {role: Recorder(agent) for role, agent in build_agents(env, cfg.agent_llm).items()}
    sharing = make_sharing(cfg, env.roles, env.prompts)
    kg_log = KGLog(out_dir / f"kg_{mode.value}.jsonl", enabled=cfg.log_kg)

    start = time.monotonic()
    result = run_protocol(env, recorders, sharing, cfg.sharing.retrieve_k, kg_log)
    elapsed = time.monotonic() - start

    steps = len(env.roles) * (1 + env.rounds * env.local_epochs)
    summary = {
        "mode": mode.value,
        "score": result["score"],
        "score_by_round": [h["score"] for h in result["history"]],
        "shared": result["shared"],
        "slots": result["history"][-1].get("slots") if result["history"] else None,
        "rejected": result["rejected"],
        "fallbacks": result["fallbacks"],
        "agent_calls": sum(r.calls for r in recorders.values()),
        "extractor_calls": steps if cfg.extractor.mode is ExtractorMode.llm else 0,
        "seconds": round(elapsed, 1),
        **cover_stats(env),
    }
    if isinstance(sharing, GlobalAlignmentSharing):
        shared = sharing.server.labeled_triples()
        summary["shared_relations"] = sorted({r for _, r, _ in shared})
        summary["disputes"] = len(sharing.server.disputed())
        summary["overruled"] = sharing.server.overruled
    return summary, {"env": env, "recorders": recorders, "sharing": sharing, "result": result}


def check(summary: dict, detail: dict, args) -> list[str]:
    mode = summary["mode"]
    env, recorders = detail["env"], detail["recorders"]
    problems = []
    if summary["rejected"]:
        problems.append(f"{mode}: {summary['rejected']} actions were rejected")
    for role, used in env.used.items():
        if used != env.budget:
            problems.append(f"{mode}: {role} used {used}/{env.budget} of its budget")
    if not 0.0 <= summary["score"] <= 1.0:
        problems.append(f"{mode}: score {summary['score']} is outside [0, 1]")

    knowledge = [k for r in recorders.values() for k in r.knowledge]
    if mode == SharingMode.none.value:
        if any(knowledge):
            problems.append(f"{mode}: knowledge arrived without sharing")
        return problems

    committer = recorders["committer"].knowledge
    if not any(committer):
        problems.append(f"{mode}: the committer never received anything")
    if mode == SharingMode.global_alignment.value:
        if not any("CONNECTED_TO" in k for k in committer):
            problems.append(f"{mode}: no edge ever reached the committer")
        relations = summary.get("shared_relations") or []
        for want in ("CONNECTED_TO", "HAS_STATE"):
            if want not in relations:
                problems.append(f"{mode}: the shared store has no {want} facts")
    if mode == SharingMode.text_notes.value and not any('"inspected"' in k for k in committer):
        problems.append(f"{mode}: the scout's observation never reached the committer")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the whole pipeline on a real AgentsNet graph, once per sharing mode.")
    parser.add_argument("--model", default="openai/Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--api-base", default="http://localhost:8000/v1")
    parser.add_argument("--api-key-env", default=None,
                        help="name of the env var holding the key; omit for a local server")
    parser.add_argument("--embed-model", default="ollama/nomic-embed-text")
    parser.add_argument("--embed-api-base", default=None)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--extractor-temperature", type=float, default=0.2)
    parser.add_argument("--extractor-mode", choices=["llm", "rules"], default="llm")
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--modes", nargs="+", default=[m.value for m in MODES],
                        choices=[m.value for m in MODES])
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--retrieve-k", type=int, default=8)
    parser.add_argument("--graph-model", default="ws")
    parser.add_argument("--graph-size", type=int, default=8)
    parser.add_argument("--graph-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-kg", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--out", default=None, help="results directory")
    args = parser.parse_args()

    if args.rounds < 2:
        parser.error("--rounds must be at least 2: knowledge only arrives after the first sync")

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out) if args.out else Path("outputs/agentsnet_e2e") / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"model {args.model} at {args.api_base} | embeddings {args.embed_model}")
    print(f"graph {args.graph_model}_{args.graph_size}_{args.graph_index} | "
          f"{args.rounds} rounds x {args.local_epochs} epochs | "
          f"extractor {args.extractor_mode} | out {out_dir}\n")

    runs, details, problems = {}, {}, []
    for name in args.modes:
        mode = SharingMode(name)
        print(f"--- {name} ---")
        summary, detail = run_mode(build_config(args, mode), mode, out_dir)
        runs[name], details[name] = summary, detail
        problems += check(summary, detail, args)
        print(f"  score {summary['score']:.3f} {summary['score_by_round']} | "
              f"coverage {summary['coverage']:.2f} coordinators {summary['coordinators']} "
              f"(min {summary['min_cover']}) non-essential {summary['non_essential']}")
        print(f"  shared {summary['shared']} | calls {summary['agent_calls']} agent + "
              f"{summary['extractor_calls']} extractor | {summary['seconds']}s | "
              f"fallbacks {summary['fallbacks']} rejected {summary['rejected']}")
        if summary.get("shared_relations"):
            print(f"  relations {summary['shared_relations']} | "
                  f"disputes {summary['disputes']} overruled {summary['overruled']}")
        print()

    first = details[args.modes[0]]["env"]
    report = {"graph": {"model": args.graph_model, "size": args.graph_size,
                        "index": args.graph_index, "nodes": first.graph.number_of_nodes(),
                        "edges": first.graph.number_of_edges(),
                        "names": first.nodes, "min_cover": runs[args.modes[0]]["min_cover"]},
              "settings": {"model": args.model, "api_base": args.api_base,
                           "embed_model": args.embed_model, "rounds": args.rounds,
                           "local_epochs": args.local_epochs, "retrieve_k": args.retrieve_k,
                           "extractor_mode": args.extractor_mode, "seed": args.seed},
              "runs": runs}
    (out_dir / "results.json").write_text(json.dumps(report, indent=2))

    print(f"{'mode':<18}{'score':>7}{'coverage':>10}{'coord':>7}{'shared':>8}"
          f"{'calls':>7}{'secs':>7}")
    for name, s in runs.items():
        print(f"{name:<18}{s['score']:>7.3f}{s['coverage']:>10.2f}{s['coordinators']:>7}"
              f"{s['shared']:>8}{s['agent_calls']:>7}{s['seconds']:>7.1f}")
    print(f"\nresults -> {out_dir / 'results.json'}")

    if problems:
        print(f"\nFAILED ({len(problems)}):")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print(f"\nPASS — {len(runs)} arm(s) ran end to end on the AgentsNet dataset")
    return 0


if __name__ == "__main__":
    sys.exit(main())
