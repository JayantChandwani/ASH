"""Paired experiment on AgentsNet vertex cover: every arm on the same graphs and seeds.

Settings come from ash/configs/config.yaml (the ``experiment`` section picks the
arms and the graph grid); override anything on the command line:

    conda run -n qmul python experiments/agentsnet_experiment.py \\
        experiment.graph_sizes=[8,16] experiment.seeds=[0,1,2]

An arm is ``<sharing mode>`` or ``<sharing mode>:<option>``, for example
``none``, ``text_notes`` (llm notes), ``text_notes:raw`` (environment text),
``facts_text:llm`` (arm C), ``facts_newest:llm`` (arm D), ``global_alignment:llm``,
``global_alignment:llm:plain`` (property types off) and ``rag_baseline:standard``.

Every finished run is appended to ``runs.jsonl`` in the output directory, so a
stopped experiment resumes by pointing ``experiment.out_dir`` at it. Growing the
grid (more seeds, sizes, arms) is allowed on resume; changing any other setting
is refused, because the old runs would no longer be comparable.
``experiment.summarize_only=true`` rewrites ``summary.json`` without running.
"""
import json
import logging
import random
import sys
import time
import traceback
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import hydra
import numpy as np
import torch
from hydra.core.config_store import ConfigStore
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from ash.agentsnet.env import COMMITTER, SCOUT, SOLO, GraphTaskEnv, load_graph
from ash.agentsnet.runner import build_agents, make_sharing, run_protocol
from ash.config import Config
from ash.envs import make_env
from ash.extractor import ExtractorMode
from ash.global_alignment.sharing import GlobalAlignmentSharing
from ash.kg import KGLog, read_log
from ash.logger import get_logger, setup_logging
from ash.probes import tally as tally_probes
from ash.sharing import SharingMode
from ash.text_notes.writer import WriterKind

log = get_logger("agentsnet_experiment")
ConfigStore.instance().store(name="base_config", node=Config)

GRID_KEYS = {"arms", "reference_arm", "graph_models", "graph_sizes", "graph_indices",
             "games", "goals", "seeds", "out_dir", "max_consecutive_errors",
             "bootstrap", "summarize_only", "log_trajectory"}
PERFECT = 1 - 1e-9


def task_of(spec: dict, seed: int) -> str:
    if "goal" in spec:
        return f"goal_{spec['goal']}|seed{seed}"
    if "game" in spec:
        return f"game_{spec['game']}|seed{seed}"
    return f"{spec['graph_model']}_{spec['graph_size']}_{spec['graph_index']}|seed{seed}"


def build_env(cfg: Config, spec: dict, graphs: dict):
    if "goal" in spec:
        cfg.webshop.goal_index = spec["goal"]
        return make_env(cfg)
    if "game" in spec:
        cfg.alfworld.game_index = spec["game"]
        return make_env(cfg)
    key = (spec["graph_model"], spec["graph_size"], spec["graph_index"])
    if key not in graphs:
        cfg.env.graph_model, cfg.env.graph_size, cfg.env.graph_index = key
        graphs[key] = load_graph(cfg.env)
    return make_env(cfg, graph=graphs[key])


RAG_ENGINES = ("standard", "hipporag")
FACT_MODES = (SharingMode.global_alignment, SharingMode.facts_text, SharingMode.facts_newest)


@dataclass(frozen=True)
class Arm:
    name: str
    sharing: SharingMode
    extractor: ExtractorMode | None = None
    rag_engine: str | None = None
    writer: str | None = None
    plain: bool = False
    solo: bool = False

    @property
    def llm_extraction(self) -> bool:
        return self.extractor is ExtractorMode.llm or self.writer == WriterKind.llm


def parse_arm(name: str) -> Arm:
    if name == SOLO:
        return Arm(name, SharingMode.none, solo=True)
    sharing, _, option = name.partition(":")
    try:
        mode = SharingMode(sharing)
    except ValueError as err:
        raise ValueError(f"bad arm {name!r}: {err}") from err
    if mode in FACT_MODES:
        extractor, _, flag = option.partition(":")
        if extractor not in {m.value for m in ExtractorMode}:
            raise ValueError(f"arm {name!r}: say which extractor, e.g. {sharing}:rules")
        if flag and (flag != "plain" or mode is not SharingMode.global_alignment):
            raise ValueError(f"arm {name!r}: only global_alignment takes ':plain'")
        return Arm(name, mode, extractor=ExtractorMode(extractor), plain=flag == "plain")
    if mode is SharingMode.text_notes:
        if option not in ("", WriterKind.raw):
            raise ValueError(f"arm {name!r}: text_notes is llm notes; text_notes:raw is "
                             "environment text")
        return Arm(name, mode, writer=option or WriterKind.llm)
    if mode is SharingMode.rag_baseline:
        if option and option not in RAG_ENGINES:
            raise ValueError(f"arm {name!r}: the rag engine is one of {RAG_ENGINES}")
        return Arm(name, mode, rag_engine=option or None)
    if option:
        raise ValueError(f"arm {name!r}: {sharing} takes no option")
    return Arm(name, mode)


class Recorder:

    def __init__(self, agent):
        self.agent = agent
        self.actions: list[dict | None] = []
        self.knowledge_chars: list[int] = []

    @property
    def probe_calls(self) -> int:
        return getattr(self.agent, "probe_calls", 0)

    def probe(self, observation: dict, knowledge: str, question, retrieved: str = ""):
        return self.agent.probe(observation, knowledge, question, retrieved)

    @property
    def fallbacks(self) -> int:
        return self.agent.fallbacks

    @property
    def prompt_chars(self) -> list[int]:
        return getattr(self.agent, "prompt_chars", [])

    @property
    def prompt_tokens(self) -> list[int]:
        return getattr(self.agent, "prompt_tokens", [])

    @property
    def last_thought(self) -> str | None:
        return getattr(self.agent, "last_thought", None)

    @property
    def trimmed(self) -> int:
        return getattr(self.agent, "trimmed", 0)

    def decide(self, observation: dict, knowledge: str, schema: dict) -> dict | None:
        self.knowledge_chars.append(len(knowledge))
        action = self.agent.decide(observation, knowledge, schema)
        self.actions.append(action)
        return action


def count_uploads(sharing) -> dict[str, int]:
    counts = {"items": 0}
    for client in getattr(sharing, "clients", {}).values():
        send = client.send

        def counted(send=send):
            payload = send()
            counts["items"] += sum(len(payload.get(k, ()))
                                   for k in ("asserted", "entities", "notes", "facts"))
            return payload

        client.send = counted
    return counts


def fact_quality(env: GraphTaskEnv, sharing: GlobalAlignmentSharing) -> dict:
    true_edges = {frozenset((env.graph.nodes[u]["name"], env.graph.nodes[v]["name"]))
                  for u, v in env.graph.edges}
    shared = sharing.server.labeled_triples()
    edges = {frozenset((s, o)) for s, r, o in shared if r == "CONNECTED_TO"}
    answers = [(s, o) for s, r, o in shared if r == "HAS_STATE"]
    right = sum(env.answers.get(s) == o for s, o in answers)
    return {"edges_true": len(edges & true_edges), "edges_false": len(edges - true_edges),
            "edge_recall": len(edges & true_edges) / len(true_edges) if true_edges else 0.0,
            "answers_right": right, "answers_wrong": len(answers) - right,
            "other_facts": sum(r not in ("CONNECTED_TO", "HAS_STATE") for _, r, _ in shared),
            "relations": sorted({r for _, r, _ in shared}),
            "disputes": len(sharing.server.disputed()), "overruled": sharing.server.overruled}


def wasted(actions: list[dict | None], key: str) -> tuple[int, int]:
    done = [tuple(sorted(a.items())) if key == "set" else a[key]
            for a in actions if isinstance(a, dict) and key in a]
    return len(done), len(done) - len(set(done))


def goal_of(env) -> str | None:
    return getattr(env, "task", None) or getattr(env, "instruction", None)


def write_trajectory(path: Path, run_id: str, env, steps: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write(json.dumps({"run_id": run_id, "goal": goal_of(env), "roles": list(env.roles)}) + "\n")
        for step in steps:
            f.write(json.dumps(step, default=str) + "\n")


def probe_seed_of(env, seed: int) -> int:
    env_cfg = getattr(env, "cfg", None)
    parts = [type(env).__name__, str(seed)]
    parts += [str(getattr(env_cfg, name, "")) for name in
              ("graph_model", "graph_size", "graph_index", "game_index", "goal_index")]
    return zlib.crc32("|".join(parts).encode()) % (2 ** 31)


def run_one(cfg: Config, arm: Arm, env, seed: int, kg_path: Path | None,
            trajectory: list[dict] | None = None) -> dict:
    cfg = cast(Config, OmegaConf.to_object(OmegaConf.structured(cfg)))
    cfg.sharing.mode = arm.sharing
    if arm.extractor is not None:
        cfg.extractor.mode = arm.extractor
    if arm.rag_engine is not None:
        cfg.rag.engine = arm.rag_engine
    if arm.writer is not None:
        cfg.sharing.writer = arm.writer
    if arm.plain:
        cfg.plain_relations = True
    if arm.solo:
        cfg.agent.history_turns = cfg.agent.solo_history_turns
    random.seed(seed)
    torch.manual_seed(seed)
    agents = {role: Recorder(agent) for role, agent in build_agents(env, cfg.agent_llm, cfg.agent).items()}
    sharing = make_sharing(cfg, env.roles, env.prompts)
    uploads = count_uploads(sharing)
    kg_log = KGLog(kg_path, enabled=True) if kg_path is not None else None

    graph_task = isinstance(env, GraphTaskEnv)
    start = time.monotonic()
    result = run_protocol(env, agents, sharing, cfg.sharing.retrieve_k, kg_log, trajectory,
                          probe_every=(cfg.experiment.probe_every
                                       if arm.sharing is not SharingMode.none else 0),
                          probe_seed=probe_seed_of(env, seed))
    solo_agent = agents.get(SOLO)
    inspector = solo_agent or agents.get(SCOUT)
    committer = solo_agent or agents.get(COMMITTER)
    inspections, repeated_inspections = (wasted(inspector.actions, "inspect")
                                         if graph_task and inspector else (0, 0))
    sets, repeated_sets = (wasted(committer.actions, "set")
                           if graph_task and committer else (0, 0))
    chars = [c for a in agents.values() for c in a.knowledge_chars]
    prompt_chars = [c for a in agents.values() for c in a.prompt_chars]
    prompt_tokens = [c for a in agents.values() for c in a.prompt_tokens]
    decisions = sum(len(a.actions) for a in agents.values())
    record = {
        "goal": goal_of(env),
        "score": result["score"], "perfect": result["score"] >= PERFECT,
        "score_by_round": [h["score"] for h in result["history"]],
        **env.breakdown(),
        "shared": result["shared"], "uploaded_items": uploads["items"],
        "upload_bytes": sum(sum(h.get("upload", {}).values()) for h in result["history"]),
        "download_bytes": sum(sum(h.get("download", {}).values()) for h in result["history"]),
        "context_chars_mean": sum(chars) / len(chars) if chars else 0.0,
        "prompt_chars_mean": sum(prompt_chars) / len(prompt_chars) if prompt_chars else 0.0,
        "prompt_tokens_mean": sum(prompt_tokens) / len(prompt_tokens) if prompt_tokens else 0.0,
        "prompt_tokens_total": sum(prompt_tokens),
        "inspections": inspections, "repeated_inspections": repeated_inspections,
        "distinct_inspected": inspections - repeated_inspections,
        "sets": sets, "repeated_sets": repeated_sets,
        "fallbacks": result["fallbacks"], "rejected": result["rejected"],
        "trimmed_turns": sum(a.trimmed for a in agents.values()),
        "agent_calls": decisions,
        **tally_probes(result["probes"]),
        "probe_calls": sum(a.probe_calls for a in agents.values()),
        "probes": result["probes"],
        "extractor_calls": len(env.roles) + decisions if arm.llm_extraction else 0,
        "notes_too_long": getattr(getattr(sharing, "notes", None), "too_long", 0),
        "notes_retries": getattr(getattr(sharing, "notes", None), "retries", 0),
        "seconds": round(time.monotonic() - start, 1),
    }
    if isinstance(sharing, GlobalAlignmentSharing) and graph_task:
        record.update(fact_quality(env, sharing))
    return record


def bootstrap_ci(diffs: np.ndarray, n: int, rng: np.random.Generator) -> list[float]:
    if len(diffs) < 2:
        return [float("nan"), float("nan")]
    means = rng.choice(diffs, size=(n, len(diffs)), replace=True).mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def summarize(runs: list[dict], arms: list[str], reference: str, n_boot: int) -> dict:
    rng = np.random.default_rng(0)
    by_arm = {a: [r for r in runs if r["arm"] == a] for a in arms}
    numeric = sorted({k for r in runs for k, v in r.items()
                      if isinstance(v, (int, float)) and not isinstance(v, bool)
                      and k not in ("seed", "graph_size", "graph_index", "game")})
    summary: dict = {"arms": {}, "paired_vs_reference": {}, "by_size": {}}
    for arm, rows in by_arm.items():
        if not rows:
            continue
        curves = np.array([r["score_by_round"] for r in rows])
        summary["arms"][arm] = {
            "runs": len(rows),
            "perfect_rate": float(np.mean([r["perfect"] for r in rows])),
            "score_by_round": curves.mean(axis=0).round(4).tolist(),
            **{f"mean_{k}": float(np.mean([r[k] for r in rows if k in r]))
               for k in numeric if any(k in r for r in rows)}}
        sizes = sorted({r["graph_size"] for r in rows if "graph_size" in r})
        summary["by_size"][arm] = {s: float(np.mean([r["perfect"] for r in rows
                                                     if r.get("graph_size") == s]))
                                   for s in sizes}
    ref = {r["task"]: r for r in by_arm.get(reference, [])}
    for arm, rows in by_arm.items():
        pairs = [(r, ref[r["task"]]) for r in rows if arm != reference and r["task"] in ref]
        if not pairs:
            continue
        score = np.array([a["score"] - b["score"] for a, b in pairs])
        perfect = np.array([float(a["perfect"]) - float(b["perfect"]) for a, b in pairs])
        summary["paired_vs_reference"][arm] = {
            "reference": reference, "pairs": len(pairs),
            "score_diff": float(score.mean()), "score_diff_ci95": bootstrap_ci(score, n_boot, rng),
            "perfect_diff": float(perfect.mean()),
            "perfect_diff_ci95": bootstrap_ci(perfect, n_boot, rng),
            "wins": int((score > 0).sum()), "losses": int((score < 0).sum()),
            "ties": int((score == 0).sum())}
    return summary


def print_summary(summary: dict) -> None:
    print(f"\n{'arm':<26}{'runs':>5}{'perfect':>9}{'score':>8}{'ctx_ch':>8}{'shared':>8}"
          f"{'up_kB':>8}{'dn_kB':>8}{'secs':>7}")
    for arm, s in summary["arms"].items():
        print(f"{arm:<26}{s['runs']:>5}{s['perfect_rate']:>9.2f}{s['mean_score']:>8.3f}"
              f"{s.get('mean_context_chars_mean', 0):>8.0f}"
              f"{s.get('mean_shared', 0):>8.1f}"
              f"{s.get('mean_upload_bytes', 0) / 1024:>8.1f}"
              f"{s.get('mean_download_bytes', 0) / 1024:>8.1f}"
              f"{s.get('mean_seconds', 0):>7.1f}")
    for arm, p in summary["paired_vs_reference"].items():
        lo, hi = p["perfect_diff_ci95"]
        slo, shi = p["score_diff_ci95"]
        print(f"{arm} - {p['reference']} ({p['pairs']} pairs): perfect {p['perfect_diff']:+.2f} "
              f"[{lo:+.2f}, {hi:+.2f}], score {p['score_diff']:+.3f} [{slo:+.3f}, {shi:+.3f}], "
              f"wins/losses/ties {p['wins']}/{p['losses']}/{p['ties']}")


def protocol(raw: DictConfig) -> dict:
    settings = OmegaConf.to_container(raw, resolve=True)
    if not isinstance(settings, dict):
        raise TypeError("the config must be a mapping")
    settings["experiment"] = {k: v for k, v in settings["experiment"].items() if k not in GRID_KEYS}
    settings.pop("debug", None)
    settings.pop("log_kg", None)
    return settings


def read_jsonl(path: Path) -> list[dict]:
    return read_log(path) if path.exists() else []


def read_protocol(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as err:
        raise SystemExit(f"{path} is not valid JSON; use a new experiment.out_dir") from err


@hydra.main(config_path="../ash/configs", config_name="config", version_base=None)
def main(raw: DictConfig) -> None:
    cfg = cast(Config, OmegaConf.to_object(raw))
    setup_logging(cfg.debug)
    if not cfg.debug:
        logging.getLogger("ash.llm_providers").setLevel(logging.WARNING)
    if cfg.relations != cfg.dataset:
        raise SystemExit(f"dataset {cfg.dataset!r} with relations {cfg.relations!r}: "
                         f"pick the environment with datasets={cfg.dataset}, not dataset=")
    exp = cfg.experiment
    arms = [parse_arm(a) for a in exp.arms]
    reference = exp.reference_arm or exp.arms[0]
    if exp.reference_arm and exp.reference_arm not in exp.arms:
        raise SystemExit(f"reference arm {reference!r} is not in experiment.arms")
    out = Path(exp.out_dir) if exp.out_dir else Path(HydraConfig.get().runtime.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    saved = out / "protocol.json"
    current = protocol(raw)
    old = read_protocol(saved)
    if old is not None and old != current:
        changed = sorted(k for k in set(old) | set(current) if old.get(k) != current.get(k))
        raise SystemExit(f"{out} was run with different settings ({', '.join(changed)}); "
                         "use a new experiment.out_dir")
    saved.write_text(json.dumps(current, indent=2))

    if cfg.dataset == "webshop":
        specs = [{"goal": g} for g in exp.goals]
    elif cfg.dataset == "alfworld":
        specs = [{"game": g} for g in exp.games]
    else:
        specs = [{"graph_model": m, "graph_size": s, "graph_index": i}
                 for m in exp.graph_models for s in exp.graph_sizes
                 for i in exp.graph_indices]
    tasks = [(spec, seed) for spec in specs for seed in exp.seeds]
    planned = {f"{task_of(spec, seed)}|{a.name}" for spec, seed in tasks for a in arms}
    runs_path, errors_path = out / "runs.jsonl", out / "errors.jsonl"
    done = {r["run_id"] for r in read_jsonl(runs_path)}

    if not exp.summarize_only:
        todo = [(t, a) for t in tasks for a in arms
                if f"{task_of(*t)}|{a.name}" not in done]
        print(f"{len(tasks)} tasks x {len(arms)} arms = {len(planned)} runs; "
              f"{len(planned) - len(todo)} already done, {len(todo)} to go -> {out}")
        graphs: dict[tuple, object] = {}
        failures = 0
        for i, ((spec, seed), arm) in enumerate(todo, start=1):
            task = task_of(spec, seed)
            run_id = f"{task}|{arm.name}"
            try:
                cfg.env.split = not arm.solo
                cfg.alfworld.split = not arm.solo
                cfg.webshop.split = not arm.solo
                env = build_env(cfg, spec, graphs)
                cfg.rag.save_dir = str(out / "rag" / run_id.replace("|", "_"))
                stem = run_id.replace("|", "_")
                kg_path = out / "kg" / f"{stem}.jsonl" if cfg.log_kg else None
                steps: list[dict] | None = [] if exp.log_trajectory else None
                record = run_one(cfg, arm, env, seed, kg_path, steps)
                if steps is not None:
                    write_trajectory(out / "traj" / f"{stem}.jsonl", run_id, env, steps)
            except Exception as err:
                failures += 1
                with errors_path.open("a") as f:
                    f.write(json.dumps({"run_id": run_id, "error": repr(err),
                                        "traceback": traceback.format_exc()}) + "\n")
                log.error("[%d/%d] %s failed: %r", i, len(todo), run_id, err)
                if failures >= exp.max_consecutive_errors:
                    raise SystemExit(f"{failures} runs failed in a row; stopping "
                                     f"(see {errors_path})") from err
                continue
            failures = 0
            record = {"run_id": run_id, "task": task, "arm": arm.name, "seed": seed,
                      **spec, **record}
            with runs_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
            print(f"[{i}/{len(todo)}] {run_id}: score {record['score']:.3f} "
                  f"{'PERFECT ' if record['perfect'] else ''}shared {record['shared']} "
                  f"({record['seconds']}s)", flush=True)

    runs = [r for r in read_jsonl(runs_path) if r["run_id"] in planned]
    summary = summarize(runs, [a.name for a in arms], reference, exp.bootstrap)
    summary["missing_runs"] = len(planned) - len(runs)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print_summary(summary)
    print(f"\n{len(runs)}/{len(planned)} runs -> {out / 'summary.json'}")
    if len(runs) < len(planned):
        sys.exit(1)


if __name__ == "__main__":
    main()
