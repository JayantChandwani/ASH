"""Paired comparison grid: every arm on the same tasks and seeds.

Settings come from ``ash/configs/config.yaml`` (the ``experiment`` section picks
the arms and the task grid); override anything on the command line:

    conda run -n qmul python experiments/comparison_grid.py \\
        experiment.graph_sizes=[8,16] experiment.seeds=[0,1,2]

An arm is ``<sharing mode>`` or ``<sharing mode>:<option>``, for example
``none``, ``solo``, ``text_notes`` (llm notes), ``text_notes:raw`` (environment
text), ``facts_text:llm`` (arm C), ``facts_newest:llm`` (arm D),
``global_alignment:llm``, ``global_alignment:llm:plain`` (property types off)
and ``rag_baseline:standard``.

One run is executed by ``ash.main.run_one``; this file only decides which runs
to make and how to compare them. Every finished run is appended to
``runs.jsonl``, so a stopped grid resumes by pointing ``experiment.out_dir`` at
it. Growing the grid on resume is allowed; changing any other setting is
refused, because the old runs would no longer be comparable.
``experiment.summarize_only=true`` rewrites ``summary.json`` without running.
"""
from __future__ import annotations

import json
import logging
import sys
import traceback
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, cast

import hydra
import numpy as np
import yaml
from hydra.core.config_store import ConfigStore
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from ash.config import Config
from ash.extractor import ExtractorMode
from ash.kg import read_log
from ash.logger import get_logger, setup_logging
from ash.main import build_env, run_one, write_trajectory
from ash.sharing import SharingMode
from ash.text_notes.writer import WriterKind

log = get_logger("comparison_grid")
ConfigStore.instance().store(name="base_config", node=Config)

GRID_KEYS = {"arms", "reference_arm", "graph_models", "graph_sizes", "graph_indices",
             "games", "goals", "seeds", "out_dir", "max_consecutive_errors",
             "bootstrap", "summarize_only", "log_trajectory", "plot"}
RAG_ENGINES = ("standard", "hipporag")
FACT_MODES = (SharingMode.global_alignment, SharingMode.facts_text, SharingMode.facts_newest)


PRESETS = Path(__file__).with_name("arms.yaml")


@dataclass(frozen=True)
class Arm:
    name: str
    sharing: SharingMode
    extractor: ExtractorMode | None = None
    rag_engine: str | None = None
    writer: str | None = None
    plain: bool = False
    solo: bool = False
    overrides: tuple[tuple[str, Any], ...] = ()


def presets() -> dict[str, dict]:
    if not PRESETS.is_file():
        return {}
    loaded = yaml.safe_load(PRESETS.read_text()) or {}
    return {str(name): dict(values or {}) for name, values in loaded.items()}


def apply_override(cfg: Config, dotted: str, value: Any) -> None:
    node: Any = cfg
    parts = dotted.split(".")
    for depth, part in enumerate(parts):
        if not hasattr(node, part):
            raise ValueError(f"unknown setting {dotted!r}")
        if depth < len(parts) - 1:
            node = getattr(node, part)
    current = getattr(node, parts[-1])
    if isinstance(current, Enum):
        value = type(current)(str(value))
    setattr(node, parts[-1], value)


def arm_from_preset(name: str, preset: dict) -> Arm:
    if "sharing.mode" not in preset:
        raise ValueError(f"preset {name!r}: set sharing.mode")
    try:
        sharing = SharingMode(str(preset["sharing.mode"]))
    except ValueError as err:
        raise ValueError(f"preset {name!r}: {err}") from err
    extractor = None
    if "extractor.mode" in preset:
        extractor = ExtractorMode(str(preset["extractor.mode"]))
    return Arm(name, sharing, extractor=extractor,
               overrides=tuple(sorted((str(key), value) for key, value in preset.items())))


def parse_arm(name: str) -> Arm:
    preset = presets().get(name)
    if preset is not None:
        return arm_from_preset(name, preset)
    if name == "solo":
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


def apply_arm(cfg: Config, arm: Arm) -> Config:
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
    for dotted, value in arm.overrides:
        apply_override(cfg, dotted, value)
    cfg.env.split = not arm.solo
    cfg.alfworld.split = not arm.solo
    cfg.webshop.split = not arm.solo
    return cfg


def task_of(spec: dict, seed: int) -> str:
    if "goal" in spec:
        return f"goal_{spec['goal']}|seed{seed}"
    if "game" in spec:
        return f"game_{spec['game']}|seed{seed}"
    return f"{spec['graph_model']}_{spec['graph_size']}_{spec['graph_index']}|seed{seed}"


def task_specs(cfg: Config) -> list[dict]:
    exp = cfg.experiment
    if cfg.dataset == "webshop":
        return [{"goal": g} for g in exp.goals]
    if cfg.dataset == "alfworld":
        return [{"game": g} for g in exp.games]
    return [{"graph_model": m, "graph_size": s, "graph_index": i}
            for m in exp.graph_models for s in exp.graph_sizes for i in exp.graph_indices]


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


def plot_scores(summary: dict, folder: Path) -> Path | None:
    import matplotlib.pyplot as plt

    curves = {arm: s["score_by_round"] for arm, s in summary["arms"].items()
              if s.get("score_by_round")}
    if not curves:
        return None
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    for arm, curve in sorted(curves.items()):
        ax.plot(range(len(curve)), curve, marker="o", ms=3, label=arm)
    ax.set_xticks(range(max(len(curve) for curve in curves.values())))
    ax.set_xlabel("global round")
    ax.set_ylabel("score")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7)
    ax.set_title("Score by round")
    fig.tight_layout()
    path = folder / "score_by_round.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_perfect_by_size(summary: dict, folder: Path) -> Path | None:
    import matplotlib.pyplot as plt
    import numpy as np

    rows = {arm: s for arm, s in summary["by_size"].items() if s}
    if not rows:
        return None
    sizes = sorted({size for rates in rows.values() for size in rates})
    width = 0.8 / len(rows)
    xs = np.arange(len(sizes))
    fig, ax = plt.subplots(figsize=(max(5.0, 1.4 * len(sizes)), 4.4))
    for i, (arm, rates) in enumerate(sorted(rows.items())):
        ax.bar(xs + i * width, [rates.get(size, 0.0) for size in sizes], width, label=arm)
    ax.set_xticks(xs + width * (len(rows) - 1) / 2)
    ax.set_xticklabels([str(size) for size in sizes])
    ax.set_xlabel("graph size")
    ax.set_ylabel("perfect-solve rate")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7)
    ax.set_title("Perfect solves by graph size")
    fig.tight_layout()
    path = folder / "perfect_by_size.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_paired(summary: dict, folder: Path) -> Path | None:
    import matplotlib.pyplot as plt
    import numpy as np

    pairs = summary["paired_vs_reference"]
    if not pairs:
        return None
    reference = pairs[sorted(pairs)[0]]["reference"]
    arms = sorted(pairs)
    means = np.array([pairs[arm]["score_diff"] for arm in arms])
    low = np.array([pairs[arm]["score_diff_ci95"][0] for arm in arms])
    high = np.array([pairs[arm]["score_diff_ci95"][1] for arm in arms])
    fig, ax = plt.subplots(figsize=(6.4, max(3.0, 0.5 * len(arms) + 1.4)))
    ax.errorbar(means, range(len(arms)), xerr=[means - low, high - means], fmt="o", capsize=3)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels(arms, fontsize=8)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel(f"score difference against {reference} (95% interval)")
    ax.set_title("Paired comparison")
    fig.tight_layout()
    path = folder / "paired_vs_reference.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_cost_against_quality(summary: dict, folder: Path) -> Path | None:
    import matplotlib.pyplot as plt

    arms = {arm: s for arm, s in summary["arms"].items() if "mean_score" in s}
    if not arms:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for arm, s in sorted(arms.items()):
        x = s.get("mean_context_chars_mean", 0.0)
        y = s["mean_score"]
        ax.scatter([x], [y], label=arm)
        ax.annotate(arm, (x, y), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel("shared knowledge per decision (characters)")
    ax.set_ylabel("mean score")
    ax.set_ylim(0, 1)
    ax.set_title("Quality against context cost")
    fig.tight_layout()
    path = folder / "cost_against_quality.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_summary(summary: dict, out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    folder = out / "plots"
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for plot in (plot_scores, plot_perfect_by_size, plot_paired, plot_cost_against_quality):
        path = plot(summary, folder)
        if path is not None:
            written.append(path)
    return written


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

    tasks = [(spec, seed) for spec in task_specs(cfg) for seed in exp.seeds]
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
                apply_arm(cfg, arm)
                env = build_env(cfg, spec, graphs)
                stem = run_id.replace("|", "_")
                cfg.rag.save_dir = str(out / "rag" / stem)
                kg_path = out / "kg" / f"{stem}.jsonl" if cfg.log_kg else None
                steps: list[dict] | None = [] if exp.log_trajectory else None
                record = run_one(cfg, env, seed, kg_path, steps)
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
    if exp.plot:
        try:
            for path in plot_summary(summary, out):
                print(f"-> {path}")
        except ImportError:
            print("matplotlib is not installed; install the 'plots' extra for figures")
        except Exception as err:
            log.warning("plots skipped: %r", err)
    print(f"\n{len(runs)}/{len(planned)} runs -> {out / 'summary.json'}")
    if len(runs) < len(planned):
        sys.exit(1)


def demo():
    from ash.global_alignment.server import RetrieverKind

    loaded = presets()
    assert {"ours_lookup", "ours_typed_ppr", "ours_bm25", "ours_dense"} <= set(loaded), loaded
    arm = parse_arm("ours_bm25")
    assert arm.sharing is SharingMode.global_alignment and arm.extractor is ExtractorMode.llm
    cfg = apply_arm(Config(), arm)
    assert cfg.alignment.retriever is RetrieverKind.bm25, \
        "a preset's dotted keys reach the config, as the enum the config expects"
    assert cfg.sharing.mode is SharingMode.global_alignment

    plain = parse_arm("global_alignment:llm")
    assert plain.overrides == () and plain.extractor is ExtractorMode.llm, \
        "an old arm name still parses the old way"
    try:
        parse_arm("text_notes:bad")
        raise AssertionError("a bad old arm name must still be refused")
    except ValueError as err:
        assert "text_notes is llm notes" in str(err), "with the same message as before"
    try:
        arm_from_preset("loose", {"alignment.retriever": "bm25"})
        raise AssertionError("a preset without sharing.mode must be refused")
    except ValueError as err:
        assert "set sharing.mode" in str(err)
    try:
        apply_override(Config(), "alignment.retrievr", "bm25")
        raise AssertionError("a misspelled setting must be refused, not set on the side")
    except ValueError as err:
        assert "unknown setting" in str(err)
    print("comparison_grid demo ok: presets reach the config with enums converted, old arm "
          "names parse as before, and a preset without a mode or with a misspelled key is "
          "refused")


if __name__ == "__main__":
    main()
