from __future__ import annotations

import glob
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, cast

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig, OmegaConf

from ash.config import Config
from ash.envs import make_env, reader_for
from ash.extractor import Extractor, fact_key
from ash.global_alignment.relations import schema_for
from ash.llm_providers import LiteLLMProvider, make_provider

ConfigStore.instance().store(name="base_config", node=Config)

FORBIDDEN: dict[str, dict[str, set[str]]] = {
    "agentsnet": {"committer": {"CONNECTED_TO"}},
}

COUNTERS = ("llm_facts", "in_truth", "stale", "new_truth", "new_truth_hit",
            "ungrounded", "forbidden")


class Counting:

    def __init__(self, inner: Any):
        self.inner = inner
        self.calls = 0
        self.prompt_chars = 0
        self.reply_chars = 0

    def chat(self, messages: list[dict], temperature: float | None = None,
             schema: dict | None = None) -> str:
        self.calls += 1
        self.prompt_chars += sum(len(str(m.get("content", ""))) for m in messages)
        reply = self.inner.chat(messages, temperature=temperature, schema=schema)
        self.reply_chars += len(reply)
        return reply


def empty_row() -> dict[str, int]:
    return dict.fromkeys(COUNTERS, 0)


def trajectory_files(entries: list[str]) -> list[Path]:
    paths: list[Path] = []
    for entry in entries:
        candidate = Path(entry)
        if candidate.is_dir():
            paths += sorted(candidate.glob("*.jsonl"))
        else:
            paths += sorted(Path(found) for found in glob.glob(entry))
    return paths


def read_trajectory(path: Path) -> tuple[dict, list[dict]]:
    header: dict | None = None
    steps: list[dict] = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as err:
            raise ValueError(f"{path}, line {number}: not valid JSON") from err
        if header is None:
            header = record
        else:
            steps.append(record)
    if header is None:
        raise ValueError(f"{path} is empty")
    return header, steps


def steps_by_role(steps: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for step in steps:
        grouped.setdefault(step["role"], []).append(step)
    return grouped


def replay(role: str, steps: list[dict], llm: Extractor, truth_of: Any,
           forbidden: set[str], max_steps: int) -> dict[str, dict[str, int]]:
    rows: dict[str, dict[str, int]] = defaultdict(empty_row)
    seen_truth: set[tuple[str, str, str]] = set()
    previous: dict | None = None
    for index, step in enumerate(steps[: max_steps or None]):
        observation = step["observation"]
        delta = llm.observe(role, step.get("round", index), observation, action=previous)
        previous = step.get("action")

        truth = {fact_key(t) for t in truth_of(observation)}
        new_truth = truth - seen_truth
        held = set(llm.facts.get(role, {}))

        for triple in delta.added:
            key = fact_key(triple)
            row = rows[triple.predicate]
            row["llm_facts"] += 1
            if key in truth:
                row["in_truth"] += 1
            elif key in seen_truth:
                row["stale"] += 1
            if triple.predicate in forbidden:
                row["forbidden"] += 1

        for key in new_truth:
            row = rows[key[1]]
            row["new_truth"] += 1
            if key in held:
                row["new_truth_hit"] += 1

        seen_truth |= truth
    return dict(rows)


def rate(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def summarise(rows: dict[str, dict[str, dict[str, int]]]) -> dict:
    summary: dict = {"roles": {}, "totals": dict.fromkeys(COUNTERS, 0)}
    for role, by_relation in rows.items():
        summary["roles"][role] = {}
        for relation, row in sorted(by_relation.items()):
            entry: dict[str, Any] = dict(row)
            entry["precision"] = rate(row["in_truth"], row["llm_facts"])
            entry["stale_rate"] = rate(row["stale"], row["llm_facts"])
            entry["recall"] = rate(row["new_truth_hit"], row["new_truth"])
            summary["roles"][role][relation] = entry
            for name in COUNTERS:
                summary["totals"][name] += row[name]
    totals = summary["totals"]
    totals["precision"] = rate(totals["in_truth"], totals["llm_facts"])
    totals["stale_rate"] = rate(totals["stale"], totals["llm_facts"])
    totals["recall"] = rate(totals["new_truth_hit"], totals["new_truth"])
    return summary


def print_table(summary: dict) -> None:
    print(f"\n{'role':<12}{'relation':<22}{'facts':>7}{'prec':>7}{'stale':>7}"
          f"{'recall':>8}{'forbid':>8}{'new':>6}")
    for role, by_relation in summary["roles"].items():
        for relation, row in by_relation.items():
            print(f"{role:<12}{relation:<22}{row['llm_facts']:>7}"
                  f"{row['precision']:>7.2f}{row['stale_rate']:>7.2f}"
                  f"{row['recall']:>8.2f}{row['forbidden']:>8}{row['new_truth']:>6}")
    totals = summary["totals"]
    print(f"{'ALL':<12}{'':<22}{totals['llm_facts']:>7}{totals['precision']:>7.2f}"
          f"{totals['stale_rate']:>7.2f}{totals['recall']:>8.2f}"
          f"{totals['forbidden']:>8}{totals['new_truth']:>6}")


@hydra.main(config_path="../ash/configs", config_name="config", version_base=None)
def main(raw: DictConfig) -> None:
    cfg: Config = OmegaConf.to_object(raw)  # type: ignore[assignment]
    bench = cfg.bench
    relations = schema_for(cfg.relations, typed=not cfg.plain_relations)
    reader = reader_for(cfg)
    contexts = dict(make_env(cfg).prompts)

    truth_extractor = Extractor(read=reader, window=cfg.extractor.window,
                                relations=relations)
    provider = Counting(make_provider(cfg.extractor_llm))
    settings: dict[str, Any] = {
        "window": cfg.extractor.window,
        "relations": relations,
        "layout": cfg.extractor.layout,
        "show_own_facts": cfg.extractor.show_own_facts,
        "guidelines": cfg.extractor.guidelines,
        "grounding": cfg.extractor.grounding,
        "forms": cfg.extractor.forms,
        "role_context": cfg.extractor.role_context,
        "ignore_keys": cfg.extractor.ignore_keys,
    }

    def truth_of(observation: dict) -> list:
        return truth_extractor._valid(reader(observation))

    forbidden_by_role = FORBIDDEN.get(cfg.dataset, {})
    rows: dict[str, dict[str, dict[str, int]]] = defaultdict(dict)
    files = trajectory_files(bench.traj_dirs)
    if not files:
        raise SystemExit(f"no trajectories under {bench.traj_dirs}")
    ungrounded = 0
    for path in files:
        header, steps = read_trajectory(path)
        llm = Extractor(llm=cast(LiteLLMProvider, provider), contexts=contexts,
                        **settings)
        for role, role_steps in steps_by_role(steps).items():
            found = replay(role, role_steps, llm, truth_of,
                           forbidden_by_role.get(role, set()), bench.max_steps)
            for relation, row in found.items():
                merged = rows[role].setdefault(relation, empty_row())
                for name in COUNTERS:
                    merged[name] += row[name]
        ungrounded += llm.ungrounded

    summary = summarise(rows)
    summary["totals"]["calls"] = provider.calls
    summary["totals"]["prompt_chars"] = provider.prompt_chars
    summary["totals"]["reply_chars"] = provider.reply_chars
    summary["totals"]["files"] = len(files)
    summary["totals"]["ungrounded"] = ungrounded
    summary["settings"] = {"dataset": cfg.dataset, "mode": str(cfg.extractor.mode),
                           "window": cfg.extractor.window,
                           "layout": str(cfg.extractor.layout),
                           "show_own_facts": cfg.extractor.show_own_facts,
                           "guidelines": cfg.extractor.guidelines,
                           "grounding": cfg.extractor.grounding,
                           "forms": cfg.extractor.forms,
                           "role_context": cfg.extractor.role_context}

    out = Path(bench.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{len(files)} trajectories, {provider.calls} llm calls, "
          f"{provider.prompt_chars} prompt chars, {provider.reply_chars} reply chars")
    print_table(summary)
    print(f"\n-> {out / 'summary.json'}")


if __name__ == "__main__":
    main()
