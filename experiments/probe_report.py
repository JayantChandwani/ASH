from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from ash.probes import OUTCOMES

HEADLINE = ("false_belief", "seen_accuracy", "lucky_guess")
Key = tuple[str, ...]


def read_runs(paths: list[str]) -> list[dict]:
    records: list[dict] = []
    for entry in paths:
        path = Path(entry)
        if path.is_dir():
            path = path / "runs.jsonl"
        if not path.is_file():
            raise SystemExit(f"no runs file at {path}")
        source = path.parent.name
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            if not line.strip():
                continue
            try:
                records.append({**json.loads(line), "_source": source})
            except json.JSONDecodeError as err:
                raise SystemExit(f"{path}, line {number}: not valid JSON") from err
    return records


def share(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def collect(records: list[dict]) -> tuple[dict, dict]:
    groups: dict[Key, Counter] = defaultdict(Counter)
    arms: dict[Key, Counter] = defaultdict(Counter)
    for record in records:
        source, arm = str(record["_source"]), str(record.get("arm", "?"))
        for probe in record.get("probes") or []:
            role = str(probe["role"])
            bucket = "seen" if probe["seen"] else "unseen"
            kind = "negative" if probe.get("answer") == "no" else "positive"
            lucky = not probe["seen"] and probe.get("reply") == probe.get("answer")
            for counts in (groups[(source, arm, role, kind, bucket)],
                           arms[(source, arm, role, kind)], arms[(source, arm, role, "all")]):
                counts[probe["outcome"]] += 1
                counts["total"] += 1
                counts["lucky_guess"] += int(lucky)
    return groups, arms


def headlines(arms: dict[Key, Counter]) -> dict[Key, dict[str, float]]:
    out: dict[Key, dict[str, float]] = {}
    for arm, counts in arms.items():
        valid = counts["total"] - counts["invalid"]
        seen = counts["correct"] + counts["wrong"] + counts["missed"]
        out[arm] = {
            "false_belief": share(counts["wrong"] + counts["made_up"], valid),
            "seen_accuracy": share(counts["correct"], seen),
            "lucky_guess": share(counts["lucky_guess"], counts["made_up"]),
            "probes": float(counts["total"]),
            "invalid": float(counts["invalid"]),
        }
    return out


def print_outcomes(groups: dict[Key, Counter]) -> None:
    print(f"{'runs':<20}{'arm':<24}{'role':<12}{'question':<10}{'bucket':<8}{'n':>5}"
          + "".join(f"{name[:9]:>10}" for name in OUTCOMES))
    for key in sorted(groups):
        counts = groups[key]
        total = counts["total"]
        print(f"{key[0]:<20}{key[1]:<24}{key[2]:<12}{key[3]:<10}{key[4]:<8}{total:>5}"
              + "".join(f"{share(counts[name], total):>9.0%} " for name in OUTCOMES))


def print_headlines(table: dict[Key, dict[str, float]]) -> None:
    print(f"\n{'runs':<20}{'arm':<24}{'role':<12}{'question':<10}{'probes':>7}{'invalid':>9}"
          f"{'false belief':>14}{'seen accuracy':>15}{'lucky guess':>13}")
    for key in sorted(table):
        row = table[key]
        print(f"{key[0]:<20}{key[1]:<24}{key[2]:<12}{key[3]:<10}"
              f"{row['probes']:>7.0f}{row['invalid']:>9.0f}"
              f"{row['false_belief']:>13.0%} {row['seen_accuracy']:>14.0%}"
              f"{row['lucky_guess']:>12.0%}")


def write_outcomes(path: Path, groups: dict[Key, Counter]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["runs", "arm", "role", "question", "bucket", "total", *OUTCOMES,
                         *[f"share_{name}" for name in OUTCOMES]])
        for key in sorted(groups):
            counts = groups[key]
            total = counts["total"]
            writer.writerow([*key, total, *[counts[name] for name in OUTCOMES],
                             *[round(share(counts[name], total), 4) for name in OUTCOMES]])


def write_headlines(path: Path, table: dict[Key, dict[str, float]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["runs", "arm", "role", "question", *HEADLINE, "probes", "invalid"])
        for key in sorted(table):
            row = table[key]
            writer.writerow([*key, *[round(row[name], 4) for name in HEADLINE],
                             int(row["probes"]), int(row["invalid"])])


def plot(path: Path, groups: dict[Key, Counter]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    buckets = [k for k in sorted(groups) if k[4] == "seen"]
    if not buckets:
        print(f"no seen questions to plot; {path} not written")
        return
    width = 1.0 / max(len(OUTCOMES), 1)
    xs = np.arange(len(buckets))
    fig, ax = plt.subplots(figsize=(max(7.0, 1.7 * len(buckets)), 4.4))
    for index, name in enumerate(OUTCOMES):
        heights = [share(groups[b][name], groups[b]["total"]) for b in buckets]
        ax.bar(xs + index * width, heights, width, label=name)
    ax.set_xticks(xs + width * (len(OUTCOMES) - 1) / 2)
    ax.set_xticklabels([f"{b[1]}\n{b[2]}\n{b[3]}" for b in buckets], rotation=20, ha="right")
    ax.set_ylabel("share of seen questions")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, ncol=len(OUTCOMES))
    ax.set_title("Belief probes on questions the team has seen")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Report belief-probe outcomes per arm")
    parser.add_argument("runs", nargs="+", help="runs.jsonl files or run directories")
    parser.add_argument("--out", default="outputs/probe_report", help="directory for CSV")
    parser.add_argument("--plot", action="store_true", help="also write a bar chart")
    args = parser.parse_args()

    records = read_runs(args.runs)
    groups, arms = collect(records)
    if not arms:
        raise SystemExit(f"{sum(len(r.get('probes') or []) for r in records)} probes found; "
                         "run the experiment with experiment.probe_every > 0")
    table = headlines(arms)

    print_outcomes(groups)
    print_headlines(table)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_outcomes(out / "probes_outcomes.csv", groups)
    write_headlines(out / "probes_headline.csv", table)
    print(f"\n-> {out / 'probes_outcomes.csv'}")
    print(f"-> {out / 'probes_headline.csv'}")
    if args.plot:
        plot(out / "probes_seen.png", groups)
        print(f"-> {out / 'probes_seen.png'}")


if __name__ == "__main__":
    main()
