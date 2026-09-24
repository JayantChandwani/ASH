"""Visualize the kg-v3 3-client experiment round by round.

Reads: outputs/alignment_records.json (per-round metrics + labels)
Writes: outputs/global_alignment_convergence.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RECORDS = Path("/home/users/Jayant/ASH/outputs/alignment_records.json")
OUT_PNG = Path("/home/users/Jayant/ASH/outputs/global_alignment_convergence.png")


def pca_2d(points: np.ndarray) -> np.ndarray:
    """2-D projection via SVD (no sklearn dependency)."""
    centered = points - points.mean(axis=0)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    return centered @ u[:, :2]


def main() -> int:
    recs = json.loads(RECORDS := Path(
        "/home/users/Jayant/ASH/outputs/alignment_records.json").read_text())
    rounds = recs["rounds"]
    labels = recs["labels"]
    r = [rec["round"] for rec in rounds]

    fig, axes = __import__("matplotlib.pyplot", fromlist=["subplots"]) \
        .subplots(1, 2, figsize=(13, 4.6))

    axis = axes[0]
    axis.plot(r, [x["relation_hits1"] for x in rounds], "o-",
              label="relation consistency hits@1")
    axis.plot(r, [x["entity_hits1"] for x in rounds], "s-",
              label="entity alignment hits@1 (held-out)")
    axis.plot(r, [x["consistency"] for x in rounds], "^--",
              label="cross-client consistency")
    axis.set_xlabel("sync round")
    axis.set_title("convergence")
    axis.set_ylim(-0.05, 1.05)
    axis.legend()
    axis.grid(alpha=0.3)

    axis = axes[1]
    axis.plot(r, [x["entity_mrr"] for x in rounds], "s-",
              label="entity alignment MRR (held-out)")
    axis.plot(r, [x["relation_mrr"] for x in rounds], "o-",
              label="relation consistency MRR")
    axis.set_xlabel("sync round")
    axis.set_ylabel("MRR")
    axis.set_ylim(0, 1.05)
    axis.legend()
    axis.grid(alpha=0.3)

    fig.suptitle("kg-v3: global alignment convergence per sync round")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=120)
    print(f"saved {OUT_PNG}")

    fig2, ax2 = __import__("matplotlib.pyplot", fromlist=["subplots"]).subplots(
        figsize=(6, 5))
    ax2.plot(r, [rec["entity_hits1"] for rec in rounds], "s-",
             label="held-out entity hits@1")
    ax2.plot(r, [rec["consistency"] for rec in rounds], "^--",
             label="cross-client consistency")
    ax2.axhline(0.8, color="gray", linestyle=":", label="0.8 gate")
    ax2.set_xlabel("sync round")
    ax2.set_ylabel("score")
    ax2.set_title("entity alignment vs sync round")
    ax2.set_ylim(-0.05, 1.05)
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(OUT_PNG.parent / "global_alignment_entity_curve.png", dpi=120)
    print(f"saved {OUT_PNG.parent / 'global_alignment_entity_curve.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
