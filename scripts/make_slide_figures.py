"""Slide figures for the two Sep-17 experiments (throwaway, paste into deck).

1. gate_mrr.png   -- lexicon gate: isolation vs FedE vs FedE+lexicon MRR
2. hemac_orders.png -- HeMAC pilot: orders/episode per arm

Run: python scripts/make_slide_figures.py  -> outputs/figures/
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent.parent / "outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 13, "axes.spines.top": False,
                     "axes.spines.right": False})

# ---- Figure 1: lexicon gate ------------------------------------------------
cats = ["own", "cross_shared", "cross_private"]
arms = {"isolation": [0.222, 0.101, 0.000],
        "FedE": [0.187, 0.138, 0.000],
        "FedE+lexicon": [0.185, 0.148, 0.127]}
colors = {"isolation": "#9e9e9e", "FedE": "#7ba7d7", "FedE+lexicon": "#2e6da4"}

x = np.arange(len(cats))
w = 0.25
fig, ax = plt.subplots(figsize=(7.6, 4.4))
for i, (arm, vals) in enumerate(arms.items()):
    bars = ax.bar(x + (i - 1) * w, vals, w, label=arm, color=colors[arm])
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.3f}", (b.get_x() + b.get_width() / 2, v),
                    ha="center", va="bottom", fontsize=10)
ax.set_xticks(x, cats)
ax.set_ylabel("MRR (correct answer ranking)")
ax.axhline(1 / 28, color="gray", ls=":", lw=1)
ax.annotate("random ≈ 0.036", (2.28, 1 / 28 + 0.004), fontsize=9, color="#555")
ax.set_ylim(0, 0.26)
ax.set_title("Sharing 3 verb rows: cross_private 0.00 → 0.13")
ax.legend(frameon=False, fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "gate_mrr.png", dpi=220)

# ---- Figure 2: HeMAC orders -------------------------------------------------
arms2 = ["no sharing\n(independent)", "standard sharing\n(FedE)", "sharing + lessons\n(FedE+lexicon)"]
vals2 = [1.84, 2.00, 2.46]
cols2 = ["#9e9e9e", "#7ba7d7", "#2e6da4"]
fig, ax = plt.subplots(figsize=(6.2, 4.2))
bars = ax.bar(arms2, vals2, 0.55, color=cols2)
for b, v in zip(bars, vals2):
    ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v),
                ha="center", va="bottom", fontsize=12)
ax.set_ylabel("orders / episode")
ax.set_ylim(0, 3.1)
ax.annotate("+23% vs standard sharing", (2, 2.68), ha="center", fontsize=11, color="#2e6da4")
ax.set_title("HeMAC factory task (5 seeds × 10 rounds, pilot)", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "hemac_orders.png", dpi=220)
print("wrote", OUT / "gate_mrr.png", "and", OUT / "hemac_orders.png")
