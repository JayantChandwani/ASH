"""Global alignment — architecture figure (matplotlib).

The pipeline, drawn as what it actually produces rather than as named
modules:

  a fact (h, r, t)  ->  [sentence encoder]  ->  one vector
  vectors land within tau of a prototype  ->  attach, else mint a new slot
  slot pairs seen under a relation         ->  a non-zero in G[r]

So the only box is the encoder. The rest of the picture is the two things
the server builds: the concept graph (slots + their relations) and G[r]
(those same relations as slot-pair matrices).

The three embedding glyphs are near-identical on purpose — drone,
quadcopter and uav are synonyms, so their vectors are near each other,
which is exactly why attach() puts them in one slot.

Drawn from ``ash-v2/global_alignment/``.
Output: figures/fig_global_alignment.png (+ .pdf)
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

INK, SOFT, FAINT = "#334155", "#64748b", "#94a3b8"
BORDER, WHITE = "#cbd5e1", "#ffffff"
BLUE, TINT_B = "#2563eb", "#dbeafe"
TEAL, VIOLET, AMBER = "#0d9488", "#7c3aed", "#d97706"

CX = (22, 50, 78)
WORDS = ("drone", "quadcopter", "uav")

# the concept graph: a star around the shared node, so no edges cross
CONCEPTS = {"drone": (36, 38.0, "below"),
            "battery": (24, 43.5, "above"),
            "target": (47, 43.5, "above"),
            "base": (24, 32.0, "below"),
            "zone": (47, 32.0, "below")}
SHARED = "drone"
TAU_R = 4.5
EDGES = [("drone", "battery", "REQUIRES", BLUE),
         ("drone", "target", "CAUSES", BLUE),
         ("drone", "base", "HINDERS", AMBER),
         ("drone", "zone", "REQUIRES", BLUE)]

SLOT_ORDER = ("drone", "battery", "base", "target", "zone")
# one matrix per relation; a non-zero is exactly where the graph has an edge
G_MATS = [
    ("REQUIRES", {("drone", "battery"): 0.95, ("drone", "zone"): 0.70}, BLUE),
    ("CAUSES", {("drone", "target"): 0.80}, VIOLET),
    ("HINDERS", {("drone", "base"): 0.65}, AMBER),
]


def chip(ax, x, y, w, h, s, face=WHITE, edge=BORDER, size=6.0, color=INK,
         lw=1.0, weight="normal"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle=f"round,pad=0,rounding_size={h/2.4}",
                                fc=face, ec=edge, lw=lw, zorder=5))
    ax.text(x, y, s, ha="center", va="center", fontsize=size, color=color,
            weight=weight, zorder=6)


def bars(ax, x, y, w, h, base, seed, color=BLUE, jitter=0.07):
    """A frozen-encoder embedding. All clients share ``base`` and only
    wobble, because synonyms should produce near-identical vectors."""
    rng = np.random.default_rng(seed)
    v = np.abs(base * (1 + jitter * rng.normal(0, 1, base.size)))
    v /= v.max()
    step = w / len(v)
    for i, val in enumerate(v):
        bx = x - w / 2 + i * step + (step - step * 0.70) / 2
        ax.add_patch(FancyBboxPatch((bx, y - h / 2), step * 0.70, h * val,
                                    boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=color, ec="none", alpha=0.85, zorder=3))


def arrow(ax, p0, p1, color=FAINT, lw=1.4, rad=0.0, scale=9, ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=scale,
                                 color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", zorder=2))


def panel(ax, x, y, w, h, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0,rounding_size=1.0",
                                fc="#f8fafc", ec=BORDER, lw=1.0, zorder=1))
    ax.text(x + 1.5, y + h - 1.8, title, ha="left", va="center", fontsize=5.6,
            color=SOFT, weight="bold", zorder=4)


def matrix_glyph(ax, cx, cy, size, entries, col, title):
    """A relation matrix over slot pairs; filled cell = observed weight."""
    n, c = len(SLOT_ORDER), size / len(SLOT_ORDER)
    x0, y0 = cx - size / 2, cy - size / 2
    for i in range(1, n):
        ax.plot([x0 + i * c, x0 + i * c], [y0, y0 + size], color=BORDER,
                lw=0.35, zorder=2)
        ax.plot([x0, x0 + size], [y0 + i * c, y0 + i * c], color=BORDER,
                lw=0.35, zorder=2)
    ax.add_patch(FancyBboxPatch((x0, y0), size, size,
                                boxstyle="round,pad=0,rounding_size=0.25",
                                fc=WHITE, ec=BORDER, lw=0.9, zorder=3))
    for (a, b), v in entries.items():
        j, i = SLOT_ORDER.index(a), SLOT_ORDER.index(b)
        ax.add_patch(FancyBboxPatch((x0 + j * c + 0.09, y0 + i * c + 0.09),
                                    c - 0.18, c - 0.18,
                                    boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=col, ec="none", alpha=v, zorder=4))
    ax.text(cx, y0 + size + 1.5, title, ha="center", va="bottom", fontsize=4.6,
            color=col, weight="bold", zorder=4)


def main():
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    ax.set_xlim(3, 87)
    ax.set_ylim(20, 76)
    ax.axis("off")
    fig.patch.set_facecolor(WHITE)

    # -- the only module: a fact, encoded ------------------------------
    ax.text(15, 70.5, "(h, r, t)", ha="center", va="center", fontsize=7.2,
            color=TEAL, weight="bold")
    arrow(ax, (20, 70.5), (25, 70.5), color=FAINT, lw=1.3)
    ax.add_patch(FancyBboxPatch((25, 66.8), 16, 7.4,
                                boxstyle="round,pad=0,rounding_size=1.8",
                                fc="#dbeafe", ec=BLUE, lw=1.4, zorder=4))
    ax.text(33, 70.5, "sentence\nencoder", ha="center", va="center",
            fontsize=6.4, color=BLUE, weight="bold", linespacing=1.25, zorder=5)
    arrow(ax, (41.5, 70.5), (47, 70.5), color=FAINT, lw=1.3)
    ax.text(48.5, 70.5, "one vector", ha="left", va="center", fontsize=5.6,
            color=SOFT, style="italic")
    ax.plot([14, 52], [64.2, 64.2], color=BORDER, lw=0.8, ls=(0, (3, 4)),
            zorder=1)

    # ---------------- clients: one word each + its embedding ------------
    base = np.abs(np.random.default_rng(3).normal(0, 1, 6))
    for i, cx in enumerate(CX):
        ax.text(cx, 60.6, f"CLIENT {'ABC'[i]}", ha="center", fontsize=6.2,
                color=INK, weight="bold")
        chip(ax, cx, 57.0, 13.0, 2.8, WORDS[i], TINT_B, BLUE)
        bars(ax, cx, 53.4, 7.0, 3.4, base, seed=i + 1)

    # merge above the panels first, then a single drop into the graph — a
    # long diagonal from client C would otherwise cut across the G[r] panel
    for i, cx in enumerate(CX):
        arrow(ax, (cx, 51.4), (36, 50.6), color=BLUE, lw=1.5,
              rad=0.07 * (1 if i == 0 else -1))
    arrow(ax, (36, 50.0), (36, CONCEPTS[SHARED][1] + TAU_R + 0.5), color=BLUE,
          lw=1.5)

    # ---------------- what the server builds: slots, then G[r] ---------
    panel(ax, 17, 28, 38, 20.5, "concept graph")
    panel(ax, 58, 28, 27, 20.5, "G[r]")

    for a, b, lab, col in EDGES:      # label sits on its own edge
        pa, pb = CONCEPTS[a][:2], CONCEPTS[b][:2]
        ax.add_patch(FancyArrowPatch(pa, pb, arrowstyle="-", color=col, lw=1.5,
                                     zorder=2, shrinkA=10, shrinkB=10))
        chip(ax, (pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2,
             len(lab) * 0.80 + 1.5, 2.0, lab, WHITE, col, size=4.4,
             color=col, lw=0.8, weight="bold")

    # the attach boundary: any vector landing inside joins the shared slot
    ax.add_patch(Circle(CONCEPTS[SHARED][:2], TAU_R, fc=BLUE, ec=BLUE,
                        lw=1.0, ls=(0, (3, 2)), alpha=0.07, zorder=2))
    ax.text(CONCEPTS[SHARED][0] + TAU_R - 0.5, CONCEPTS[SHARED][1] - 1.0,
            "tau", ha="right", fontsize=4.8, color=BLUE, style="italic",
            zorder=5)

    for name, (x, y, where) in CONCEPTS.items():
        shared = name == SHARED
        r = 1.3 if shared else 0.85
        ax.add_patch(Circle((x, y), r + 0.45, fc=BLUE, ec="none",
                            alpha=0.16 if shared else 0.09, zorder=3))
        ax.add_patch(Circle((x, y), r, fc=BLUE if shared else WHITE,
                            ec=BLUE if shared else BORDER,
                            lw=1.7 if shared else 1.1, zorder=4))
        dy = r + 1.1 if where == "below" else -(r + 1.1)
        ax.text(x, y + dy, name, ha="center",
                va="top" if where == "below" else "bottom", fontsize=4.9,
                color=BLUE if shared else SOFT,
                weight="bold" if shared else "normal", zorder=5)

    for i, (title, entries, col) in enumerate(G_MATS):
        matrix_glyph(ax, 63.5 + i * 8.8, 38.0, 7.2, entries, col, title)
    ax.text(71.5, 30.5, "rows = subject slot\ncols = object slot",
            ha="center", va="center", fontsize=4.4, color=FAINT,
            style="italic", linespacing=1.5)

    ax.text(43, 24.0, "broadcast:  prototypes · labels · G[r]  →  render a slot"
            " back as this client's own word", ha="center", fontsize=5.0,
            color=FAINT, style="italic")

    fig.tight_layout(pad=0.2)
    fig.savefig(FIG / "fig_global_alignment.png", dpi=200, facecolor=WHITE)
    fig.savefig(FIG / "fig_global_alignment.pdf", facecolor=WHITE)
    print(f"wrote {FIG/'fig_global_alignment.png'}")
    print(f"wrote {FIG/'fig_global_alignment.pdf'}")


if __name__ == "__main__":
    main()
