"""Architecture figures for the ASH deck — two quiet technical diagrams.

Both are drawn from the *code*, not the docs:

  old: ash/fede/{client,server,simulation}.py + ash/knowledge.py
       round loop: register -> broadcast -> train -> aggregate. The uplink
       payload is entity rows only (+ an optional 3-verb lexicon).

  new: ash/global_alignment/{model,relations}.py
       one GlobalAligner: frozen MiniLM -> head -> K concept rows ->
       relation scorer, trained on anchors + pooled mapped triples with
       the six loss terms.

Outputs: figures/fig_arch_old.svg, figures/fig_arch_new.svg
Render:  bash scripts/render_architecture_figures.sh
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

W, H = 1600, 760
INK, SOFT, FAINT = "#334155", "#64748b", "#94a3b8"
LINE, BORDER = "#94a3b8", "#cbd5e1"
MODULE, WHITE = "#f8fafc", "#ffffff"
BLUE, GRAY, RED = "#2563eb", "#64748b", "#dc2626"
FONT = "Helvetica Neue, Helvetica, Arial, Liberation Sans, DejaVu Sans, sans-serif"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def txt(x, y, s, size=10.5, fill=INK, weight="normal", anchor="start",
        ls=None, italic=False):
    extra = ""
    if ls:
        extra += f' letter-spacing="{ls}"'
    if italic:
        extra += ' font-style="italic"'
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
            f'font-weight="{weight}" text-anchor="{anchor}"{extra}>'
            f'{esc(s)}</text>')


def rect(x, y, w, h, rx=8, fill=WHITE, stroke=BORDER, sw=1.1, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')


def line(x1, y1, x2, y2, stroke=LINE, sw=1.2, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" '
            f'stroke-width="{sw}" stroke-linecap="round"{d}/>')


def poly(pts, stroke=LINE, sw=1.2, fill="none", dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    p = " ".join(f"{x},{y}" for x, y in pts)
    return (f'<polyline points="{p}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{sw}" stroke-linejoin="round" '
            f'stroke-linecap="round"{d}/>')


def circ(cx, cy, r, fill="none", stroke=INK, sw=1.1):
    return (f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}"/>')


def marker(mid, color):
    return (f'<marker id="{mid}" viewBox="0 0 10 10" refX="8.5" refY="5" '
            f'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{color}"/></marker>')


def arrow(x1, y1, x2, y2, color=LINE, sw=1.6, dash=None, mid="a-line"):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
            f'stroke-width="{sw}"{d} marker-end="url(#{mid})"/>')


def chip(x, y, w, h, label, size=9, fill=WHITE, stroke=BORDER, tfill=SOFT):
    return (rect(x, y, w, h, rx=h / 2, fill=fill, stroke=stroke, sw=1.0) +
            txt(x + w / 2, y + h / 2 + size * 0.36, label, size=size,
                fill=tfill, anchor="middle"))


def kg(cx, cy, s=1.0, color=SOFT):
    pts = [(0, 0), (30, -8), (10, 26), (34, 22)]
    edges = [(0, 1), (0, 2), (1, 3), (2, 3), (0, 3)]
    out = ""
    for i, j in edges:
        out += line(cx + pts[i][0] * s, cy + pts[i][1] * s,
                    cx + pts[j][0] * s, cy + pts[j][1] * s, stroke=color,
                    sw=1.0)
    for dx, dy in pts:
        out += circ(cx + dx * s, cy + dy * s, 4.2 * s, fill=WHITE,
                    stroke=color, sw=1.2)
    return out


def dots(x, y, n=5, gap=13, r=3.2, color=BLUE, fill="#dbeafe"):
    return "".join(circ(x + i * gap, y, r, fill=fill, stroke=color, sw=0.9)
                   for i in range(n))


def lock(cx, cy, s=0.85, color=RED):
    body = rect(cx - 5 * s, cy - 1.5 * s, 10 * s, 8.5 * s, rx=2, fill=WHITE,
                stroke=color, sw=1.1)
    shackle = (f'<path d="M{cx-2.8*s},{cy-1.5*s} v-3 a{2.8*s},{2.8*s} 0 0 1 '
               f'{5.6*s},0 v3" fill="none" stroke="{color}" '
               f'stroke-width="1.1"/>')
    return body + shackle


def matrix(x, y, cols=6, rows=4, gap=20, r=3.4, color=SOFT):
    out = ""
    for i in range(cols):
        for j in range(rows):
            out += circ(x + i * gap, y + j * gap, r, fill="#e2e8f0",
                        stroke=color, sw=0.8)
    return out


def client_cards(mode):
    """mode: 'old' (ent shared, rel locked) or 'new' (texts pooled)."""
    s = ""
    for i, name in enumerate(["client A", "client B", "client C"]):
        y = 210 + i * 148
        s += rect(90, y, 320, 130, rx=10)
        s += txt(110, y + 30, name, size=11)
        s += kg(148, y + 80, s=0.85)
        s += txt(110, y + 116, "local KG", size=9, fill=FAINT)
        if mode == "old":
            s += txt(238, y + 46, "ent", size=8.5, fill=SOFT)
            s += dots(250, y + 56, n=5, gap=13, r=3.0, color=GRAY,
                      fill="#e2e8f0")
            s += lock(248, y + 88)
            s += rect(262, y + 84, 66, 8, rx=4, fill="#e2e8f0", stroke="none")
            s += rect(262, y + 96, 46, 8, rx=4, fill="#e2e8f0", stroke="none")
            s += txt(336, y + 92, "rel", size=8.5, fill=RED)
        else:
            s += txt(238, y + 46, "texts", size=8.5, fill=SOFT)
            for k in range(3):
                s += rect(238, y + 56 + k * 16, 110 - k * 18, 8, rx=4,
                          fill="#e2e8f0", stroke="none")
    # collect bracket: one stub per card, one vertical, exit at the middle
    for cy in (275, 423, 571):
        s += line(410, cy, 430, cy, stroke=BORDER, sw=1.2)
    s += line(430, 275, 430, 571, stroke=BORDER, sw=1.2)
    return s


def module_frame(label):
    s = rect(560, 200, 1000, 450, rx=14, fill=MODULE, stroke=BORDER, sw=1.2)
    s += txt(584, 228, label, size=10, fill=FAINT, ls="1.5")
    return s


def svg_open(caption):
    s = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" ' \
        f'viewBox="0 0 {W} {H}" font-family="{FONT}">'
    s += "<defs>" + marker("a-line", LINE) + marker("a-gray", GRAY) + \
         marker("a-blue", BLUE) + marker("a-red", RED) + "</defs>"
    s += rect(0, 0, W, H, rx=0, fill=WHITE, stroke="none")
    s += txt(40, 44, caption, size=11, fill=FAINT, ls="1.5")
    return s


# --------------------------------------------------------------------------
def fig_old():
    s = svg_open("old — FedE v2")
    s += client_cards("old")
    s += module_frame("server")

    # clients -> server
    s += arrow(430, 460, 896, 460, GRAY, sw=1.8, mid="a-gray")
    s += txt(663, 448, "entity rows", size=9.5, fill=SOFT, anchor="middle")
    s += arrow(430, 390, 616, 390, RED, sw=1.4, dash="5,5", mid="a-red")
    s += line(510, 379, 522, 401, stroke=RED, sw=1.8)
    s += line(510, 401, 522, 379, stroke=RED, sw=1.8)
    s += txt(516, 376, "triples · relations", size=9, fill=RED,
             anchor="middle")

    # registry
    s += rect(620, 230, 260, 110, rx=10)
    s += txt(636, 256, "registry", size=11)
    s += chip(636, 270, 104, 26, "target", size=9, tfill=SOFT)
    s += chip(776, 270, 104, 26, "target_1", size=9, tfill=SOFT)
    s += txt(758, 289, "≠", size=14, fill=RED, anchor="middle", weight="bold")
    s += rect(636, 308, 104, 8, rx=4, fill="#e2e8f0", stroke="none")
    s += rect(776, 308, 104, 8, rx=4, fill="#e2e8f0", stroke="none")
    s += arrow(760, 456, 760, 346, LINE, sw=1.1, dash="4,4", mid="a-line")
    s += txt(772, 404, "register", size=9, fill=FAINT)

    # mean
    s += rect(900, 415, 220, 90, rx=10)
    s += txt(916, 441, "mean", size=11)
    s += dots(930, 461, n=5, gap=13, r=3.0, color=GRAY, fill="#e2e8f0")
    s += dots(930, 483, n=5, gap=13, r=3.0, color=GRAY, fill="#e2e8f0")
    s += f'<polygon points="1000,447 1052,447 1042,477 1010,477" ' \
         f'fill="{WHITE}" stroke="{BORDER}" stroke-width="1.1"/>'
    s += arrow(1052, 462, 1078, 462, LINE, sw=1.4, mid="a-line")
    s += dots(1086, 462, n=3, gap=13, r=3.0, color=GRAY, fill="#e2e8f0")

    # E_g
    s += rect(1180, 415, 240, 90, rx=10)
    s += txt(1196, 441, "E_g", size=11)
    s += matrix(1212, 457, cols=8, rows=3, gap=19, r=3.2, color=GRAY)
    s += arrow(1120, 460, 1176, 460, LINE, sw=1.6, mid="a-line")

    # broadcast back
    s += poly([(1300, 505), (1300, 610), (446, 610)], stroke=LINE, sw=1.5)
    s += arrow(446, 610, 436, 610, LINE, sw=1.5, mid="a-line")
    s += txt(900, 598, "broadcast", size=9.5, fill=SOFT, anchor="middle")

    # lexicon patch
    s += rect(620, 500, 260, 80, rx=10, dash="5,4")
    s += txt(636, 528, "lexicon", size=11, fill=SOFT)
    for i in range(3):
        s += rect(636 + i * 58, 544, 48, 24, rx=12)
    s += circ(846, 556, 12, fill=WHITE, stroke=GRAY, sw=1.0)
    s += txt(846, 560, "3", size=10, fill=GRAY, anchor="middle")

    return s + "</svg>"


# --------------------------------------------------------------------------
def fig_new():
    s = svg_open("current — kg-v3 · global_alignment")
    s += client_cards("new")
    s += module_frame("aligner")

    # clients -> aligner
    s += arrow(430, 350, 616, 350, BLUE, sw=1.8, mid="a-blue")
    s += txt(500, 338, "pooled facts", size=9.5, fill=SOFT, anchor="middle")
    s += txt(500, 366, "anchors + triples", size=8.5, fill=FAINT,
             anchor="middle")

    # encoder
    s += rect(620, 310, 190, 80, rx=10)
    s += txt(715, 358, "MiniLM (frozen)", size=10.5, anchor="middle")
    s += arrow(810, 350, 846, 350, LINE, sw=1.6, mid="a-line")
    s += rect(850, 310, 120, 80, rx=10)
    s += txt(910, 344, "head", size=10.5, anchor="middle")
    s += txt(910, 368, "entity · balance · entropy", size=8, fill=FAINT,
             anchor="middle")
    s += arrow(970, 350, 1002, 350, LINE, sw=1.6, mid="a-line")
    s += txt(986, 340, "q", size=9.5, fill=SOFT, anchor="middle", italic=True)

    # concept rows
    s += rect(1006, 280, 200, 130, rx=10)
    s += matrix(1046, 306, cols=7, rows=4, gap=20, r=3.4, color=SOFT)
    s += txt(1106, 386, "concepts K×d", size=9.5, fill=SOFT, anchor="middle")
    s += txt(1106, 402, "diversity · uniformity", size=8, fill=FAINT,
             anchor="middle")

    # relation scorer
    s += arrow(1050, 410, 1050, 466, LINE, sw=1.4, mid="a-line")
    s += arrow(1160, 410, 1160, 466, LINE, sw=1.4, mid="a-line")
    s += txt(1040, 444, "s", size=9.5, fill=SOFT, anchor="middle", italic=True)
    s += txt(1176, 444, "o", size=9.5, fill=SOFT, anchor="middle", italic=True)
    s += rect(1006, 470, 200, 66, rx=10)
    s += txt(1106, 498, "scorer", size=11, anchor="middle")
    s += txt(1106, 518, "relation", size=8.5, fill=FAINT, anchor="middle")
    s += arrow(1206, 503, 1272, 503, LINE, sw=1.6, mid="a-line")

    # fixed relation frame
    for k in (2, 1, 0):
        s += rect(1276 + k * 5, 445 + k * 5, 130, 84, rx=8)
    s += txt(1346, 560, "10 relations", size=9.5, fill=SOFT, anchor="middle")

    return s + "</svg>"


def main():
    (FIG / "fig_arch_old.svg").write_text(fig_old(), encoding="utf-8")
    (FIG / "fig_arch_new.svg").write_text(fig_new(), encoding="utf-8")
    print("wrote", FIG / "fig_arch_old.svg", "and", FIG / "fig_arch_new.svg")


if __name__ == "__main__":
    main()
