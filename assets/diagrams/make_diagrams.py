"""README diagrams -> assets/diagrams/<name>_<light|dark>.svg

  dataflow      one K/V tile through the memory hierarchy (with the per-tile loop)
  verification  reference -> gate -> profile, with the FAIL path
  ladder        the optimisation stages, coloured by outcome

usage: python assets/diagrams/make_diagrams.py        (standard library only)
Palette matches benchmarks/make_charts.py: slate neutrals, orange = tensor cores, green = pass / faster, red = slower.
"""
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).parent
FONT = "DejaVu Sans, Verdana, Segoe UI, Helvetica, Arial, sans-serif"

THEMES = {
    "light": dict(card="#f8fafc", node="#1e293b", node_stroke="#1e293b", title="#ffffff", sub="#94a3b8",
                  out_fill="#ffffff", out_stroke="#1e293b", out_title="#0f172a", out_sub="#64748b",
                  arrow="#1e293b", legend="#475569"),
    "dark": dict(card="#0d1117", node="#1e293b", node_stroke="#334155", title="#f8fafc", sub="#94a3b8",
                 out_fill="#0d1117", out_stroke="#94a3b8", out_title="#f8fafc", out_sub="#94a3b8",
                 arrow="#cbd5e1", legend="#94a3b8"),
}
ACCENTS = {   # fill, title, subtitle, label text (light, dark)
    "orange": dict(fill="#f47230", title="#0f172a", sub="#431407", label=("#c2410c", "#fb923c")),
    "green": dict(fill="#16a34a", title="#ffffff", sub="#dcfce7", label=("#15803d", "#4ade80")),
    "red": dict(fill="#dc2626", title="#ffffff", sub="#fee2e2", label=("#b91c1c", "#f87171")),
}

W, H = 232, 72            # node size
GX, GY = 84, 78           # gaps between columns / rows (room for arrow labels)
PAD = 44                  # card padding
R = 12                    # corner radius


def pos(col, row):
    return PAD + col * (W + GX), PAD + row * (H + GY)


class Diagram:
    def __init__(self, cols, rows, theme):
        self.t = THEMES[theme]
        self.theme = theme
        self.cols, self.rows = cols, rows
        self.body = []
        self.nodes = {}
        self.legend_items = []

    # ---- nodes
    def node(self, key, col, row, title, sub, kind="dark"):
        x, y = pos(col, row)
        t = self.t
        if kind == "dark":
            fill, stroke, tc, sc, dash = t["node"], t["node_stroke"], t["title"], t["sub"], ""
        elif kind in ("outline", "wip"):
            fill, stroke, tc, sc = t["out_fill"], t["out_stroke"], t["out_title"], t["out_sub"]
            dash = ' stroke-dasharray="6 5"' if kind == "wip" else ""
        else:
            a = ACCENTS[kind]
            fill, stroke, tc, sc, dash = a["fill"], a["fill"], a["title"], a["sub"], ""
        self.body.append(f'<rect x="{x}" y="{y}" width="{W}" height="{H}" rx="{R}" fill="{fill}" '
                         f'stroke="{stroke}" stroke-width="2"{dash}/>')
        cx = x + W / 2
        self.body.append(f'<text x="{cx}" y="{y + 31}" text-anchor="middle" font-size="15" font-weight="700" '
                         f'fill="{tc}">{escape(title)}</text>')
        self.body.append(f'<text x="{cx}" y="{y + 52}" text-anchor="middle" font-size="12" fill="{sc}">'
                         f'{escape(sub)}</text>')
        self.nodes[key] = (x, y)

    # ---- edges
    def _label(self, x, y, text, color, anchor="middle"):
        self.body.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="12" font-weight="700" '
                         f'fill="{color}">{escape(text)}</text>')

    def label_color(self, accent):
        return ACCENTS[accent]["label"][0 if self.theme == "light" else 1]

    def arrow(self, a, b, label=None, accent="orange", dashed=False):
        (ax, ay), (bx, by) = self.nodes[a], self.nodes[b]
        dash = ' stroke-dasharray="5 5"' if dashed else ""
        if ay == by:                                     # same row: horizontal
            if bx > ax:
                x1, x2 = ax + W, bx - 6
            else:
                x1, x2 = ax, bx + W + 6
            y = ay + H / 2
            self.body.append(f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{self.t["arrow"]}" '
                             f'stroke-width="2"{dash} marker-end="url(#head)"/>')
            if label:
                self._label((x1 + x2) / 2, y - 9, label, self.label_color(accent))
        else:                                            # straight down
            x = ax + W / 2
            y1, y2 = ay + H, by - 6
            self.body.append(f'<line x1="{x}" y1="{y1}" x2="{x}" y2="{y2}" stroke="{self.t["arrow"]}" '
                             f'stroke-width="2"{dash} marker-end="url(#head)"/>')
            if label:
                self._label(x + 12, (y1 + y2) / 2 + 4, label, self.label_color(accent), anchor="start")

    def loop(self, a, b, label, accent="orange", start=0.5, end=0.5):
        """arrow from the top of node a (lower row) back up to the bottom of node b (upper row).
        Same column: straight up, label to the right. Otherwise: right-angled path with rounded corners,
        label above the horizontal run. start / end pick the attach points as a fraction of node width."""
        (ax, ay), (bx, by) = self.nodes[a], self.nodes[b]
        x1, y1 = ax + W * start, ay
        x2, y2 = bx + W * end, by + H + 6
        color = self.label_color(accent)
        stroke = f'stroke="{self.t["arrow"]}" stroke-width="2" fill="none" marker-end="url(#head)"'
        if abs(x1 - x2) < 1:
            self.body.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" {stroke}/>')
            self._label(x1 + 12, (y1 + y2) / 2 + 4, label, color, anchor="start")
            return
        my, r = (y1 + y2) / 2 + 4, 10
        sx = -1 if x2 < x1 else 1
        d = (f"M{x1},{y1} V{my + r} Q{x1},{my} {x1 + sx * r},{my} H{x2 - sx * r} "
             f"Q{x2},{my} {x2},{my - r} V{y2}")
        self.body.append(f'<path d="{d}" {stroke}/>')
        self._label((x1 + x2) / 2, my - 8, label, color)

    # ---- legend + output
    def legend(self, items):
        self.legend_items = items

    def svg(self):
        t = self.t
        width = PAD * 2 + self.cols * W + (self.cols - 1) * GX
        grid_h = self.rows * H + (self.rows - 1) * GY
        height = PAD * 2 + grid_h + (52 if self.legend_items else 0)
        parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                 f'viewBox="0 0 {width} {height}" font-family="{FONT}">',
                 '<defs><marker id="head" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
                 f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{t["arrow"]}"/></marker></defs>',
                 f'<rect width="{width}" height="{height}" rx="14" fill="{t["card"]}"/>']
        parts += self.body
        if self.legend_items:
            y = PAD + grid_h + 40
            x = width / 2 - sum(40 + 7.2 * len(lab) for _, lab in self.legend_items) / 2
            for swatch, lab in self.legend_items:
                fill, stroke, dash = swatch
                parts.append(f'<rect x="{x}" y="{y - 11}" width="14" height="14" rx="4" fill="{fill}" '
                             f'stroke="{stroke}" stroke-width="1.5"{dash}/>')
                parts.append(f'<text x="{x + 22}" y="{y + 1}" font-size="12.5" fill="{t["legend"]}">'
                             f'{escape(lab)}</text>')
                x += 40 + 7.2 * len(lab)
        parts.append("</svg>")
        return "\n".join(parts)

    # legend swatches in this theme
    def sw(self, kind):
        t = self.t
        if kind == "dark":
            return (t["node"], t["node_stroke"], "")
        if kind == "outline":
            return (t["out_fill"], t["out_stroke"], "")
        if kind == "wip":
            return (t["out_fill"], t["out_stroke"], ' stroke-dasharray="3 2"')
        a = ACCENTS[kind]
        return (a["fill"], a["fill"], "")


def dataflow(theme):
    d = Diagram(3, 2, theme)
    d.node("in", 0, 0, "Q, K, V", "global memory", "outline")
    d.node("smem", 1, 0, "Shared memory", "Qs once · Ks, Vs double-buffered")
    d.node("qk", 2, 0, "mma.sync", "S = Q·Kᵀ on tensor cores", "orange")
    d.node("soft", 2, 1, "Online softmax", "m, ℓ, rescale · in registers")
    d.node("pv", 1, 1, "mma.sync", "O += P·V, P from registers", "orange")
    d.node("out", 0, 1, "O", "global memory, written once", "outline")
    d.arrow("in", "smem", "cp.async")
    d.arrow("smem", "qk", "fragments")
    d.arrow("qk", "soft")
    d.arrow("soft", "pv")
    d.arrow("pv", "out", "÷ ℓ")
    d.loop("pv", "smem", "next K/V tile")
    d.legend([(d.sw("outline"), "Global memory"), (d.sw("dark"), "On-chip: shared memory, registers"),
              (d.sw("orange"), "Tensor cores")])
    return d.svg()


def verification(theme):
    d = Diagram(3, 2, theme)
    d.node("ref", 0, 0, "PyTorch reference", "tiled softmax, checked vs SDPA", "outline")
    d.node("trace", 1, 0, "Fixtures + traces", "dump_trace.py · per-tile state")
    d.node("fp64", 2, 0, "fp64 references", "make_refs.cu · CPU")
    d.node("gate", 2, 1, "Correctness gate", "run_gate.py · every stage × tile", "green")
    d.node("prof", 1, 1, "Profile", "run_ncu.py · 69 metrics, median of 5")
    d.node("res", 0, 1, "Results", "summary.csv · charts", "outline")
    d.arrow("ref", "trace")
    d.arrow("trace", "fp64")
    d.arrow("fp64", "gate")
    d.arrow("gate", "prof", "PASS", accent="green")
    d.arrow("prof", "res")
    d.loop("gate", "trace", "FAIL: diff the traces", accent="red", start=0.25, end=0.6)
    d.legend([(d.sw("outline"), "Inputs and outputs"), (d.sw("dark"), "Pipeline step"), (d.sw("green"), "The gate")])
    return d.svg()


def ladder(theme):
    d = Diagram(4, 4, theme)
    stages = [   # key, col, row, title, subtitle, kind
        ("s1", 0, 0, "1 · Tiled", "3.42 ms · non-causal", "outline"),
        ("s2", 1, 0, "2 · Causal mask", "8.82 ms · 0.39×", "red"),
        ("s3", 2, 0, "3 · Tile skipping", "7.39 ms · 1.19×", "dark"),
        ("s4", 3, 0, "4 · Multi-head", "18.20 ms on 4 heads", "outline"),
        ("s5", 3, 1, "5 · S in registers", "4.55 ms · 4.00×", "dark"),
        ("s6", 2, 1, "6 · Warp partitioning", "5.26 ms · 0.86×", "red"),
        ("s7", 1, 1, "7 · fp16 storage", "3.80 ms · 1.38×", "dark"),
        ("s8", 1, 2, "8 · Double buffering", "2.74 ms · 1.39×", "dark"),
        ("s9", 2, 2, "9 · WMMA QKᵀ", "2.66 ms · 1.03×", "dark"),
        ("s10", 3, 2, "10 · mma.sync", "both matmuls on tensor cores", "dark"),
        ("s11", 3, 3, "11 · Skip-aware prefetch", "masked tiles never loaded", "dark"),
        ("s12", 2, 3, "12 · Diagonal-only mask", "mask only where needed", "dark"),
        ("s13", 1, 3, "13 · ldmatrix", "work in progress", "wip"),
        ("s14", 0, 3, "14 · Swizzled smem", "work in progress", "wip"),
    ]
    for s in stages:
        d.node(*s)
    keys = [s[0] for s in stages]
    for a, b in zip(keys, keys[1:]):
        d.arrow(a, b)
    d.legend([(d.sw("dark"), "Faster"), (d.sw("red"), "Slower"), (d.sw("outline"), "Baseline"),
              (d.sw("wip"), "Work in progress")])
    return d.svg()


def main():
    for name, fn in (("dataflow", dataflow), ("verification", verification), ("ladder", ladder)):
        for theme in THEMES:
            (OUT / f"{name}_{theme}.svg").write_text(fn(theme))
    print("wrote", sorted(p.name for p in OUT.glob("*.svg")))


if __name__ == "__main__":
    main()
