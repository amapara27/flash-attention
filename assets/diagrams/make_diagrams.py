"""README diagrams -> assets/diagrams/<name>_<light|dark>.svg

  dataflow      one K/V tile through the memory hierarchy (with the per-tile loop)
  verification  reference -> gate -> profile, with the FAIL path
  ladder        the optimisation stages, coloured by outcome
  overview      the README hero: the memory hierarchy (RTX 3060 Ti), FA2's loop order, and the measured result
                (layout after Dao et al. 2022, Fig. 1; bars from benchmarks/results/n_sweep.csv)

usage: python assets/diagrams/make_diagrams.py        (standard library only)
Palette matches benchmarks/make_charts.py: slate neutrals, gold = tensor cores / on chip, green = pass / faster, red = slower.
"""
import csv
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).parent
SWEEP = OUT.parents[1] / "benchmarks" / "results" / "n_sweep.csv"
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
    "gold": dict(fill="#e0a800", title="#0f172a", sub="#422006", label=("#8a6100", "#e3b341")),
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

    def arrow(self, a, b, label=None, accent="gold", dashed=False):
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

    def loop(self, a, b, label, accent="gold", start=0.5, end=0.5):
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
    d.node("qk", 2, 0, "mma.sync", "S = Q·Kᵀ on tensor cores", "gold")
    d.node("soft", 2, 1, "Online softmax", "m, ℓ, rescale · in registers")
    d.node("pv", 1, 1, "mma.sync", "O += P·V, P from registers", "gold")
    d.node("out", 0, 1, "O", "global memory, written once", "outline")
    d.arrow("in", "smem", "cp.async")
    d.arrow("smem", "qk", "fragments")
    d.arrow("qk", "soft")
    d.arrow("soft", "pv")
    d.arrow("pv", "out", "÷ ℓ")
    d.loop("pv", "smem", "next K/V tile")
    d.legend([(d.sw("outline"), "Global memory"), (d.sw("dark"), "On-chip: shared memory, registers"),
              (d.sw("gold"), "Tensor cores")])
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
        ("s1", 0, 0, "1 · Tiled", "3.43 ms · non-causal", "outline"),
        ("s2", 1, 0, "2 · Causal mask", "8.83 ms · 2.6× slower", "red"),
        ("s3", 2, 0, "3 · Tile skipping", "7.40 ms · 1.19×", "dark"),
        ("s4", 3, 0, "4 · Multi-head", "18.19 ms on 4 heads", "outline"),
        ("s5", 3, 1, "5 · S in registers", "4.60 ms · 3.95×", "dark"),
        ("s6", 2, 1, "6 · Warp partitioning", "5.11 ms · 0.90×", "red"),
        ("s7", 1, 1, "7 · fp16 storage", "3.83 ms · 1.33×", "dark"),
        ("s8", 1, 2, "8 · Double buffering", "2.86 ms · 1.34×", "dark"),
        ("s9", 2, 2, "9 · WMMA QKᵀ", "2.73 ms · 1.05×", "dark"),
        ("s10", 3, 2, "10 · mma.sync", "1.07 ms · 2.56×", "dark"),
        ("s11", 3, 3, "11 · Skip-aware prefetch", "1.01 ms · 1.06×", "dark"),
        ("s12", 2, 3, "12 · Diagonal-only mask", "0.995 ms · 1.01×", "dark"),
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


# ---------------------------------------------------------------- grid figures (cells, not nodes)
REG = {"light": ["#00b894", "#257de0", "#e0a800", "#6a4ce2"],      # registers 0..3, the charts' categorical order
       "dark": ["#00a888", "#338ced", "#c69210", "#9887ef"]}
GRID = {"light": dict(cell="#ffffff", line="#cbd5e1", ink="#0f172a", muted="#64748b", mate="#e2e8f0"),
        "dark": dict(cell="#111827", line="#334155", ink="#f8fafc", muted="#94a3b8", mate="#1e293b")}


def card(w, h, theme, body):
    t = THEMES[theme]
    return "\n".join([f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
                      f'font-family="{FONT}">', f'<rect width="{w}" height="{h}" rx="14" fill="{t["card"]}"/>']
                     + body + ["</svg>"])


def text(x, y, s, size, fill, anchor="start", weight="normal"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{escape(s)}</text>')


def cells(x0, y0, rows, cols, c, fn, theme):
    """grid of c-px cells; fn(r, col) -> (fill or None, label or '')"""
    g, out = GRID[theme], []
    for r in range(rows):
        for k in range(cols):
            fill, lab = fn(r, k)
            x, y = x0 + k * c, y0 + r * c
            out.append(f'<rect x="{x}" y="{y}" width="{c - 2}" height="{c - 2}" rx="3" fill="{fill or g["cell"]}" '
                       f'stroke="{g["line"]}" stroke-width="{0 if fill else 1}"/>')
            if lab:
                out.append(text(x + (c - 2) / 2, y + c / 2 + 3, lab, 9, "#ffffff", "middle", "bold"))
    return out


def overview(theme):
    """three panels: where the bytes live, how FA2 walks the tiles, and what it buys (time at N = 4096)"""
    g, t = GRID[theme], THEMES[theme]
    gold, green = ACCENTS["gold"]["fill"], ACCENTS["green"]["fill"]
    gold_ink = ACCENTS["gold"]["label"][0 if theme == "light" else 1]   # gold text readable on the card
    blue = REG[theme][1]
    W_, H_ = 1640, 560
    body = []
    # ---- panel 1: memory hierarchy
    sep1, sep2 = 570, 1210                               # panel dividers; titles centre in their panel
    c1, c2, c3 = sep1 / 2, (sep1 + sep2) / 2, (sep2 + W_) / 2
    body.append(text(c1, 52, "Where the bytes live", 15, g["ink"], "middle", "bold"))
    body.append(text(c1, 72, "RTX 3060 Ti", 12, g["muted"], "middle"))
    tiers = [(gold, "SRAM", "on chip", "~8 TB/s", "~4.9 MB · shared memory + L1"),
             (green, "GDDR6", "GPU memory", "448 GB/s", "8 GB"),
             (t["node"], "CPU DRAM", "over PCIe 4.0", "~32 GB/s", "system memory")]
    cx, top, tier_h = PAD + 176, 108, 118
    for i, (fill, name, where, bw, cap) in enumerate(tiers):
        y0, y1 = top + i * (tier_h + 8), top + i * (tier_h + 8) + tier_h
        slope = 0.52                                     # one triangle, apex at the top, sliced into tiers
        hw0, hw1 = slope * (y0 - top), slope * (y1 - top)
        body.append(f'<path d="M{cx - hw0},{y0} L{cx + hw0},{y0} L{cx + hw1},{y1} L{cx - hw1},{y1} Z" fill="{fill}"/>')
        ty = y0 + tier_h / 2 + (22 if i == 0 else 0)
        ink = ACCENTS["gold"]["title"] if fill == gold else "#ffffff"
        body.append(text(cx, ty - 2, name, 14, ink, "middle", "bold"))
        body.append(text(cx, ty + 16, where, 11, ink, "middle"))
        lx = cx + hw1 + 18
        body.append(f'<line x1="{cx + (hw0 + hw1) / 2 + 4}" y1="{y0 + tier_h / 2}" x2="{lx - 6}" y2="{y0 + tier_h / 2}" '
                    f'stroke="{g["line"]}" stroke-width="1.5"/>')
        body.append(text(lx, y0 + tier_h / 2 - 2, bw, 14, g["ink"], weight="bold"))
        body.append(text(lx, y0 + tier_h / 2 + 16, cap, 11.5, g["muted"]))
    body.append(f'<line x1="{sep1}" y1="40" x2="{sep1}" y2="{H_ - 40}" stroke="{g["line"]}" stroke-width="1"/>')
    # ---- panel 2: FA2 loop order
    x0 = sep1 + 40
    body.append(text(c2, 52, "How FlashAttention-2 walks the tiles", 15, g["ink"], "middle", "bold"))
    body.append(text(c2, 72, "Each thread block owns one Q block; K and V stream past it", 12, g["muted"], "middle"))
    bw_, bh_ = 26, 22

    def strip(x, y, n, horiz, hi, label, label_pos):
        out = []
        for i in range(n):
            xx, yy = (x + i * bw_, y) if horiz else (x, y + i * bh_)
            fill = gold if i == hi else t["out_fill"]
            out.append(f'<rect x="{xx}" y="{yy}" width="{bw_ - 3}" height="{bh_ - 3}" rx="3" fill="{fill}" '
                       f'stroke="{t["out_stroke"]}" stroke-width="1.2"/>')
        lx, ly, anchor = label_pos
        out.append(text(lx, ly, label, 12.5, g["ink"], anchor, "bold"))
        return out

    kx, ky = x0 + 150, 126
    body += strip(kx, ky, 10, True, 3, "Kᵀ: d × N", (kx - 10, ky + 15, "end"))
    body.append(f'<line x1="{kx}" y1="{ky - 12}" x2="{kx + 10 * bw_ - 6}" y2="{ky - 12}" stroke="{blue}" stroke-width="2" '
                f'marker-end="url(#head)"/>')
    body.append(text(kx + 5 * bw_, ky - 20, "inner loop: K / V tiles", 11.5, blue, "middle", "bold"))
    qx, qy = x0 + 40, 190
    body += strip(qx, qy, 10, False, 4, "Q: N × d", (qx + 12, qy - 10, "middle"))
    body.append(f'<line x1="{qx - 16}" y1="{qy}" x2="{qx - 16}" y2="{qy + 10 * bh_ - 6}" stroke="{gold}" stroke-width="2" '
                f'marker-end="url(#head)"/>')
    body.append(f'<text x="{qx - 26}" y="{qy + 5 * bh_}" font-size="11.5" fill="{gold_ink}" font-weight="bold" '
                f'text-anchor="middle" transform="rotate(-90 {qx - 26} {qy + 5 * bh_})">outer: one Q block per thread block</text>')
    vx = x0 + 500
    body += strip(vx, qy, 10, False, 3, "V: N × d", (vx + 12, qy - 10, "middle"))
    body.append(f'<line x1="{vx + 40}" y1="{qy}" x2="{vx + 40}" y2="{qy + 10 * bh_ - 6}" stroke="{blue}" stroke-width="2" '
                f'marker-end="url(#head)"/>')
    # fused block
    fx, fy, fw, fh = x0 + 180, 200, 230, 130
    body.append(f'<rect x="{fx - 14}" y="{fy - 14}" width="{fw + 28}" height="{fh + 28}" rx="14" fill="none" '
                f'stroke="{gold}" stroke-width="1.5" stroke-dasharray="6 4"/>')
    body.append(text(fx + fw + 10, fy - 20, "on chip", 11, gold_ink, "end", "bold"))
    body.append(f'<rect x="{fx}" y="{fy}" width="{fw}" height="{fh}" rx="12" fill="{t["node"]}"/>')
    for i, (line_, size, weight) in enumerate([("one fused step per tile", 13, "bold"), ("S = Q·Kᵀ  (tensor cores)", 11.5, "normal"),
                                               ("online softmax  (registers)", 11.5, "normal"),
                                               ("O += P·V  (tensor cores)", 11.5, "normal")]):
        body.append(text(fx + fw / 2, fy + 30 + i * 26, line_, size, t["title"] if i == 0 else t["sub"], "middle", weight))
    # tiles -> fused block
    for (x1, y1, x2, y2) in [(kx + 3 * bw_ + 10, ky + bh_, fx + fw / 2 - 20, fy - 16),
                             (qx + bw_, qy + 4 * bh_ + 9, fx - 16, fy + fh / 2),
                             (vx - 4, qy + 3 * bh_ + 9, fx + fw + 16, fy + fh / 2)]:
        body.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{t["arrow"]}" stroke-width="1.6" '
                    f'stroke-dasharray="5 4" marker-end="url(#head)"/>')
    ox, oy = kx, 440
    body += strip(ox, oy, 10, True, 4, "O: N × d", (ox - 10, oy + 15, "end"))
    body.append(f'<line x1="{fx + fw / 2}" y1="{fy + fh + 16}" x2="{ox + 4 * bw_ + 10}" y2="{oy - 6}" stroke="{t["arrow"]}" '
                f'stroke-width="1.8" marker-end="url(#head)"/>')
    body.append(text(ox + 4 * bw_ + 22, oy - 24, "written once, after the inner loop", 11.5, g["ink"], weight="bold"))
    # ---- panel 3: measured time at N = 4096 (from n_sweep.csv)
    body.append(f'<line x1="{sep2}" y1="40" x2="{sep2}" y2="{H_ - 40}" stroke="{g["line"]}" stroke-width="1"/>')
    x3 = sep2 + 40
    body.append(text(c3, 52, "What it buys", 15, g["ink"], "middle", "bold"))
    body.append(text(c3, 72, "Causal, fp16, 4 heads, d = 64, N = 4096", 12, g["muted"], "middle"))
    with open(SWEEP, newline="") as f:
        m = {r["impl"]: r for r in csv.DictReader(f) if r["N"] == "4096" and r["status"] == "ok"}
    bars = [("naive_pytorch", "Naive", "PyTorch", t["node"] if theme == "light" else "#475569"),
            ("ours", "This", "kernel", gold), ("sdpa_flash", "PyTorch", "SDPA (FA2)", blue)]
    base, max_h, bwid, gap = 430, 300, 72, 46
    top_ms = max(float(m[k]["ms"]) for k, *_ in bars)
    for i, (k, l1, l2, fill) in enumerate(bars):
        ms, mb = float(m[k]["ms"]), float(m[k]["peak_mb"])
        h = max(3, max_h * ms / top_ms)
        bx = x3 + 10 + i * (bwid + gap)
        body.append(f'<rect x="{bx}" y="{base - h}" width="{bwid}" height="{h}" rx="5" fill="{fill}"/>')
        body.append(text(bx + bwid / 2, base - h - 10, f"{ms:.2f} ms", 14, g["ink"], "middle", "bold"))
        body.append(text(bx + bwid / 2, base + 22, l1, 12, g["ink"], "middle", "bold"))
        body.append(text(bx + bwid / 2, base + 38, l2, 12, g["ink"], "middle", "bold"))
        body.append(text(bx + bwid / 2, base + 58, f"{mb:.0f} MB", 11.5, g["muted"], "middle"))
    body.append(f'<line x1="{x3}" y1="{base}" x2="{x3 + 20 + 3 * bwid + 2 * gap}" y2="{base}" stroke="{g["line"]}" '
                f'stroke-width="1.5"/>')
    body.append(text(x3, base + 84, "time per call · peak GPU memory", 11, g["muted"]))
    body.append(text(PAD, H_ - 18, "Layout after Dao et al., FlashAttention (2022), Fig. 1. Bandwidths are approximate "
                     "hardware figures for the RTX 3060 Ti; times are measured (benchmarks/n_sweep.py).", 11, g["muted"]))
    defs = (f'<defs><marker id="head" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="context-stroke"/></marker></defs>')
    return card(W_, H_, theme, [defs] + body)


def main():
    for name, fn in (("dataflow", dataflow), ("verification", verification), ("ladder", ladder),
                     ("overview", overview)):
        for theme in THEMES:
            (OUT / f"{name}_{theme}.svg").write_text(fn(theme))
    print("wrote", sorted(p.name for p in OUT.glob("*.svg")))


if __name__ == "__main__":
    main()
