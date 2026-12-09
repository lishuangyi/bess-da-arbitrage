"""README figures: two diagrams and three charts, each in a light and a dark variant.

    python tools/figures/make_figures.py   # docs/figures/<name>[-dark].svg and their HTML pages in docs/figures/src/

The charts read the small tables in docs/figures/data/ (written by tools/figures/data.py from the local replays), so
they can be redrawn from a clean checkout. The SVGs use system fonts only (no network), so GitHub renders them as
images; see docs/figures/README.md.
Standard library only.
"""
from __future__ import annotations

import csv
import html
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "docs" / "figures" / "data"
SRC = REPO / "docs" / "figures" / "src"

SANS = "Geist, system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "'Geist Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

THEMES = {
    "light": dict(paper="#ffffff", ink="#0f172a", muted="#475569", soft="#64748b", grid="#e2e8f0", rule="#cbd5e1",
                  rl="#ea580c", rl_fill="#fff1e6", data="#2563eb", data_fill="#eff6ff", plan="#7c3aed",
                  plan_fill="#f5f3ff", replay="#059669", replay_fill="#ecfdf5", ml="#0891b2", ml_fill="#ecfeff",
                  free="#7c3aed", fixed="#2563eb", inc="#64748b", band="#f1f5f9", heat="234,88,12"),
    "dark": dict(paper="#0d1117", ink="#e6edf3", muted="#9da7b3", soft="#8b949e", grid="#21262d", rule="#30363d",
                 rl="#fb923c", rl_fill="#2a1a0e", data="#60a5fa", data_fill="#0f1c2e", plan="#a78bfa",
                 plan_fill="#1b1530", replay="#34d399", replay_fill="#0c2119", ml="#22d3ee", ml_fill="#0b2229",
                 free="#a78bfa", fixed="#60a5fa", inc="#94a3b8", band="#161b22", heat="251,146,60"),
}


def esc(s: str) -> str:
    return html.escape(s, quote=True)


class Svg:
    def __init__(self, slug: str, w: int, h: int, title: str, desc: str, t: dict):
        self.slug, self.w, self.h, self.t = slug, w, h, t
        self.parts: list[str] = []
        self.head = (f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" role="img" '
                     f'aria-labelledby="{slug}-title {slug}-desc">\n<title id="{slug}-title">{esc(title)}</title>\n'
                     f'<desc id="{slug}-desc">{esc(desc)}</desc>\n<defs>\n'
                     + "".join(f'<marker id="arrow-{k}" markerWidth="9" markerHeight="7" refX="8" refY="3.5" '
                               f'orient="auto"><polygon points="0 0, 9 3.5, 0 7" fill="{t[k]}"/></marker>\n'
                               for k in ("muted", "rl", "data", "plan", "replay", "ml"))
                     + f'</defs>\n<rect width="100%" height="100%" fill="{t["paper"]}"/>\n')

    def add(self, s: str) -> None:
        self.parts.append(s)

    def text(self, x, y, s, size=12, fill=None, weight=400, anchor="start", mono=False, spacing=None, italic=False):
        ls = f' letter-spacing="{spacing}"' if spacing else ""
        st = ' font-style="italic"' if italic else ""
        self.add(f'<text x="{x}" y="{y}" fill="{fill or self.t["ink"]}" font-size="{size}" font-weight="{weight}" '
                 f'font-family="{MONO if mono else SANS}" text-anchor="{anchor}"{ls}{st}>{esc(s)}</text>\n')

    def label(self, cx, cy, s, color):
        """Arrow label on an opaque mask, centred at (cx, cy)."""
        w = round(len(s) * 6.6 + 12)
        self.add(f'<rect x="{cx - w / 2}" y="{cy - 9}" width="{w}" height="16" rx="2" fill="{self.t["paper"]}"/>\n')
        self.text(cx, cy + 3.5, s, 10.5, color, 500, "middle", True, "0.06em")

    def path(self, d, color, marker=True, dashed=False, width=1.6):
        da = ' stroke-dasharray="6,4"' if dashed else ""
        mk = f' marker-end="url(#arrow-{color})"' if marker else ""
        self.add(f'<path d="{d}" fill="none" stroke="{self.t[color]}" stroke-width="{width}"{da}{mk}/>\n')

    def node(self, x, y, w, h, role, tag, name, subs, dashed=False, focal=False):
        t = self.t
        stroke, fill = t[role], t[f"{role}_fill"]
        da = ' stroke-dasharray="6,4"' if dashed else ""
        sw = 2.4 if focal else 1.4
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{t["paper"]}"/>\n'
                 f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" '
                 f'stroke-width="{sw}"{da}/>\n')
        tw = round(len(tag) * 6.4 + 12)
        self.add(f'<rect x="{x + 10}" y="{y + 10}" width="{tw}" height="16" rx="2" fill="{stroke}"/>\n')
        self.text(x + 10 + tw / 2, y + 21.5, tag, 9.5, t["paper"], 600, "middle", True, "0.08em")
        self.text(x + w / 2, y + 48, name, 15, t["ink"], 650, "middle")
        for i, s in enumerate(subs):
            self.text(x + w / 2, y + 68 + 16 * i, s, 11.5, t["muted"], 400, "middle", True)

    def legend(self, y, items):
        """Bottom strip. items: (kind, color_key, text); kind box | line | dash | dashbox | cell."""
        t = self.t
        self.add(f'<line x1="24" y1="{y - 18}" x2="{self.w - 24}" y2="{y - 18}" stroke="{t["rule"]}" stroke-width="1"/>\n')
        widths = [34 + len(s) * 7.2 for _, _, s in items]
        x = (self.w - sum(widths) - 24 * (len(items) - 1)) / 2
        for (kind, key, s), wd in zip(items, widths):
            c = t[key]
            if kind in ("box", "dashbox"):
                da = ' stroke-dasharray="4,3"' if kind == "dashbox" else ""
                self.add(f'<rect x="{x}" y="{y - 8}" width="22" height="14" rx="3" fill="{t.get(key + "_fill", t["paper"])}" '
                         f'stroke="{c}" stroke-width="1.6"{da}/>\n')
            elif kind == "cell":
                self.add(f'<rect x="{x}" y="{y - 8}" width="22" height="14" rx="2" fill="rgba({t["heat"]},0.75)"/>\n')
            else:
                da = ' stroke-dasharray="6,4"' if kind == "dash" else ""
                self.add(f'<line x1="{x}" y1="{y - 1}" x2="{x + 24}" y2="{y - 1}" stroke="{c}" stroke-width="3"{da}/>\n')
            self.text(x + 32, y + 3.5, s, 12.5, t["ink"], 500)
            x += wd + 24

    def svg(self) -> str:
        return self.head + "".join(self.parts) + "</svg>\n"


def _lum(rgb) -> float:
    c = [v / 255 for v in rgb]
    c = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def text_on(t: dict, alpha: float) -> str:
    """Black-or-white label for a heat cell: the one with the higher contrast on the composited fill."""
    paper = [int(t["paper"][i:i + 2], 16) for i in (1, 3, 5)]
    heat = [int(v) for v in t["heat"].split(",")]
    bg = _lum([alpha * h + (1 - alpha) * p for h, p in zip(heat, paper)])
    on_black, on_white = (bg + 0.05) / 0.05, 1.05 / (bg + 0.05)
    return "#0f172a" if on_black >= on_white else "#ffffff"


def page(slug: str, title: str, s: Svg, t: dict) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{esc(title)}</title>
  <style>
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: {SANS}; background: {t['paper']}; color: {t['ink']}; padding: 2rem; }}
    .frame {{ max-width: {s.w + 40}px; margin: 0 auto; }}
    h1 {{ font-size: 1.4rem; font-weight: 600; margin-bottom: 1rem; }}
    .diagram-container {{ width: 100%; overflow-x: auto; }}
    svg {{ width: 100%; min-width: {s.w}px; display: block; }}
    @media print {{ .diagram-container {{ overflow-x: visible; }} svg {{ min-width: 0; }} }}
  </style>
</head>
<body>
  <div class="frame">
    <h1>{esc(title)}</h1>
    <div class="diagram-container">
{s.svg()}    </div>
  </div>
</body>
</html>
"""


# ---------------------------------------------------------------- diagrams

def architecture(t: dict, slug: str) -> tuple[str, Svg]:
    title = "System architecture"
    s = Svg(slug, 1024, 532, title, "Published market data feeds the price forecast and learned capacity bids; the "
            "FQI day-end value layer, fitted offline on one-day replays, sets each day's end level for the gate-order "
            "MILP; the plan is scored in a second-by-second delivery replay with realised data and a cash ledger.", t)
    A, B, C, D = (48, 184), (304, 200), (576, 192), (824, 176)
    top, mid, bot, h = 16, 168, 328, 96
    # arrows first
    s.path(f"M{A[0] + A[1]},{mid + 48} H{B[0] - 2}", "data")
    s.path(f"M{B[0] + B[1]},{mid + 48} H{C[0] - 2}", "ml")
    s.path(f"M{C[0] + C[1]},{mid + 48} H{D[0] - 2}", "plan")
    xd = D[0] + D[1] / 2
    s.path(f"M{xd},{top + h} V{mid - 2}", "data")
    s.label(xd + 52, (top + h + mid) / 2, "REALISED", t["data"])
    s.path(f"M{xd},{mid + h} V{bot - 2}", "replay")
    s.label(xd + 58, (mid + h + bot) / 2, "CASH FLOWS", t["replay"])
    xa = A[0] + A[1] / 2
    s.path(f"M{xa},{mid + h} V{bot - 2}", "data", dashed=True)
    s.label(xa + 56, (mid + h + bot) / 2, "PAST PRICES", t["data"])
    # realised data of past days into the reward cache, around the left margin
    s.path(f"M{D[0]},{top + 40} H{28} Q20,{top + 40} 20,{top + 48} V{bot + 48} Q20,{bot + 56} 28,{bot + 56} "
           f"H{A[0] - 2}", "data", dashed=True)
    s.label((B[0] + C[0] + C[1]) / 2, top + 22, "PAST REALISED DATA", t["data"])
    xg = (A[0] + A[1] + B[0]) / 2                           # gate-time state into the FQI layer
    s.path(f"M{A[0] + A[1]},{mid + 76} H{xg - 8} Q{xg},{mid + 76} {xg},{mid + 84} V{bot + 16} "
           f"Q{xg},{bot + 24} {xg + 8},{bot + 24} H{B[0] - 2}", "data")
    s.path(f"M{A[0] + A[1]},{bot + 72} H{B[0] - 2}", "rl", dashed=True)
    s.label(xg, bot + 88, "Q MODEL", t["rl"])
    xc = C[0] + C[1] / 2
    s.path(f"M{B[0] + B[1]},{bot + 48} H{xc - 8} Q{xc},{bot + 48} {xc},{bot + 40} V{mid + h + 2}", "rl", width=2.4)
    s.label((B[0] + B[1] + xc) / 2 - 4, bot + 30, "DAY-END TARGET", t["rl"])
    # nodes
    s.node(D[0], top, D[1], h, "data", "DATA", "Realised data", ["1 s frequency", "activations · ID-AEP"])
    s.node(A[0], mid, A[1], h, "data", "DATA", "Market data", ["DA · FCR · aFRR results", "published before gate"])
    s.node(B[0], mid, B[1], h, "ml", "ML", "Forecast & bids", ["XGBoost DA price", "aFRR capacity bids"])
    s.node(C[0], mid, C[1], h, "plan", "MILP", "Gate-order day plan", ["aFRR MW · DA schedule", "FCR share (3-market)"])
    s.node(D[0], mid, D[1], h, "replay", "REPLAY", "Delivery replay", ["1 s FCR · aFRR merit", "recovery 30 min ahead"])
    s.node(A[0], bot, A[1], h, "rl", "OFFLINE", "Reward cache + fit", ["7×7 grid plans", "replayed on past days"], dashed=True)
    s.node(B[0], bot, B[1], h, "rl", "RL", "FQI day-end value", ["picks 1 of 7 end levels", "from gate-time state"],
           focal=True)
    s.node(D[0], bot, D[1], h, "replay", "EVAL", "Ledger & evaluation", ["net EUR/day", "bootstrap · max-t"])
    s.text(C[0] + C[1] / 2, bot + 78, "three-market only: FCR share,", 11.5, t["soft"], 400, "middle", italic=True)
    s.text(C[0] + C[1] / 2, bot + 94, "net of delivery cost K per block", 11.5, t["soft"], 400, "middle", italic=True)
    s.legend(512, [("box", "data", "Market data"), ("box", "ml", "Learned forecasts"), ("box", "rl", "RL layer"),
                   ("box", "plan", "MILP planning"), ("box", "replay", "Replay & ledger"),
                   ("dashbox", "muted", "Offline / history")])
    return title, s


def fqi(t: dict, slug: str) -> tuple[str, Svg]:
    title = "How the FQI day-end value layer works"
    s = Svg(slug, 1000, 476, title, "Each delivery day the gate-time state is scored by the fitted Q model for seven "
            "day-end levels, the best level is chosen and the MILP plans the day to it; once a year the Q model is "
            "refitted by fitted Q iteration on one-day replays of a 7 by 7 grid of MILP plans.", t)
    y1, y2, h = 72, 268, 96
    N = [(24, 200), (288, 196), (548, 172), (784, 192)]
    s.text(24, y1 - 22, "EVERY DELIVERY DAY D, at the first gate", 11, t["soft"], 600, mono=True, spacing="0.12em")
    s.text(24, y2 - 22, "OFFLINE  ·  refit once a year on labels up to 31 Oct of the previous year", 11, t["soft"],
           600, mono=True, spacing="0.12em")
    keys = ["muted", "rl", "plan"]
    for i in range(3):
        x0 = N[i][0] + N[i][1]
        s.path(f"M{x0},{y1 + 48} H{N[i + 1][0] - 2}", keys[i], width=2.0 if i else 1.6)
    # next-day feedback above row 1
    xs, xe = N[3][0] + N[3][1] / 2, N[0][0] + N[0][1] / 2
    s.path(f"M{xs},{y1} V{y1 - 4} Q{xs},{y1 - 12} {xs - 8},{y1 - 12} H{xe + 8} Q{xe},{y1 - 12} {xe},{y1 - 4} V{y1 - 2}",
           "muted", dashed=True)
    s.text(xs - 8, y1 - 22, "chosen end level = next day's planned start", 11.5, t["muted"], 500, "end", True)
    T = [(24, 200), (288, 196), (548, 428)]
    for i in range(2):
        x0 = T[i][0] + T[i][1]
        s.path(f"M{x0},{y2 + 48} H{T[i + 1][0] - 2}", "rl", dashed=True)
        s.label((x0 + T[i + 1][0]) / 2, y2 + 30, ["PLANS", "REWARDS"][i], t["rl"])
    xq, xn = 640, N[1][0] + N[1][1] / 2
    s.path(f"M{xq},{y2} V{y2 - 36} Q{xq},{y2 - 44} {xq - 8},{y2 - 44} H{xn + 8} Q{xn},{y2 - 44} {xn},{y2 - 52} "
           f"V{y1 + h + 2}", "rl", width=2.0)
    s.label((xq + xn) / 2, y2 - 62, "FITTED Q MODEL", t["rl"])
    s.node(N[0][0], y1, N[0][1], h, "data", "STATE", "Gate-time state", ["start level · calendar",
                                                                          "7-day market means"])
    s.node(N[1][0], y1, N[1][1], h, "rl", "Q", "Q-value per level", ["ExtraTrees × 3 seeds", "mean of the seeds"],
           focal=True)
    s.node(N[2][0], y1, N[2][1], h, "rl", "ARGMAX", "Pick best level", ["0.15 … 1.85 MWh", "7 levels"])
    s.node(N[3][0], y1, N[3][1], h, "plan", "MILP", "Plan day D to it", ["start → chosen end", "then replayed"])
    s.node(T[0][0], y2, T[0][1], h, "plan", "MILP", "7×7 grid plans", ["every start × end", "level pair, each day"])
    s.node(T[1][0], y2, T[1][1], h, "replay", "REPLAY", "One-day replays", ["5 start gaps per plan", "replay cash"])
    s.node(T[2][0], y2, T[2][1], h, "rl", "FQI", "Fitted Q iteration",
           ["30 iterations · discount 0.9 · ExtraTrees", "target: r + 0.9 · Q(next day, best level)"], focal=True)
    s.text(500, y2 + h + 30, "reward = replay cash of the day + change of stored energy × mean price × 0.95", 11.5,
           t["soft"], 400, "middle", italic=True)
    s.text(500, y2 + h + 47, "next level picked at zero start gap, valued at the level nearest the actual gap; "
           "chain end: target r;  2023: fixed 1.00 MWh", 11.5, t["soft"], 400, "middle", italic=True)
    s.legend(456, [("box", "data", "Market state"), ("box", "rl", "RL (FQI)"), ("box", "plan", "MILP"),
                   ("box", "replay", "Replay"), ("dash", "muted", "Offline / next day")])
    return title, s


# ---------------------------------------------------------------- charts

def read(name: str) -> list[dict]:
    with open(DATA / name, newline="") as f:
        return list(csv.DictReader(f))


MODEL_NAME = {"two_market": "Two-market model  (aFRR + DA)", "three_market": "Three-market model  (FCR + aFRR + DA)"}


def axis_y(s: Svg, x0, x1, y0, y1, lo, hi, step, fmt, unit=None):
    t = s.t
    v = lo
    while v <= hi + 1e-9:
        y = y1 - (v - lo) / (hi - lo) * (y1 - y0)
        s.add(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="{t["grid"]}" stroke-width="1"/>\n')
        s.text(x0 - 8, y + 4, fmt(v), 11.5, t["muted"], 400, "end", True)
        v += step
    if unit:
        s.text(x0 - 8, y0 - 14, unit, 11, t["soft"], 500, "end", True)


def quarterly(t: dict, slug: str) -> tuple[str, Svg]:
    title = "Mean daily net revenue by quarter"
    rows = read("quarterly_net.csv")
    s = Svg(slug, 1000, 470, title, "Quarterly mean daily net revenue after delivery for the RL candidate, the fixed "
            "1.00 MWh day-end rule, the MILP without the RL layer and the incumbent rule, in both models.", t)
    qs = sorted({r["quarter"] for r in rows})
    series = defaultdict(dict)
    for r in rows:
        series[(r["model"], r["arm"])][r["quarter"]] = float(r["eur_day"])
    lo, hi, step = 100, 1100, 200
    arms = [("incumbent", "inc", False, 1.8), ("free_end", "free", False, 1.8), ("fixed_1mwh", "fixed", True, 2.2),
            ("rl", "rl", False, 3.2)]
    for p, model in enumerate(("two_market", "three_market")):
        x0, x1, y0, y1 = 80 + p * 480, 460 + p * 480, 60, 360
        s.text((x0 + x1) / 2, 30, MODEL_NAME[model], 14, t["ink"], 650, "middle")
        xq = lambda i: x0 + 8 + i * (x1 - x0 - 16) / (len(qs) - 1)
        # 2023: fallback year band
        s.add(f'<rect x="{x0}" y="{y0}" width="{xq(3) + 8 - x0:.1f}" height="{y1 - y0}" fill="{t["band"]}"/>\n')
        axis_y(s, x0, x1, y0, y1, lo, hi, step, lambda v: f"{v:.0f}", "EUR/day" if p == 0 else None)
        for i, q in enumerate(qs):
            if q.endswith("Q1"):
                s.add(f'<line x1="{xq(i):.1f}" y1="{y1}" x2="{xq(i):.1f}" y2="{y1 + 5}" stroke="{t["soft"]}"/>\n')
                s.text(xq(i) + 3, y1 + 20, q[:4], 11.5, t["muted"], 400, "start", True)
        for arm, key, dashed, wdt in arms:
            pts = [(xq(i), y1 - (series[(model, arm)][q] - lo) / (hi - lo) * (y1 - y0)) for i, q in enumerate(qs)]
            d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            da = ' stroke-dasharray="7,4"' if dashed else ""
            s.add(f'<path d="{d}" fill="none" stroke="{t[key]}" stroke-width="{wdt}" stroke-linejoin="round"{da}/>\n')
            if arm == "rl":
                for x, y in pts[:-1]:
                    s.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{t[key]}"/>\n')
                x, y = pts[-1]
                s.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{t["paper"]}" stroke="{t[key]}" stroke-width="2"/>\n')
    s.text(500, 398, "Shaded: 2023, the RL layer falls back to 1.00 MWh (no training labels yet).  2026 Q4 runs to "
           "22 November (hollow point).", 11.5, t["soft"], 400, "middle", italic=True)
    s.text(500, 415, "Recovery at ID-AEP, k = 0; 1,413 common replay days per model.", 11.5, t["soft"], 400,
           "middle", italic=True)
    s.legend(448, [("line", "rl", "RL candidate (FQI)"), ("dash", "fixed", "Fixed day end 1.00 MWh"),
                   ("line", "free", "MILP without the layer"), ("line", "inc", "Incumbent rule")])
    return title, s


def cumulative(t: dict, slug: str) -> tuple[str, Svg]:
    title = "Cumulative paired difference of the RL candidate"
    rows = read("cumulative_difference.csv")
    s = Svg(slug, 1000, 470, title, "Running sum of the daily net revenue difference between the RL candidate and "
            "two controls, the MILP without the layer and the fixed 1.00 MWh day-end rule, in both models.", t)
    import datetime as dt
    ser = defaultdict(list)
    for r in rows:
        ser[(r["model"], r["comparison"])].append((dt.date.fromisoformat(r["day"]), float(r["cum_keur"])))
    vals = [v for p in ser.values() for _, v in p]
    fb = {m: next(v for d, v in ser[(m, "vs_free_end")] if d == dt.date(2023, 12, 31)) for m in MODEL_NAME}
    lo, hi, step = -20, 45, 10
    lo = min(lo, (min(vals) // 10) * 10)
    hi = max(hi, (max(vals) // 10 + 1) * 10)
    d0, d1 = dt.date(2023, 1, 1), dt.date(2026, 12, 31)
    comps = [("vs_free_end", "free", "RL − MILP without the layer", False),
             ("vs_fixed_1mwh", "fixed", "RL − fixed 1.00 MWh", True)]
    for p, model in enumerate(("two_market", "three_market")):
        x0, x1, y0, y1 = 80 + p * 480, 440 + p * 480, 60, 360
        s.text((x0 + x1) / 2 + 20, 30, MODEL_NAME[model], 14, t["ink"], 650, "middle")
        xd = lambda d: x0 + (d - d0).days / (d1 - d0).days * (x1 - x0)
        yv = lambda v: y1 - (v - lo) / (hi - lo) * (y1 - y0)
        s.add(f'<rect x="{xd(dt.date(2026, 1, 1)):.1f}" y="{y0}" width="{x1 - xd(dt.date(2026, 1, 1)):.1f}" '
              f'height="{y1 - y0}" fill="{t["band"]}"/>\n')
        axis_y(s, x0, x1, y0, y1, lo, hi, step, lambda v: f"{v:+.0f}" if v else "0", "k EUR" if p == 0 else None)
        s.add(f'<line x1="{x0}" y1="{yv(0):.1f}" x2="{x1}" y2="{yv(0):.1f}" stroke="{t["muted"]}" stroke-width="1.4"/>\n')
        s.text(xd(dt.date(2026, 7, 1)), y0 + 16, "2026", 10.5, t["soft"], 600, "middle", True)
        for y in (2023, 2024, 2025, 2026):
            x = xd(dt.date(y, 1, 1))
            s.add(f'<line x1="{x:.1f}" y1="{y1}" x2="{x:.1f}" y2="{y1 + 5}" stroke="{t["soft"]}"/>\n')
            s.text(x + 3, y1 + 20, str(y), 11.5, t["muted"], 400, "start", True)
        for comp, key, _, dashed in comps:
            pts = [(xd(d0), yv(0))] + [(xd(d), yv(v)) for d, v in ser[(model, comp)]]
            dd = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            da = ' stroke-dasharray="7,4"' if dashed else ""
            s.add(f'<path d="{dd}" fill="none" stroke="{t[key]}" stroke-width="2.8" stroke-linejoin="round"{da}/>\n')
            x, y = pts[-1]
            v = ser[(model, comp)][-1][1]
            s.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{t[key]}"/>\n')
            s.text(x1 + 8, y + 4, f"{v:+.1f}", 12, t[key], 700, "start", True)
    s.text(500, 398, "Upward slope: the RL candidate earns more on those days.  Month-end points, last 2026-11-22; "
           "shaded: 2026.", 11.5, t["soft"], 400, "middle", italic=True)
    s.text(500, 415, f"2023 (fixed 1.00 MWh fallback) already adds {fb['two_market']:.1f} / {fb['three_market']:.1f} "
           "k EUR against the MILP without the layer.  Recovery at ID-AEP, k = 0.", 11.5, t["soft"], 400, "middle",
           italic=True)
    s.legend(448, [("line", "free", comps[0][2]), ("dash", "fixed", comps[1][2])])
    return title, s


def levels(t: dict, slug: str) -> tuple[str, Svg]:
    title = "Day-end levels chosen by the RL layer"
    rows = read("day_end_levels.csv")
    s = Svg(slug, 1000, 380, title, "Share of planned days per year on which the RL layer chose each of the seven "
            "day-end energy levels, in both models; 2023 is the fixed 1.00 MWh fallback.", t)
    lv = ["0.15", "0.30", "0.60", "1.00", "1.40", "1.70", "1.85"]
    cnt = defaultdict(lambda: defaultdict(int))
    for r in rows:
        cnt[(r["model"], int(r["year"]))][f'{float(r["end_level_mwh"]):.2f}'] += int(r["days"])
    cw, ch = 54, 44
    for p, model in enumerate(("two_market", "three_market")):
        x0, y0 = 76 + p * 488, 64
        s.text(x0 + 3.5 * cw, 30, MODEL_NAME[model], 14, t["ink"], 650, "middle")
        for j, l in enumerate(lv):
            s.text(x0 + j * cw + cw / 2, y0 - 10, l, 11.5, t["muted"], 500, "middle", True)
        for i, year in enumerate((2023, 2024, 2025, 2026)):
            c = cnt[(model, year)]
            n = sum(c.values())
            y = y0 + i * ch
            s.text(x0 - 10, y + ch / 2 + 4, str(year), 12, t["ink"], 600, "end", True)
            for j, l in enumerate(lv):
                share = c.get(l, 0) / n
                x = x0 + j * cw
                s.add(f'<rect x="{x + 2}" y="{y + 2}" width="{cw - 4}" height="{ch - 4}" rx="3" '
                      f'fill="rgba({t["heat"]},{0.06 + 0.9 * share:.3f})"/>\n')
                if share > 0:
                    col = text_on(t, 0.06 + 0.9 * share)
                    s.text(x + cw / 2, y + ch / 2 + 4.5, f"{100 * share:.0f}%" if share >= 0.005 else "<1%", 12, col,
                           600, "middle", True)
            s.text(x0 + 7 * cw + 8, y + ch / 2 + 4, f"{n} d", 11, t["soft"], 400, "start", True)
        s.text(x0 + 3.5 * cw, y0 + 4 * ch + 22, "day-end level (MWh)", 11.5, t["muted"], 500, "middle", True)
    s.text(500, 316, "2023: no training labels yet, fixed 1.00 MWh fallback.  The MILP without the layer ends at "
           "0.01-0.02 MWh on average.", 11.5, t["soft"], 400, "middle", italic=True)
    s.legend(360, [("cell", "rl", "share of the year's planned days")])
    return title, s


FIGURES = {"architecture": architecture, "fqi-layer": fqi, "quarterly-net": quarterly,
           "cumulative-difference": cumulative, "day-end-levels": levels}


def main() -> None:
    SRC.mkdir(parents=True, exist_ok=True)
    for name, fn in FIGURES.items():
        for theme, t in THEMES.items():
            slug = name if theme == "light" else f"{name}-dark"
            title, s = fn(t, slug)
            (SRC / f"{slug}.html").write_text(page(slug, title, s, t))
            (SRC.parent / f"{slug}.svg").write_text('<?xml version="1.0" encoding="UTF-8"?>\n' + s.svg())
    print(f"wrote {len(FIGURES) * len(THEMES)} figures: {SRC.parent}/*.svg (sources in {SRC})")


if __name__ == "__main__":
    main()
