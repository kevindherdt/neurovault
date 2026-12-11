"""Regenerates docs/*.svg from the measured numbers below (no plotting libraries needed).

Numbers: the author's own vault (~61k chunks, 172 hand-written questions, recall@5), measured
with bench/run.py on 2026-12-11. The questions are private; the aggregate numbers are not.
"""
import os

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
N = 172
# name, recall@5, p50 ms, colour
ROWS = [
    ("Keywords only (BM25)", 132, 60, "#8b95a5"),
    ("Meaning only (vectors)", 126, 61, "#8b95a5"),
    ("Hybrid (default)", 142, 129, "#3b82f6"),
    ("Hybrid + reranker", 150, 951, "#10b981"),
]
FG = "#4b5563"
FONT = "font-family='-apple-system,Segoe UI,Helvetica,Arial,sans-serif'"


def bars():
    W, H, L, R, T, rowh = 760, 215, 200, 90, 50, 40
    s = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{H}' viewBox='0 0 {W} {H}' {FONT} font-size='14'>",
         f"<text x='4' y='24' font-size='16' font-weight='600' fill='{FG}'>Recall@5 on 172 real questions (higher is better)</text>"]
    for i, (name, r, ms, col) in enumerate(ROWS):
        y = T + i * rowh
        w = (W - L - R) * r / N
        s.append(f"<text x='{L - 10}' y='{y + 20}' text-anchor='end' fill='{FG}'>{name}</text>")
        s.append(f"<rect x='{L}' y='{y}' width='{w:.1f}' height='28' rx='4' fill='{col}'/>")
        s.append(f"<text x='{L + w + 8:.1f}' y='{y + 20}' fill='{FG}' font-weight='600'>{r}/{N}  ({100 * r / N:.0f}%)</text>")
    s.append("</svg>")
    return "\n".join(s)


def scatter():
    W, H, L, B, T, R = 760, 340, 70, 50, 50, 40
    xs = lambda ms: L + (W - L - R) * (ms ** 0.5) / (1000 ** 0.5)  # sqrt axis keeps the cheap end readable
    ys = lambda r: T + (H - T - B) * (1 - (r - 120) / 40)
    s = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{H}' viewBox='0 0 {W} {H}' {FONT} font-size='13'>",
         f"<text x='4' y='24' font-size='16' font-weight='600' fill='{FG}'>Accuracy vs. speed: each step up costs latency</text>"]
    for r in (120, 130, 140, 150, 160):
        s.append(f"<line x1='{L}' x2='{W - R}' y1='{ys(r):.0f}' y2='{ys(r):.0f}' stroke='{FG}' stroke-opacity='.2'/>"
                 f"<text x='{L - 8}' y='{ys(r) + 4:.0f}' text-anchor='end' fill='{FG}'>{r}</text>")
    for ms in (0, 100, 250, 500, 1000):
        s.append(f"<text x='{xs(ms):.0f}' y='{H - B + 22}' text-anchor='middle' fill='{FG}'>{ms} ms</text>")
    s.append(f"<text x='{(L + W - R) / 2:.0f}' y='{H - 6}' text-anchor='middle' fill='{FG}'>median query latency, CPU only (square-root scale)</text>")
    s.append(f"<text x='16' y='{(T + H - B) / 2:.0f}' transform='rotate(-90 16 {(T + H - B) / 2:.0f})' text-anchor='middle' fill='{FG}'>correct answers in top 5, of {N}</text>")
    pts = [(n, r, ms, c) for n, r, ms, c in ROWS]
    for n, r, ms, c in pts:
        dx, anchor = (12, "start") if ms < 500 else (-12, "end")
        dy = {"Keywords": -10, "Meaning": 20}.get(n.split()[0], 4)
        if n.startswith("Keywords"): dx, anchor = 12, "start"
        s.append(f"<circle cx='{xs(ms):.0f}' cy='{ys(r):.0f}' r='7' fill='{c}'/>"
                 f"<text x='{xs(ms) + dx:.0f}' y='{ys(r) + dy:.0f}' text-anchor='{anchor}' fill='{FG}'>{n}</text>")
    s.append("</svg>")
    return "\n".join(s)


os.makedirs(OUT, exist_ok=True)
open(os.path.join(OUT, "recall.svg"), "w").write(bars())
open(os.path.join(OUT, "tradeoff.svg"), "w").write(scatter())
print("wrote", OUT)
