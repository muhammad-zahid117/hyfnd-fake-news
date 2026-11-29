"""Graphical abstract: data -> method -> measured results. Every number is read from the result files."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

from figures import (AXIS, BLUE, FIG, GRID, INK, INK2, MUTED, ORANGE, OUT, REF, arrow)
from summarize import summarize

stats = json.load(open(os.path.join(OUT, "data_stats.json")))
timing = json.load(open(os.path.join(OUT, "results_extra.json")))["timing"]
S = {n: summarize(n)[0].set_index("model") for n in ["politifact", "gossipcop"]}
routes = []
for n in ["politifact", "gossipcop"]:
    R = json.load(open(os.path.join(OUT, f"results_{n}.json")))
    routes += [R[s]["info"]["routing_rate_test"] for s in R]
max_route = 100 * max(routes)
speedup = timing["HyFND full"] / timing["HyFND cascade"]

W, H = 13.28, 5.31  # inches: 2.5:1 landscape
fig = plt.figure(figsize=(W, H), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 26.56); ax.set_ylim(0, 10.62); ax.axis("off")


def panel(x, w, title, num):
    ax.add_patch(FancyBboxPatch((x, 0.35), w, 8.75, boxstyle="round,pad=0,rounding_size=0.25", fc="#f6f5f1", ec="none"))
    ax.text(x + 0.35, 8.55, f"{num}  {title}", fontsize=13, fontweight="bold", color=INK, va="center")


def box(x, y, w, h, title, sub=None, accent=False, fs=11.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.18",
                                fc="#eaf2fc" if accent else "white", ec=BLUE if accent else AXIS, lw=1.8 if accent else 1.1))
    ty = y + h / 2 + (0.22 if sub else 0)
    ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=INK)
    if sub:
        ax.text(x + w / 2, ty - 0.48, sub, ha="center", va="center", fontsize=fs - 2, color=INK2)


def arr(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.6, mutation_scale=14, shrinkA=0, shrinkB=0))


# title band
ax.text(0.4, 9.95, "HyFND: an efficient hybrid method for fake news detection", fontsize=17, fontweight="bold", color=INK, va="center")

# 1 data
panel(0.3, 6.2, "Data", "1")
box(0.75, 6.0, 5.3, 1.6, "FakeNewsNet headlines")
box(0.75, 4.05, 2.55, 1.55, f"{stats['politifact']['final_total']:,}", "PolitiFact", fs=15)
box(3.5, 4.05, 2.55, 1.55, f"{stats['gossipcop']['final_total']:,}", "GossipCop", fs=15)
ax.text(3.4, 3.4, "after cleaning and deduplication", ha="center", fontsize=9.5, color=INK2)
box(0.75, 1.0, 5.3, 1.75, "5 stratified splits", "70 / 10 / 20 % train / val / test", fs=11.5)
arr(3.4, 6.0, 3.4, 5.6); arr(3.4, 4.05, 3.4, 3.65); arr(3.4, 3.15, 3.4, 2.75)
arr(6.5, 4.8, 7.05, 4.8)

# 2 method
panel(7.05, 9.15, "Method", "2")
vx = [7.45, 10.35, 13.25]
box(vx[0], 6.6, 2.7, 1.35, "Lexical", "TF-IDF")
box(vx[1], 6.6, 2.7, 1.35, "Stylistic", "16 features")
box(vx[2], 6.6, 2.7, 1.35, "Contextual", "frozen RoBERTa")
box(7.45, 4.45, 5.6, 1.35, "Stage 1: fast linear model", "lexical + stylistic", fs=11)
for x in vx[:2]:
    arr(x + 1.35, 6.6, x + 1.35 if x + 1.35 < 13.05 else 12.9, 5.8)
cx = 10.25
ax.add_patch(Polygon([[cx, 4.2], [cx + 1.55, 3.35], [cx, 2.5], [cx - 1.55, 3.35]], closed=True, fc="white", ec=AXIS, lw=1.1))
ax.text(cx, 3.35, "confident?\nmax(p, 1−p) ≥ τ", ha="center", va="center", fontsize=9.5, color=INK, linespacing=1.3)
arr(cx, 4.45, cx, 4.2)
box(7.45, 0.75, 3.3, 1.2, "Label now", "most headlines", fs=10.5)
arr(cx - 1.55, 3.35, 9.1, 3.35); ax.plot([9.1, 9.1], [3.35, 1.95], color=MUTED, lw=1.6); arr(9.1, 2.1, 9.1, 1.95)
ax.text(8.0, 3.62, "yes", fontsize=9.5, color=INK2)
box(12.0, 0.75, 3.95, 1.95, "Stage 2: gated fusion", "all three views", accent=True, fs=10.5)
arr(cx + 1.55, 3.35, 13.97, 3.35); arr(13.97, 3.35, 13.97, 2.7)
ax.text(12.1, 3.62, "no", fontsize=9.5, color=INK2)
ax.plot([vx[2] + 1.35, vx[2] + 1.35], [6.6, 3.9], color=MUTED, lw=1.6, ls=(0, (2, 2)))
ax.text(vx[2] + 1.55, 5.2, "only for\nuncertain\nheadlines", fontsize=9, color=INK2, va="center")
arr(16.2, 4.8, 16.75, 4.8)

# 3 results
panel(16.75, 9.5, "Measured results", "3")
ax.text(17.15, 7.75, f"{speedup:.0f}× faster", fontsize=26, fontweight="bold", color=BLUE, va="center")
ax.text(17.15, 6.85, f"cascade {timing['HyFND cascade']:.2f} s vs full model {timing['HyFND full']:.0f} s per 1,000 headlines (2-core CPU);\n"
        f"transformer used for at most {max_route:.0f}% of test headlines", fontsize=9.5, color=INK2, va="center", linespacing=1.35)
rows = [("TF-IDF + LR", "LR + TF-IDF", REF), ("Early fusion + LR", "Concatenated features + LR", ORANGE),
        ("HyFND full (gated)", "HyFND full (L + S + C, gated)", MUTED), ("HyFND cascade", "HyFND cascade", BLUE)]
for k, (n, lab, x0) in enumerate([("politifact", "PolitiFact", 0.668), ("gossipcop", "GossipCop", 0.838)]):
    a = fig.add_axes([x0, 0.12, 0.135, 0.42])
    df = S[n]
    vals = [df.loc[m, "f1"] for _, m, _ in rows]
    sds = [df.loc[m, "f1_sd"] for _, m, _ in rows]
    yy = np.arange(len(rows))[::-1]
    for y_, v, sd, (_, _, c) in zip(yy, vals, sds, rows):
        a.errorbar(v, y_, xerr=sd, fmt="o", color=c, ms=6, elinewidth=1.6, mec="white", mew=0.8)
        a.text(v + sd + 0.6, y_, f"{v:.1f}", va="center", fontsize=8.5, color=INK2)
    a.set_yticks(yy)
    a.set_yticklabels([r[0] for r in rows] if k == 0 else [], fontsize=8.5, color=INK2)
    lo = min(v - s for v, s in zip(vals, sds)); hi = max(v + s for v, s in zip(vals, sds))
    a.set_xlim(lo - 1.5, hi + 4.5); a.set_ylim(-0.6, len(rows) - 0.4)
    a.set_title(f"{lab}: F1 (%)", fontsize=9.5, loc="left", color=INK, fontweight="bold")
    a.tick_params(axis="x", labelsize=8, colors=INK2, length=0); a.tick_params(axis="y", length=0)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a.spines[s].set_color(AXIS)
    a.grid(axis="x", color=GRID, lw=0.6); a.set_axisbelow(True)
ax.text(17.15, 0.62, "Cascade ties TF-IDF baselines; early fusion of all views gives the best F1 (mean ± sd, 5 splits).",
        fontsize=8.8, color=INK2, va="center")

for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, f"graphical_abstract.{ext}"), dpi=300, facecolor="white")
print("done", f"{speedup:.1f}", f"{max_route:.1f}")
