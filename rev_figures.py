"""Figures for the revised manuscript (10 splits, HyFND-v2). Every number is read from the result files.
Writes PNG (300 dpi) to out/figures_rev/."""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score

import figures as F
from figures import (AQUA, AXIS, BLUE, GRID, INK, INK2, MUTED, ORANGE, OUT, REF, SEQ, VIOLET, W, DS, box, arrow)

FIG = os.path.join(OUT, "figures_rev")
os.makedirs(FIG, exist_ok=True)
V2 = "HyFND-v2: Stage 2 = early fusion, OOF cost-aware rule"
NAMES = ["politifact", "gossipcop"]
SUM = {n: json.load(open(os.path.join(OUT, f"rev_summary_{n}_random.json"))) for n in NAMES}
ISO = {n: json.load(open(os.path.join(OUT, f"rule_iso_{n}.json"))) for n in NAMES}
LAB = {"LR + TF-IDF": "LR + TF-IDF", "Linear SVM + TF-IDF": "Linear SVM + TF-IDF",
       "Naive Bayes + TF-IDF": "Naive Bayes + TF-IDF", "Random forest + TF-IDF": "Random forest + TF-IDF",
       "LR + stylistic features": "LR + stylistic", "RoBERTa mean + LR": "RoBERTa (mean) + LR",
       "RoBERTa CLS + LR": "RoBERTa ([CLS]) + LR", "Early fusion (mean) + LR": "Early fusion + LR",
       "Stacking without gate + LR": "Stacking (no gate)", "Stage 1 (L + S, linear)": "Stage 1 alone",
       "Gated fusion network (SVD-300)": "Gated fusion network", "HyFND-LGF (late gated fusion)": "HyFND-LGF (late gate)",
       "Cascade A: original (gated net, val-accuracy rule)": "Gated-network cascade", V2: "HyFND cascade"}


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def col(m):
    return BLUE if m == V2 else ORANGE if m.startswith("Early fusion") else VIOLET if m in ("Gated fusion network (SVD-300)", "HyFND-LGF (late gated fusion)") else MUTED


def fig01():
    fig, ax = plt.subplots(figsize=(W, 6.0))
    ax.set_xlim(0, 13.3); ax.set_ylim(0, 12); ax.axis("off")
    cx = 6.5
    box(ax, cx - 2.3, 10.9, 4.6, 0.8, "News headline")
    box(ax, cx - 2.3, 9.6, 4.6, 0.8, "Cleaning and deduplication")
    box(ax, cx - 3.4, 7.9, 6.8, 1.15, "Stage 1: fast linear classifier", ["logistic regression on sparse TF-IDF + stylistic features"])
    ax.add_patch(Polygon([[cx, 7.3], [cx + 1.75, 6.55], [cx, 5.8], [cx - 1.75, 6.55]], closed=True, fc="white", ec=AXIS, lw=0.9))
    ax.text(cx, 6.55, "confidence\nmax(p₁, 1 − p₁) ≥ τ ?", ha="center", va="center", fontsize=7.0, color=INK, linespacing=1.4)
    ax.text(cx - 1.95, 6.55, "τ: out-of-fold,\ncost-aware F1 rule", ha="right", va="center", fontsize=6.8, color=INK2, linespacing=1.3)
    ax.add_patch(FancyBboxPatch((0.3, 0.95), 12.35, 4.25, boxstyle="round,pad=0,rounding_size=0.15", fc="#f4f3ef", ec=AXIS, lw=0.9))
    ax.text(0.55, 4.9, "Stage 2: early fusion (only for routed headlines)", fontsize=8.0, fontweight="bold", color=INK, va="center")
    xs = [0.55, 4.6, 8.65]
    box(ax, xs[0], 3.25, 3.8, 1.2, "Lexical view", ["sparse TF-IDF, from Stage 1"])
    box(ax, xs[1], 3.25, 3.8, 1.2, "Stylistic view", ["16 features, z-scored"])
    box(ax, xs[2], 3.25, 3.8, 1.2, "Contextual view", ["RoBERTa-base, 768-d"], accent=True)
    box(ax, cx - 3.1, 1.95, 6.2, 0.85, "Concatenate the three views")
    box(ax, cx - 3.1, 1.12, 6.2, 0.6, "Logistic regression")
    box(ax, cx - 2.3, 0.05, 4.6, 0.7, "Final label: real or fake", accent=True)
    arrow(ax, cx, 10.9, cx, 10.4); arrow(ax, cx, 9.6, cx, 9.05); arrow(ax, cx, 7.9, cx, 7.3)
    arrow(ax, cx, 5.8, cx, 5.2, "no: route to Stage 2", lx=0.12)
    ax.plot([cx + 1.75, 12.95, 12.95], [6.55, 6.55, 0.4], color=MUTED, lw=1.0)
    arrow(ax, 12.95, 0.4, cx + 2.3, 0.4)
    ax.text(cx + 1.95, 6.78, "yes: label from Stage 1", fontsize=7.2, color=INK2)
    lc, rc = xs[0] + 1.9, xs[2] + 1.9
    ax.plot([lc, lc], [3.25, 2.375], color=MUTED, lw=1.0); arrow(ax, lc, 2.375, cx - 3.1, 2.375)
    ax.plot([rc, rc], [3.25, 2.375], color=MUTED, lw=1.0); arrow(ax, rc, 2.375, cx + 3.1, 2.375)
    arrow(ax, cx, 3.25, cx, 2.8); arrow(ax, cx, 1.95, cx, 1.72); arrow(ax, cx, 1.12, cx, 0.75)
    save(fig, "fig01_architecture")


def fig02():
    fig, ax = plt.subplots(figsize=(W, 7.0))
    ax.set_xlim(0, 14); ax.set_ylim(0, 14.0); ax.axis("off")
    lanes = [(11.75, 13.95, "Data"), (9.15, 11.55, "Features\n(fit on train)"),
             (3.45, 8.95, "Training and\nselection"), (0.0, 3.25, "Evaluation\n(test, ×10 splits)")]
    for y0, y1, t in lanes:
        ax.add_patch(FancyBboxPatch((0.05, y0), 13.9, y1 - y0, boxstyle="round,pad=0,rounding_size=0.15", fc="#f4f3ef", ec="none"))
        ax.text(0.55, (y0 + y1) / 2, t, fontsize=7.6, fontweight="bold", color=INK, va="center", ha="center", rotation=90, linespacing=1.3)
    X = [1.1, 5.4, 9.7]; BW = 3.9; C = [x + BW / 2 for x in X]
    box(ax, X[0], 12.0, BW, 1.65, "FakeNewsNet headlines", ["PolitiFact 1,056", "GossipCop 22,140"])
    box(ax, X[1], 12.0, BW, 1.65, "Clean and deduplicate", ["remove short, conflicting", "and duplicate headlines", "→ 949 / 20,274"])
    box(ax, X[2], 12.0, BW, 1.65, "Stratified splits", ["70 / 10 / 20 %", "ten seeds (0–9)"])
    arrow(ax, X[0] + BW, 12.82, X[1], 12.82); arrow(ax, X[1] + BW, 12.82, X[2], 12.82)
    box(ax, X[0], 9.4, BW, 1.65, "Lexical", ["word 1–2 + char 3–5 TF-IDF", "(≤ 50k each), sparse"])
    box(ax, X[1], 9.4, BW, 1.65, "Stylistic", ["16 headline features,", "z-scored"])
    box(ax, X[2], 9.4, BW, 1.65, "Contextual", ["frozen RoBERTa-base,", "mean-pooled, 768-d"])
    arrow(ax, C[2], 12.0, C[2], 11.05)
    box(ax, X[0], 6.3, BW, 2.15, "Baselines and analyses", ["LR, SVM, NB, RF, single", "view, stacking, gated", "network, LGF; val F1"])
    box(ax, X[1], 6.3, BW, 2.15, "Stage 1 (linear)", ["LR on sparse TF-IDF", "+ stylistic features;", "C chosen on val F1"])
    box(ax, X[2], 6.3, BW, 2.15, "Stage 2: early fusion", ["LR on TF-IDF + stylistic", "+ RoBERTa features;", "C chosen on val F1"], accent=True)
    box(ax, X[1], 3.75, 2 * BW + 0.4, 1.95, "Cascade threshold τ (no test data)",
        ["out-of-fold predictions (5 folds) on train + val;", "smallest τ with F1 within 0.1 pp of the best"])
    for c in C:
        arrow(ax, c, 9.4, c, 8.45)
    arrow(ax, C[1], 6.3, C[1], 5.7); arrow(ax, C[2], 6.3, C[2], 5.7)
    box(ax, X[0], 0.3, BW, 2.2, "Test metrics", ["accuracy, precision, recall,", "F1, macro-F1, ROC AUC,", "share routed to Stage 2"])
    box(ax, X[1], 0.3, BW, 2.2, "Significance", ["paired Wilcoxon test over", "10 splits; exact McNemar", "test per split"])
    box(ax, X[2], 0.3, BW, 2.2, "Further tests", ["chronological split, 5-seed", "cross-dataset, overlap and", "entity tests, timing (3 runs)"])
    arrow(ax, C[1], 3.75, C[1], 2.5); arrow(ax, C[0], 6.3, C[0], 2.5)
    arrow(ax, X[0] + BW, 1.4, X[1], 1.4); arrow(ax, X[1] + BW, 1.4, X[2], 1.4)
    save(fig, "fig02_workflow")


MAIN = ["LR + TF-IDF", "Linear SVM + TF-IDF", "Naive Bayes + TF-IDF", "Random forest + TF-IDF", "LR + stylistic features",
        "RoBERTa mean + LR", "RoBERTa CLS + LR", "Stacking without gate + LR", "Gated fusion network (SVD-300)",
        "HyFND-LGF (late gated fusion)", "Stage 1 (L + S, linear)", "Cascade A: original (gated net, val-accuracy rule)",
        "Early fusion (mean) + LR", V2]


def fig05():
    fig, axes = plt.subplots(1, 2, figsize=(W, 4.2), sharey=True)
    for ax, n in zip(axes, NAMES):
        M = SUM[n]["metrics"]; yy = np.arange(len(MAIN))[::-1]
        ax.axvline(M["LR + TF-IDF"]["f1"][0], color=AXIS, lw=0.9, zorder=1)
        for y_, m in zip(yy, MAIN):
            mu, sd = M[m]["f1"]
            ax.errorbar(mu, y_, xerr=sd, fmt="o", color=col(m), ms=5.2, elinewidth=1.3, capsize=0, zorder=3, mec="white", mew=0.8)
            ax.text(mu + sd + 0.6, y_, f"{mu:.1f}", va="center", fontsize=7.0, color=INK2)
        ax.set_yticks(yy); ax.set_yticklabels([LAB[m] for m in MAIN])
        ax.set_title(DS[n], loc="left")
        ax.grid(axis="y", visible=False)
        lo, hi = ax.get_xlim(); ax.set_xlim(lo, hi + 4)
    fig.supxlabel("F1, fake class (%), mean ± sd over 10 splits", fontsize=8.5, color=INK2)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig05_main_f1")


def npz(n):
    return np.load(os.path.join(OUT, f"rev_{n}_random_seed0.npz"))


def key(m):
    return m.replace(" ", "_")


def fig07():
    sets = [(V2, BLUE, "-"), ("Early fusion (mean) + LR", ORANGE, "-"), ("Stage 1 (L + S, linear)", REF, (0, (1, 1.6))),
            ("RoBERTa mean + LR", AQUA, "-"), ("Gated fusion network (SVD-300)", VIOLET, (0, (3, 2)))]
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.0), sharey=True)
    for ax, n in zip(axes, NAMES):
        z = npz(n); yt = z["y_te"]
        ax.plot([0, 1], [0, 1], color=AXIS, lw=0.8)
        for m, c, ls in sets:
            p = z[key(m)]; fpr, tpr, _ = roc_curve(yt, p)
            ax.plot(fpr, tpr, color=c, ls=ls, lw=1.5, label=f"{LAB[m]} ({100 * roc_auc_score(yt, p):.1f})")
        ax.set_title(f"{DS[n]} (split 0)", loc="left"); ax.set_xlabel("False positive rate")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect("equal")
        ax.legend(loc="lower right", fontsize=6.3, title="AUC (%)", title_fontsize=6.6, handlelength=2.2)
    axes[0].set_ylabel("True positive rate")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig07_roc")


def fig08():
    fig, axes = plt.subplots(2, 2, figsize=(W * 0.82, 4.6))
    cmap = LinearSegmentedColormap.from_list("seq", ["#f4f8fd"] + SEQ)
    out = {}
    for i, n in enumerate(NAMES):
        z = npz(n); yt = z["y_te"]
        for j, m in enumerate([V2, "Early fusion (mean) + LR"]):
            ax = axes[i, j]
            cm = confusion_matrix(yt, (z[key(m)] >= 0.5).astype(int), labels=[0, 1]); out[f"{n}|{m}"] = cm.tolist()
            frac = cm / cm.sum(axis=1, keepdims=True)
            ax.imshow(frac, cmap=cmap, vmin=0, vmax=1)
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, f"{cm[a, b]:,}\n({100 * frac[a, b]:.1f}%)", ha="center", va="center", fontsize=8,
                            color="white" if frac[a, b] > 0.55 else INK)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["real", "fake"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["real", "fake"])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f"{DS[n]}: {LAB[m]}", loc="left", fontsize=8.6)
            if i == 1: ax.set_xlabel("Predicted")
            if j == 0: ax.set_ylabel("Actual")
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    save(fig, "fig08_confusion")
    json.dump(out, open(os.path.join(FIG, "confusion_split0.json"), "w"))


def fig10():
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.9))
    for ax, n in zip(axes, NAMES):
        curves = SUM[n]["test_curves_v2"][V2]
        r = np.array([[c["routed"] for c in cu] for cu in curves]) * 100
        f = np.array([[c["f1"] for c in cu] for cu in curves]) * 100
        taus = [c["tau"] for c in curves[0]]
        for k in range(len(curves)):
            ax.plot(r[k], f[k], color=BLUE, lw=0.7, alpha=0.3)
        ax.plot(r.mean(0), f.mean(0), color=BLUE, lw=2.0, marker="o", ms=3.2, label="Cascade as τ varies (mean)")
        C = ISO[n]
        ax.scatter([100 * c["C"]["routed"] for c in C], [100 * c["C"]["f1"] for c in C], s=16, color="white", edgecolor=BLUE,
                   lw=1.1, zorder=4, label="τ chosen by the rule (each split)")
        ax.scatter([100 * np.mean([c["C"]["routed"] for c in C])], [100 * np.mean([c["C"]["f1"] for c in C])], s=60, marker="D",
                   color=BLUE, edgecolor="white", zorder=5, label="Chosen τ, mean")
        s1 = SUM[n]["metrics"]["Stage 1 (L + S, linear)"]["f1"][0]; ef = SUM[n]["metrics"]["Early fusion (mean) + LR"]["f1"][0]
        ax.axhline(s1, color=REF, lw=1.0, ls=(0, (1, 1.6)), label="Stage 1 alone")
        ax.axhline(ef, color=ORANGE, lw=1.0, label="Early fusion (100% routed)")
        ax.set_xlim(-3, 100); ax.set_title(DS[n], loc="left")
        ax.set_xlabel("Test headlines routed to Stage 2 (%)"); ax.set_ylabel("Test F1 (%)")
    axes[0].legend(loc="lower right", fontsize=6.2)
    fig.tight_layout(w_pad=3.0)
    save(fig, "fig10_cascade_tradeoff")


TIMING = [("LR + TF-IDF", "TF-IDF + LR", MUTED), ("Stage 1 (L + S, linear)", "Stage 1 alone", MUTED),
          ("Cascade A: original (gated net, val-accuracy rule)", "Gated-network cascade (0% routed)", MUTED),
          (V2, "HyFND cascade (2.7% routed)", BLUE),
          ("Gated fusion network (SVD-300)", "Gated fusion network", VIOLET),
          ("RoBERTa mean + LR", "RoBERTa (mean) + LR", AQUA), ("Early fusion (mean) + LR", "Early fusion + LR", ORANGE)]


def fig11():
    t = json.load(open(os.path.join(OUT, "rev_timing.json")))
    fig, ax = plt.subplots(figsize=(W, 2.6))
    yy = np.arange(len(TIMING))[::-1]
    for y_, (k, lab, c) in zip(yy, TIMING):
        v = t[k]["median_s"]
        ax.barh(y_, v - 0.05, color=c, height=0.55, left=0.05)
        ax.text(v * 1.2, y_, f"{v:.2f} s", va="center", fontsize=7.8, color=INK)
    ax.set_xscale("log"); ax.set_xlim(0.05, 3000)
    ax.set_yticks(yy); ax.set_yticklabels([r[1] for r in TIMING]); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Seconds per 1,000 GossipCop headlines from raw text, median of 3 runs (log scale)")
    fig.tight_layout()
    save(fig, "fig11_timing")


def within_auc(n, m, seeds=range(5)):
    return 100 * np.mean([json.load(open(os.path.join(OUT, f"rev_{n}_random_seed{s}.json")))["metrics"][m]["auc"] for s in seeds])


def fig12():
    ms = [("LR + TF-IDF", REF, "s", "-"), ("RoBERTa mean + LR", AQUA, "D", "-"), ("Early fusion (mean) + LR", ORANGE, "v", "-"),
          ("Gated fusion network (SVD-300)", VIOLET, "^", (0, (3, 2))), (V2, BLUE, "o", "-")]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.9), sharey=True)
    vals = {}
    for ax, (src, dst) in zip(axes, [("gossipcop", "politifact"), ("politifact", "gossipcop")]):
        cr = SUM[src]["cross"]
        for m, c, mk, ls in ms:
            a, (b, bs) = within_auc(src, m), cr[m]["auc"]
            vals[f"{src}->{dst}|{m}"] = (a, b, bs)
            ax.plot([0, 1], [a, b], color=c, lw=1.5, marker=mk, ms=5, mec="white", mew=0.8, ls=ls, label=LAB[m])
        ax.set_xticks([0, 1]); ax.set_xticklabels([f"Within {DS[src]}", f"Trained on {DS[src]},\ntested on {DS[dst]}"])
        ax.set_xlim(-0.2, 1.3); ax.set_title(f"{DS[src]} → {DS[dst]}", loc="left"); ax.grid(axis="x", visible=False)
        ax.axhline(50, color=AXIS, lw=0.8); ax.text(-0.18, 50.8, "chance", fontsize=7, color=MUTED)
    axes[0].set_ylabel("ROC AUC (%), mean of 5 seeds"); axes[0].set_ylim(45, 97)
    axes[1].legend(loc="upper right", fontsize=6.3)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig12_cross_dataset")
    json.dump(vals, open(os.path.join(FIG, "cross_vals.json"), "w"), indent=1)


def graphical_abstract():
    stats = json.load(open(os.path.join(OUT, "data_stats.json")))
    WW, HH = 13.28, 5.31
    fig = plt.figure(figsize=(WW, HH), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 26.56); ax.set_ylim(0, 10.62); ax.axis("off")

    def panel(x, w, title, num):
        ax.add_patch(FancyBboxPatch((x, 0.35), w, 8.75, boxstyle="round,pad=0,rounding_size=0.25", fc="#f6f5f1", ec="none"))
        ax.text(x + 0.35, 8.55, f"{num}  {title}", fontsize=13, fontweight="bold", color=INK, va="center")

    def bx(x, y, w, h, title, sub=None, accent=False, fs=11.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.18",
                                    fc="#eaf2fc" if accent else "white", ec=BLUE if accent else AXIS, lw=1.8 if accent else 1.1))
        ty = y + h / 2 + (0.22 if sub else 0)
        ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=INK)
        if sub:
            ax.text(x + w / 2, ty - 0.48, sub, ha="center", va="center", fontsize=fs - 2, color=INK2)

    def arr(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.6, mutation_scale=14, shrinkA=0, shrinkB=0))

    ax.text(0.4, 9.95, "HyFND: an efficient hybrid method for fake news detection", fontsize=17, fontweight="bold", color=INK, va="center")
    panel(0.3, 6.2, "Data", "1")
    bx(0.75, 6.0, 5.3, 1.6, "FakeNewsNet headlines")
    bx(0.75, 4.05, 2.55, 1.55, f"{stats['politifact']['final_total']:,}", "PolitiFact", fs=15)
    bx(3.5, 4.05, 2.55, 1.55, f"{stats['gossipcop']['final_total']:,}", "GossipCop", fs=15)
    ax.text(3.4, 3.4, "after cleaning and deduplication", ha="center", fontsize=9.5, color=INK2)
    bx(0.75, 1.0, 5.3, 1.75, "10 stratified splits", "70 / 10 / 20 % train / val / test", fs=11.5)
    arr(3.4, 6.0, 3.4, 5.6); arr(3.4, 4.05, 3.4, 3.65); arr(3.4, 3.15, 3.4, 2.75); arr(6.5, 4.8, 7.05, 4.8)
    panel(7.05, 9.15, "Method", "2")
    vx = [7.45, 10.35, 13.25]
    bx(vx[0], 6.6, 2.7, 1.35, "Lexical", "TF-IDF"); bx(vx[1], 6.6, 2.7, 1.35, "Stylistic", "16 features")
    bx(vx[2], 6.6, 2.7, 1.35, "Contextual", "frozen RoBERTa")
    bx(7.45, 4.45, 5.6, 1.35, "Stage 1: fast linear model", "lexical + stylistic", fs=11)
    for x in vx[:2]:
        arr(x + 1.35, 6.6, x + 1.35, 5.8)
    cx = 10.25
    ax.add_patch(Polygon([[cx, 4.2], [cx + 1.55, 3.35], [cx, 2.5], [cx - 1.55, 3.35]], closed=True, fc="white", ec=AXIS, lw=1.1))
    ax.text(cx, 3.35, "confident?\nmax(p, 1−p) ≥ τ", ha="center", va="center", fontsize=9.5, color=INK, linespacing=1.3)
    arr(cx, 4.45, cx, 4.2)
    bx(7.45, 0.75, 3.3, 1.2, "Label now", "most headlines", fs=10.5)
    ax.plot([cx - 1.55, 8.4], [3.35, 3.35], color=MUTED, lw=1.6); arr(8.4, 3.35, 8.4, 1.95)
    ax.text(7.75, 3.62, "yes", fontsize=9.5, color=INK2)
    bx(12.0, 0.75, 3.95, 1.95, "Stage 2: early fusion", "all three views, one LR", accent=True, fs=10.5)
    arr(cx + 1.55, 3.35, 13.97, 3.35); arr(13.97, 3.35, 13.97, 2.7)
    ax.text(12.1, 3.62, "no", fontsize=9.5, color=INK2)
    ax.plot([vx[2] + 1.35, vx[2] + 1.35], [6.6, 3.9], color=MUTED, lw=1.6, ls=(0, (2, 2)))
    ax.text(vx[2] + 1.55, 5.2, "only for\nuncertain\nheadlines", fontsize=9, color=INK2, va="center")
    arr(16.2, 4.8, 16.75, 4.8)
    panel(16.75, 9.5, "Measured results", "3")
    rp, rg = (100 * np.mean([c["C"]["routed"] for c in ISO[n]]) for n in NAMES)
    ax.text(17.15, 7.75, f"Transformer on {rg:.0f}–{rp:.0f}% of headlines", fontsize=15.5, fontweight="bold", color=BLUE, va="center")
    ax.text(17.15, 6.85, "same F1 as early fusion, which runs it on every headline;\n"
            "ahead of Stage 1 alone on 9 of 10 splits on both datasets", fontsize=9.5, color=INK2, va="center", linespacing=1.35)
    rows = [("TF-IDF + LR", "LR + TF-IDF", REF), ("Stage 1", "Stage 1 (L + S, linear)", MUTED),
            ("Early fusion", "Early fusion (mean) + LR", ORANGE), ("HyFND", V2, BLUE)]
    for k, (n, lab, x0) in enumerate([("politifact", "PolitiFact", 0.668), ("gossipcop", "GossipCop", 0.838)]):
        a = fig.add_axes([x0, 0.12, 0.135, 0.42]); M = SUM[n]["metrics"]
        vals = [M[m]["f1"][0] for _, m, _ in rows]; sds = [M[m]["f1"][1] for _, m, _ in rows]
        yy = np.arange(len(rows))[::-1]
        for y_, v, sd, (_, _, c) in zip(yy, vals, sds, rows):
            a.errorbar(v, y_, xerr=sd, fmt="o", color=c, ms=6, elinewidth=1.6, mec="white", mew=0.8)
            a.text(v + sd + 0.6, y_, f"{v:.1f}", va="center", fontsize=8.5, color=INK2)
        a.set_yticks(yy); a.set_yticklabels([r[0] for r in rows] if k == 0 else [], fontsize=8.5, color=INK2)
        lo = min(v - s for v, s in zip(vals, sds)); hi = max(v + s for v, s in zip(vals, sds))
        a.set_xlim(lo - 1.5, hi + 4.5); a.set_ylim(-0.6, len(rows) - 0.4)
        a.set_title(f"{lab}: F1 (%)", fontsize=9.5, loc="left", color=INK, fontweight="bold")
        a.tick_params(axis="x", labelsize=8, colors=INK2, length=0); a.tick_params(axis="y", length=0)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color(AXIS)
        a.grid(axis="x", color=GRID, lw=0.6); a.set_axisbelow(True)
    ax.text(17.15, 0.62, "Mean ± sd over 10 splits. Speed-ups depend on hardware and routing share.",
            fontsize=8.6, color=INK2, va="center")
    fig.savefig(os.path.join(FIG, "graphical_abstract.png"), dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    fig01(); fig02(); fig05(); fig07(); fig08(); fig10(); fig11(); fig12(); graphical_abstract()
    print(sorted(os.listdir(FIG)))
