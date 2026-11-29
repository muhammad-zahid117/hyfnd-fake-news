"""Publication figures for the HyFND paper, drawn only from the saved result files.
Writes PNG (300 dpi) and PDF to out/figures/."""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score

from features import STYLE_NAMES, style_matrix
from summarize import summarize

OUT = os.path.join(os.path.dirname(__file__), "out")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

# --- palette (validated slots 1-3 of the reference palette, light mode) and chrome
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
REF = "#52514e"  # neutral reference series (TF-IDF baseline)
SEQ = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
W = 6.5  # inches: AIP text width
DS = {"politifact": "PolitiFact", "gossipcop": "GossipCop"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "axes.labelsize": 8.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.fontsize": 8, "figure.facecolor": "white", "axes.facecolor": "white", "text.color": INK,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def R(name):
    return json.load(open(os.path.join(OUT, f"results_{name}.json")))


# ---------------------------------------------------------------- diagrams
def box(ax, x, y, w, h, title, lines=(), accent=False, tint=False, fs=7.4):
    fc = "#eaf2fc" if accent else ("#f4f3ef" if tint else "white")
    ec = BLUE if accent else AXIS
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=fc, ec=ec, lw=1.6 if accent else 0.9))
    n = len(lines)
    gap, step = 0.36, 0.28
    top = y + h / 2 + (gap + step * (n - 1)) / 2 if n else y + h / 2
    ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=fs + 0.4, fontweight="bold", color=INK)
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, top - gap - step * i, ln, ha="center", va="center", fontsize=fs - 0.6, color=INK2)


def arrow(ax, x0, y0, x1, y1, label=None, lx=0, ly=0, ha="left"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.0, mutation_scale=9, shrinkA=0, shrinkB=0))
    if label:
        ax.text((x0 + x1) / 2 + lx, (y0 + y1) / 2 + ly, label, fontsize=7.5, color=INK2, ha=ha, va="center")


def fig_architecture():
    fig, ax = plt.subplots(figsize=(W, 6.0))
    ax.set_xlim(0, 13.3); ax.set_ylim(0, 12); ax.axis("off")
    cx = 6.5
    box(ax, cx - 2.3, 10.9, 4.6, 0.8, "News headline")
    box(ax, cx - 2.3, 9.6, 4.6, 0.8, "Cleaning and deduplication")
    box(ax, cx - 3.4, 7.9, 6.8, 1.15, "Stage 1: fast linear classifier", ["Logistic regression on sparse TF-IDF + 16 stylistic features"])
    ax.add_patch(Polygon([[cx, 7.3], [cx + 1.75, 6.55], [cx, 5.8], [cx - 1.75, 6.55]], closed=True, fc="white", ec=AXIS, lw=0.9))
    ax.text(cx, 6.55, "confidence\nmax(p₁, 1 − p₁) ≥ τ ?", ha="center", va="center", fontsize=7.0, color=INK, linespacing=1.4)
    ax.add_patch(FancyBboxPatch((0.3, 0.95), 12.35, 4.25, boxstyle="round,pad=0,rounding_size=0.15", fc="#f4f3ef", ec=AXIS, lw=0.9))
    ax.text(0.55, 4.9, "Stage 2: gated fusion model", fontsize=8.0, fontweight="bold", color=INK, va="center")
    xs = [0.55, 4.6, 8.65]
    box(ax, xs[0], 3.25, 3.8, 1.2, "Lexical view x_L", ["TF-IDF → SVD (300-d)"])
    box(ax, xs[1], 3.25, 3.8, 1.2, "Stylistic view x_S", ["16 features, z-scored"])
    box(ax, xs[2], 3.25, 3.8, 1.2, "Contextual view x_C", ["RoBERTa-base, frozen (768-d)"])
    box(ax, cx - 3.1, 1.95, 6.2, 0.85, "Projection to d + softmax gate: z = Σ g_v h_v")
    box(ax, cx - 3.1, 1.12, 6.2, 0.6, "MLP classifier (d → d/2 → 2)")
    box(ax, cx - 2.3, 0.05, 4.6, 0.7, "Final label: real or fake", accent=True)
    arrow(ax, cx, 10.9, cx, 10.4); arrow(ax, cx, 9.6, cx, 9.05); arrow(ax, cx, 7.9, cx, 7.3)
    arrow(ax, cx, 5.8, cx, 5.2, "no: route to Stage 2", lx=0.12)
    # yes branch: right of the diamond, down the right margin, into the final box
    ax.plot([cx + 1.75, 12.95, 12.95], [6.55, 6.55, 0.4], color=MUTED, lw=1.0)
    arrow(ax, 12.95, 0.4, cx + 2.3, 0.4)
    ax.text(cx + 1.95, 6.78, "yes: label from Stage 1", fontsize=7.2, color=INK2)
    lc, rc = xs[0] + 1.9, xs[2] + 1.9
    ax.plot([lc, lc], [3.25, 2.375], color=MUTED, lw=1.0); arrow(ax, lc, 2.375, cx - 3.1, 2.375)
    ax.plot([rc, rc], [3.25, 2.375], color=MUTED, lw=1.0); arrow(ax, rc, 2.375, cx + 3.1, 2.375)
    arrow(ax, cx, 3.25, cx, 2.8)
    arrow(ax, cx, 1.95, cx, 1.72); arrow(ax, cx, 1.12, cx, 0.75)
    save(fig, "fig01_architecture")


def fig_workflow():
    fig, ax = plt.subplots(figsize=(W, 7.0))
    ax.set_xlim(0, 14); ax.set_ylim(0, 14.0); ax.axis("off")
    lanes = [(11.75, 13.95, "Data"), (9.15, 11.55, "Features\n(fit on train)"),
             (3.45, 8.95, "Training and\nselection (val)"), (0.0, 3.25, "Evaluation\n(test, ×5 splits)")]
    for y0, y1, t in lanes:
        ax.add_patch(FancyBboxPatch((0.05, y0), 13.9, y1 - y0, boxstyle="round,pad=0,rounding_size=0.15", fc="#f4f3ef", ec="none"))
        ax.text(0.55, (y0 + y1) / 2, t, fontsize=7.6, fontweight="bold", color=INK, va="center", ha="center",
                rotation=90, linespacing=1.3)
    X = [1.1, 5.4, 9.7]; BW = 3.9; C = [x + BW / 2 for x in X]
    # lane 1: data
    box(ax, X[0], 12.0, BW, 1.65, "FakeNewsNet headlines", ["PolitiFact 1,056", "GossipCop 22,140"])
    box(ax, X[1], 12.0, BW, 1.65, "Clean and deduplicate", ["drop <3-word, conflicting and", "duplicate → 949 / 20,274"])
    box(ax, X[2], 12.0, BW, 1.65, "Stratified splits", ["70 / 10 / 20 %", "five seeds (0–4)"])
    arrow(ax, X[0] + BW, 12.82, X[1], 12.82); arrow(ax, X[1] + BW, 12.82, X[2], 12.82)
    # lane 2: features
    box(ax, X[0], 9.4, BW, 1.65, "Lexical", ["word 1–2 + char 3–5 TF-IDF", "(≤ 50k each) → SVD-300"])
    box(ax, X[1], 9.4, BW, 1.65, "Stylistic", ["16 headline features,", "z-scored"])
    box(ax, X[2], 9.4, BW, 1.65, "Contextual", ["frozen RoBERTa-base,", "mean-pooled, 768-d"])
    arrow(ax, C[2], 12.0, C[2], 11.05)
    # lane 3: training and selection
    box(ax, X[0], 6.3, BW, 2.15, "Baselines", ["LR, SVM, NB, RF, single-view", "and early-fusion LR;", "C or α chosen on val F1"])
    box(ax, X[1], 6.3, BW, 2.15, "Stage 1 (linear)", ["LR on sparse TF-IDF", "+ stylistic features;", "C ∈ {0.25, 1, 4, 16} on val F1"])
    box(ax, X[2], 6.3, BW, 2.15, "Stage 2 fusion network", ["grid d ∈ {64, 256} × λ ∈ {1e-4, 1e-3}", "Adam, lr 1e-3, batch 64", "class-weighted CE, dropout 0.3"], accent=True)
    box(ax, X[2], 3.75, BW, 1.95, "Early stopping", ["keep the best val-F1 epoch;", "stop after 6 epochs", "without gain (max 60)"])
    box(ax, X[1], 3.75, BW, 1.95, "Cascade threshold τ", ["smallest τ in 0.50–1.00 with", "val accuracy within 0.2 pp", "of Stage 2 alone"])
    for c in C:
        arrow(ax, c, 9.4, c, 8.45)
    arrow(ax, C[2], 6.3, C[2], 5.7); arrow(ax, X[2], 4.72, X[1] + BW, 4.72); arrow(ax, C[1], 6.3, C[1], 5.7)
    # lane 4: evaluation
    box(ax, X[0], 0.3, BW, 2.2, "Test metrics", ["accuracy, precision, recall,", "F1, macro-F1, ROC AUC"])
    box(ax, X[1], 0.3, BW, 2.2, "Significance", ["exact McNemar test vs.", "every baseline, per split", "(α = 0.05)"])
    box(ax, X[2], 0.3, BW, 2.2, "Aggregate and extras", ["mean ± sd over 5 splits;", "timing and cross-dataset", "tests on split 0"])
    arrow(ax, C[1], 3.75, C[1], 2.5); arrow(ax, C[0], 6.3, C[0], 2.5)
    arrow(ax, X[0] + BW, 1.4, X[1], 1.4); arrow(ax, X[1] + BW, 1.4, X[2], 1.4)
    save(fig, "fig02_workflow")


# ---------------------------------------------------------------- data figures
def fig_dataset():
    st = json.load(open(os.path.join(OUT, "data_stats.json")))
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.1))
    for ax, n in zip(axes, ["politifact", "gossipcop"]):
        s = st[n]
        rows = [("Raw", s["raw_real"], s["raw_fake"]), ("Used", s["final_real"], s["final_fake"])]
        for i, (lab, r, f) in enumerate(rows):
            ax.barh(i, r, color=BLUE, height=0.55, edgecolor="white", linewidth=1.5, label="Real" if i == 0 else None)
            ax.barh(i, f, left=r, color=ORANGE, height=0.55, edgecolor="white", linewidth=1.5, label="Fake" if i == 0 else None)
            ax.text(r + f, i, f"  {r + f:,}  ({100 * f / (r + f):.0f}% fake)", va="center", fontsize=7.8, color=INK)
        ax.set_yticks([0, 1]); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
        ax.set_title(DS[n], loc="left"); ax.grid(axis="y", visible=False)
        ax.set_xlim(0, (s["raw_total"]) * 1.65); ax.set_xlabel("Headlines")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f"{v:,.0f}"))
    axes[0].legend(loc="lower right", ncol=2, bbox_to_anchor=(1.0, -0.02))
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig03_dataset")


def cohens_d(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else 0.0


def fig_style_effects():
    pretty = ["Words", "Characters", "Mean word length", "Type–token ratio", "Capitalized-word ratio",
              "All-caps-word ratio", "Exclamation marks", "Question marks", "Quotation marks", "Digit ratio",
              "Stop-word ratio", "1st/2nd-person pronouns", "Flesch reading ease", "Flesch–Kincaid grade",
              "VADER sentiment", "Colon or dash"]
    D = {}
    for n in ["politifact", "gossipcop"]:
        df = pd.read_csv(os.path.join(OUT, f"{n}_clean.csv"))
        S = style_matrix(df.title.tolist()); yv = df.label.values
        D[n] = np.array([cohens_d(S[yv == 1, j], S[yv == 0, j]) for j in range(S.shape[1])])
    order = np.argsort(-np.abs(D["gossipcop"]) - np.abs(D["politifact"]))[::-1]
    fig, ax = plt.subplots(figsize=(W, 4.2))
    yy = np.arange(len(order))
    ax.axvline(0, color=AXIS, lw=0.9)
    for k, (n, c, mk) in enumerate([("politifact", VIOLET, "o"), ("gossipcop", AQUA, "D")]):
        ax.scatter(D[n][order], yy + (0.14 if k == 0 else -0.14), s=26, color=c, marker=mk, zorder=3,
                   edgecolor="white", linewidth=0.8, label=DS[n])
    ax.set_yticks(yy); ax.set_yticklabels([pretty[j] for j in order])
    ax.set_xlabel("Cohen's d (fake − real); positive = higher in fake headlines")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    lim = np.max(np.abs(np.concatenate([D[n] for n in D]))) * 1.15
    ax.set_xlim(-lim, lim)
    fig.tight_layout()
    save(fig, "fig04_style_effects")
    return D, pretty


MAIN = ["LR + TF-IDF", "Linear SVM + TF-IDF", "Naive Bayes + TF-IDF", "Random forest + TF-IDF",
        "LR + stylistic features", "RoBERTa (frozen) + LR", "Concatenated features + LR",
        "HyFND full (L + S + C, gated)", "HyFND cascade"]
LABEL = {"HyFND full (L + S + C, gated)": "HyFND full (gated)", "Concatenated features + LR": "Early fusion (concat) + LR"}


def color_for(m):
    if m.startswith("HyFND"):
        return BLUE
    if m.startswith("Concatenated"):
        return ORANGE
    return MUTED


def dotplot(axes, rows, metric, xlabel, title_suffix=""):
    for ax, n in zip(axes, ["politifact", "gossipcop"]):
        df, _ = summarize(n); df = df.set_index("model")
        yy = np.arange(len(rows))[::-1]
        ref = df.loc["LR + TF-IDF", metric] if "LR + TF-IDF" in rows else None
        if ref is not None:
            ax.axvline(ref, color=AXIS, lw=0.9, zorder=1)
        for y_, m in zip(yy, rows):
            mu, sd = df.loc[m, metric], df.loc[m, metric + "_sd"]
            c = color_for(m)
            ax.errorbar(mu, y_, xerr=sd, fmt="o", color=c, ms=5.5, elinewidth=1.4, capsize=0, zorder=3,
                        mec="white", mew=0.8)
            ax.text(mu + sd + 0.6, y_, f"{mu:.1f}", va="center", fontsize=7.4, color=INK2)
        ax.set_yticks(yy); ax.set_yticklabels([LABEL.get(m, m) for m in rows])
        ax.set_title(DS[n] + title_suffix, loc="left"); ax.set_xlabel(xlabel); ax.grid(axis="y", visible=False)
    axes[1].set_yticklabels([])


def fig_main():
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.4), sharey=True)
    dotplot(axes, MAIN, "f1", "F1, fake class (%), mean ± sd over 5 splits")
    for ax in axes:
        lo, hi = ax.get_xlim(); ax.set_xlim(lo, hi + 4)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig05_main_f1")


def fig_ablation():
    rows = ["HyFND Stage 1 only (L + S, linear)", "Concatenation instead of gating", "w/o contextual view (L + S)",
            "w/o stylistic view (L + C)", "w/o lexical view (S + C)", "HyFND full (L + S + C, gated)"]
    lab = {"HyFND Stage 1 only (L + S, linear)": "Stage 1 (linear, sparse L + S)",
           "Concatenation instead of gating": "Concatenation instead of gate",
           "w/o contextual view (L + S)": "Without contextual view",
           "w/o stylistic view (L + C)": "Without stylistic view",
           "w/o lexical view (S + C)": "Without lexical view",
           "HyFND full (L + S + C, gated)": "Full network (L + S + C, gated)"}
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.6), sharey=True)
    for ax, n in zip(axes, ["politifact", "gossipcop"]):
        df, _ = summarize(n); df = df.set_index("model")
        yy = np.arange(len(rows))[::-1]
        full = df.loc["HyFND full (L + S + C, gated)", "f1"]
        ax.axvline(full, color=AXIS, lw=0.9)
        for y_, m in zip(yy, rows):
            mu, sd = df.loc[m, "f1"], df.loc[m, "f1_sd"]
            c = BLUE if m.startswith("HyFND full") else (ORANGE if m.startswith("HyFND Stage") else MUTED)
            ax.errorbar(mu, y_, xerr=sd, fmt="o", color=c, ms=5.5, elinewidth=1.4, capsize=0, mec="white", mew=0.8, zorder=3)
            ax.text(mu + sd + 0.4, y_, f"{mu:.1f}", va="center", fontsize=7.4, color=INK2)
        ax.set_yticks(yy); ax.set_yticklabels([lab[m] for m in rows])
        ax.set_title(DS[n], loc="left"); ax.set_xlabel("F1 (%), mean ± sd"); ax.grid(axis="y", visible=False)
        lo, hi = ax.get_xlim(); ax.set_xlim(lo, hi + 2.5)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig09_ablation")


def load_fd(n):
    z = np.load(os.path.join(OUT, f"figdata_{n}.npz"))
    return z, json.load(open(os.path.join(OUT, f"figdata_{n}.json")))


ROCSET = [("HyFND cascade", BLUE, "-"), ("HyFND full (L + S + C, gated)", BLUE, (0, (3, 2))),
          ("Concatenated features + LR", ORANGE, "-"), ("RoBERTa (frozen) + LR", AQUA, "-"),
          ("LR + TF-IDF", REF, (0, (1, 1.6)))]


def fig_roc():
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.0), sharey=True)
    for ax, n in zip(axes, ["politifact", "gossipcop"]):
        z, _ = load_fd(n); yt = z["y_test"]
        ax.plot([0, 1], [0, 1], color=AXIS, lw=0.8)
        for m, c, ls in ROCSET:
            p = z[m.replace(" ", "_")]
            fpr, tpr, _ = roc_curve(yt, p)
            ax.plot(fpr, tpr, color=c, ls=ls, lw=1.6, label=f"{LABEL.get(m, m)} ({100 * roc_auc_score(yt, p):.1f})")
        ax.set_title(f"{DS[n]} (split 0)", loc="left"); ax.set_xlabel("False positive rate")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect("equal")
        ax.legend(loc="lower right", fontsize=6.6, title="AUC (%)", title_fontsize=6.8, handlelength=2.2)
    axes[0].set_ylabel("True positive rate")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig06_roc")


def fig_confusion():
    fig, axes = plt.subplots(2, 2, figsize=(W * 0.82, 4.6))
    for i, n in enumerate(["politifact", "gossipcop"]):
        z, _ = load_fd(n); yt = z["y_test"]
        for j, m in enumerate(["HyFND cascade", "Concatenated features + LR"]):
            ax = axes[i, j]
            cm = confusion_matrix(yt, (z[m.replace(" ", "_")] >= 0.5).astype(int), labels=[0, 1])
            frac = cm / cm.sum(axis=1, keepdims=True)
            from matplotlib.colors import LinearSegmentedColormap
            cmap = LinearSegmentedColormap.from_list("seq", ["#f4f8fd"] + SEQ)
            ax.imshow(frac, cmap=cmap, vmin=0, vmax=1)
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, f"{cm[a, b]:,}\n({100 * frac[a, b]:.1f}%)", ha="center", va="center", fontsize=8,
                            color="white" if frac[a, b] > 0.55 else INK)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["real", "fake"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["real", "fake"])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f"{DS[n]}: {LABEL.get(m, m).replace(' + LR', '')}", loc="left", fontsize=8.6)
            if i == 1: ax.set_xlabel("Predicted")
            if j == 0: ax.set_ylabel("Actual")
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    save(fig, "fig07_confusion")


def fig_training():
    fig, axes = plt.subplots(2, 2, figsize=(W, 3.9), sharex="col")
    for i, n in enumerate(["politifact", "gossipcop"]):
        _, meta = load_fd(n); h = meta["history"]
        ep = [r["epoch"] for r in h]; loss = [r["train_loss"] for r in h]; vf = [100 * r["val_score"] for r in h]
        best = int(np.argmax(vf))
        a, b = axes[i, 0], axes[i, 1]
        a.plot(ep, loss, color=BLUE, lw=1.8, marker="o", ms=3.2)
        b.plot(ep, vf, color=BLUE, lw=1.8, marker="o", ms=3.2)
        for ax in (a, b):
            ax.axvline(ep[best], color=ORANGE, lw=1.1)
        b.annotate(f"best epoch {ep[best]}\nval F1 {vf[best]:.1f}%", xy=(ep[best], vf[best]),
                   xytext=(8, -18), textcoords="offset points", fontsize=7.2, color=INK2)
        cfg = meta["cfg"]
        a.set_title(f"{DS[n]}: training loss (d = {cfg['d']}, λ = {cfg['wd']:g})", loc="left", fontsize=8.6)
        b.set_title(f"{DS[n]}: validation F1 (%)", loc="left", fontsize=8.6)
        a.set_ylabel("Loss"); b.set_ylabel("F1 (%)")
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    fig.tight_layout(h_pad=1.0, w_pad=2.0)
    save(fig, "fig08_training")


def fig_cascade():
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.8), sharey=False)
    for ax, n in zip(axes, ["politifact", "gossipcop"]):
        res = R(n)
        curves = [res[s]["info"]["routing_curve_test"] for s in res]
        taus = [c["tau"] for c in curves[0]]
        r = np.array([[c["routed"] for c in cu] for cu in curves]) * 100
        a = np.array([[c["acc"] for c in cu] for cu in curves]) * 100
        for k in range(len(curves)):
            ax.plot(r[k], a[k], color=BLUE, lw=0.8, alpha=0.35)
        ax.plot(r.mean(0), a.mean(0), color=BLUE, lw=2.0, marker="o", ms=3.5, label="Cascade (mean of 5 splits)")
        for t_, x_, y_ in zip(taus, r.mean(0), a.mean(0)):
            if t_ in (0.5, 0.75, 0.9, 1.0):
                ax.annotate(f"τ={t_:.2f}", (x_, y_), xytext=(4, -10 if t_ != 1.0 else 6), textcoords="offset points", fontsize=7, color=INK2)
        s1 = np.mean([res[s]["metrics"]["HyFND Stage 1 only (L + S, linear)"]["acc"] for s in res]) * 100
        fu = np.mean([res[s]["metrics"]["HyFND full (L + S + C, gated)"]["acc"] for s in res]) * 100
        ax.axhline(s1, color=ORANGE, lw=1.1); ax.text(101, s1, " Stage 1\n only", fontsize=7, color=INK2, va="center")
        ax.axhline(fu, color=MUTED, lw=1.1); ax.text(101, fu, " Stage 2\n only", fontsize=7, color=INK2, va="center")
        ax.set_xlim(-3, 100); ax.set_title(DS[n], loc="left")
        ax.set_xlabel("Test headlines routed to Stage 2 (%)"); ax.set_ylabel("Test accuracy (%)")
    axes[0].legend(loc="lower left", fontsize=7)
    fig.tight_layout(w_pad=3.0)
    save(fig, "fig10_cascade_tradeoff")


def fig_timing():
    t = json.load(open(os.path.join(OUT, "results_extra.json")))["timing"]
    rows = [("LR + TF-IDF", t["LR + TF-IDF"], MUTED), ("HyFND Stage 1", t["HyFND Stage 1"], MUTED),
            ("HyFND cascade", t["HyFND cascade"], BLUE), ("HyFND full (no cascade)", t["HyFND full"], BLUE),
            ("RoBERTa (frozen) + LR", t["RoBERTa (frozen) + LR"], AQUA)]
    fig, ax = plt.subplots(figsize=(W, 2.2))
    yy = np.arange(len(rows))[::-1]
    for y_, (lab, v, c) in zip(yy, rows):
        ax.barh(y_, v, color=c, height=0.55, left=0.05)
        ax.text(v * 1.15, y_, f"{v:.2f} s", va="center", fontsize=7.8, color=INK)
    ax.set_xscale("log"); ax.set_xlim(0.05, 2000)
    ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in rows]); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Seconds per 1,000 GossipCop headlines, end to end on a 2-core CPU (log scale)")
    fig.tight_layout()
    save(fig, "fig11_timing")


def fig_cross():
    e = json.load(open(os.path.join(OUT, "results_extra.json")))["cross"]
    ms = [("LR + TF-IDF", "LR + TF-IDF", REF, "s"), ("RoBERTa (frozen) + LR", "RoBERTa (frozen) + LR", AQUA, "D"),
          ("HyFND full", "HyFND full (L + S + C, gated)", BLUE, "^"), ("HyFND cascade", "HyFND cascade", BLUE, "o")]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.9), sharey=True)
    for ax, (src, dst) in zip(axes, [("gossipcop", "politifact"), ("politifact", "gossipcop")]):
        res = R(src)["0"]["metrics"]
        for lab, key, c, mk in ms:
            a, b = 100 * res[key]["auc"], 100 * e[f"{src}->{dst}"][lab]["auc"]
            ax.plot([0, 1], [a, b], color=c, lw=1.6, marker=mk, ms=5, mec="white", mew=0.8,
                    ls="-" if lab != "HyFND full" else (0, (3, 2)), label=LABEL.get(key, key) if key != "HyFND full (L + S + C, gated)" else "HyFND full (gated)")
            ax.text(1.04, b, f"{b:.1f}", va="center", fontsize=7.2, color=INK2)
        ax.set_xticks([0, 1]); ax.set_xticklabels([f"Within {DS[src]}\n(split-0 test)", f"Trained on {DS[src]},\ntested on {DS[dst]}"])
        ax.set_xlim(-0.2, 1.3); ax.set_title(f"{DS[src]} → {DS[dst]}", loc="left"); ax.grid(axis="x", visible=False)
        ax.axhline(50, color=AXIS, lw=0.8); ax.text(-0.18, 50.8, "chance", fontsize=7, color=MUTED)
    axes[0].set_ylabel("ROC AUC (%)"); axes[0].set_ylim(45, 97)
    axes[1].legend(loc="upper right", fontsize=6.8)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig12_cross_dataset")


if __name__ == "__main__":
    fig_architecture(); fig_workflow(); fig_dataset()
    D, pretty = fig_style_effects()
    json.dump({n: dict(zip(pretty, map(float, v))) for n, v in D.items()}, open(os.path.join(FIG, "style_effects.json"), "w"), indent=1)
    fig_main(); fig_ablation(); fig_cascade(); fig_timing(); fig_cross()
    if os.path.exists(os.path.join(OUT, "figdata_gossipcop.npz")):
        fig_roc(); fig_confusion(); fig_training()
    print(sorted(os.listdir(FIG)))
