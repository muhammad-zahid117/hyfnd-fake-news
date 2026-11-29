"""Build the paper's markdown tables straight from the result JSON files."""
import json, os
import numpy as np
from summarize import summarize

OUT = os.path.join(os.path.dirname(__file__), "out")
MAIN = ["LR + TF-IDF", "Linear SVM + TF-IDF", "Naive Bayes + TF-IDF", "Random forest + TF-IDF",
        "LR + stylistic features", "RoBERTa (frozen) + LR", "Concatenated features + LR",
        "HyFND full (L + S + C, gated)", "HyFND cascade"]
ABL = ["HyFND full (L + S + C, gated)", "w/o lexical view (S + C)", "w/o stylistic view (L + C)",
       "w/o contextual view (L + S)", "Concatenation instead of gating", "HyFND Stage 1 only (L + S, linear)"]


def cell(row, m):
    v = row.get(m)
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f"{v:.2f} ± {row[m + '_sd']:.2f}"


def table(name, models, mets, labels):
    df, _ = summarize(name)
    df = df.set_index("model")
    lines = ["| Model | " + " | ".join(labels) + " |", "| --- |" + " --- |" * len(labels)]
    best = {m: df.loc[models, m].max() for m in mets}
    for mod in models:
        r = df.loc[mod].to_dict()
        cells = []
        for m in mets:
            c = cell(r, m)
            if c != "–" and abs(r[m] - best[m]) < 1e-9:
                c = f"**{c}**"
            cells.append(c)
        lab = f"**{mod}**" if mod.startswith("HyFND") else mod
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def ablation():
    a, _ = summarize("politifact"); b, _ = summarize("gossipcop")
    a, b = a.set_index("model"), b.set_index("model")
    lines = ["| Variant | PolitiFact F1 (%) | GossipCop F1 (%) | GossipCop macro-F1 (%) |", "| --- | --- | --- | --- |"]
    for m in ABL:
        lines.append(f"| {m} | {cell(a.loc[m].to_dict(), 'f1')} | {cell(b.loc[m].to_dict(), 'f1')} | {cell(b.loc[m].to_dict(), 'macro_f1')} |")
    return "\n".join(lines)


def extras():
    e = json.load(open(os.path.join(OUT, "results_extra.json")))
    t = e["timing"]
    rows = [("LR + TF-IDF", t["LR + TF-IDF"]), ("HyFND Stage 1 (TF-IDF + stylistic)", t["HyFND Stage 1"]),
            ("RoBERTa (frozen) + LR", t["RoBERTa (frozen) + LR"]), ("HyFND full (no cascade)", t["HyFND full"]),
            ("HyFND cascade", t["HyFND cascade"])]
    ref = t["HyFND full"]
    lines = ["| Pipeline | Time per 1,000 headlines (s) | Speed-up vs. HyFND full |", "| --- | --- | --- |"]
    for k, v in rows:
        lines.append(f"| {k} | {v:.2f} | {ref / v:.0f}× |")
    cross = ["| Model | GossipCop → PolitiFact F1 (%) | GossipCop → PolitiFact AUC (%) | PolitiFact → GossipCop F1 (%) | PolitiFact → GossipCop AUC (%) |",
             "| --- | --- | --- | --- | --- |"]
    g2p, p2g = e["cross"]["gossipcop->politifact"], e["cross"]["politifact->gossipcop"]
    for k in ["LR + TF-IDF", "RoBERTa (frozen) + LR", "HyFND Stage 1", "HyFND full", "HyFND cascade"]:
        cross.append(f"| {k} | {100*g2p[k]['f1']:.2f} | {100*g2p[k]['auc']:.2f} | {100*p2g[k]['f1']:.2f} | {100*p2g[k]['auc']:.2f} |")
    return "\n".join(lines), "\n".join(cross), t, e


if __name__ == "__main__":
    print(table("politifact", MAIN, ["acc", "prec", "rec", "f1", "auc"],
                ["Acc (%)", "Precision (%)", "Recall (%)", "F1 (%)", "AUC (%)"]))
    print()
    print(table("gossipcop", MAIN, ["acc", "prec", "rec", "f1", "macro_f1", "auc"],
                ["Acc (%)", "Precision (%)", "Recall (%)", "F1 (%)", "Macro-F1 (%)", "AUC (%)"]))
    print()
    print(ablation())
    if os.path.exists(os.path.join(OUT, "results_extra.json")):
        tt, cr, t, e = extras()
        print(); print(tt); print(); print(cr); print(json.dumps(t)); print({k: v["routed"] for k, v in e["cross"].items()})
