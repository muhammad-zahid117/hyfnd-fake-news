"""Summaries of the revision runs: mean +/- sd over splits, cascades, significance, SVD study, calibration,
LGF gates, cross-dataset. Writes out/rev_summary_<dataset>.json and prints readable tables."""
import json, os, sys
import numpy as np
from scipy.stats import wilcoxon

OUT = os.path.join(os.path.dirname(__file__), "out")
V2 = "HyFND-v2: Stage 2 = early fusion, OOF cost-aware rule"


def load(name, tag="random", seeds=range(10)):
    return {s: json.load(open(os.path.join(OUT, f"rev_{name}_{tag}_seed{s}.json"))) for s in seeds
            if os.path.exists(os.path.join(OUT, f"rev_{name}_{tag}_seed{s}.json"))}


def ms(vals):
    v = 100 * np.array(vals, dtype=float)
    return [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0]


def summarize(name, tag="random", seeds=range(10)):
    R = load(name, tag, seeds)
    S = sorted(R)
    models = list(R[S[0]]["metrics"])
    out = {"n_splits": len(S), "metrics": {}, "cascades": {}, "sig": {}}
    for m in models:
        out["metrics"][m] = {met: ms([R[s]["metrics"][m][met] for s in S])
                             for met in ("acc", "prec", "rec", "f1", "macro_f1", "auc") if met in R[S[0]]["metrics"][m]}
    for c in R[S[0]]["info"]["cascades"]:
        out["cascades"][c] = {"tau": [R[s]["info"]["cascades"][c]["tau"] for s in S],
                              "routed": ms([R[s]["info"]["cascades"][c]["routed_test"] for s in S]),
                              "n_splits_routing_any": int(sum(R[s]["info"]["cascades"][c]["routed_test"] > 0 for s in S))}
    for m in models:  # paired comparison of the v2 cascade with every model across splits
        if m == V2:
            continue
        a = np.array([R[s]["metrics"][V2]["f1"] for s in S]); b = np.array([R[s]["metrics"][m]["f1"] for s in S])
        d = a - b
        p = float(wilcoxon(a, b).pvalue) if len(S) >= 6 and np.any(d != 0) else None
        mc = [R[s]["info"]["mcnemar_vs_v2"][m] for s in S]
        out["sig"][m] = {"mean_diff_f1_pp": float(100 * d.mean()), "v2_better_splits": int((d > 0).sum()),
                         "wilcoxon_p": p, "mcnemar_sig_v2_better": int(sum(x["p"] < 0.05 and x["v2_only_right"] > x["other_only_right"] for x in mc)),
                         "mcnemar_sig_v2_worse": int(sum(x["p"] < 0.05 and x["v2_only_right"] < x["other_only_right"] for x in mc))}
    i0 = R[S[0]]["info"]
    if "svd_study" in i0:
        SS = [s for s in S if "svd_study" in R[s]["info"]]
        out["svd_study"] = {d: ms([R[s]["info"]["svd_study"][d]["f1"] for s in SS]) for d in ("100", "300", "1000")}
        out["svd_study_n"] = len(SS)
        out["svd_explained_var"] = {d: float(np.mean([R[s]["info"]["svd_study_explained_var"][d] for s in SS])) for d in ("100", "300", "1000")}
    out["calibration"] = {k: float(np.mean([R[s]["info"]["calibration"][k] for s in S])) for k in i0["calibration"]}
    out["lgf_gates"] = {v: float(np.mean([R[s]["info"]["lgf"]["gate_test_mean"][v] for s in S])) for v in "LSC"}
    out["lgf_gates_by_class"] = {c: {v: float(np.mean([R[s]["info"]["lgf"]["gate_test_by_class"][c][v] for s in S])) for v in "LSC"} for c in "01"}
    out["gated_cfg"] = [R[s]["info"]["gated_cfg"] for s in S]
    XS = [s for s in S if "cross" in R[s]["info"]]
    if XS:
        ks = [k for k in R[XS[0]]["info"]["cross"] if k != "routed"]
        out["cross"] = {k: {met: ms([R[s]["info"]["cross"][k][met] for s in XS]) for met in ("f1", "auc", "macro_f1")} for k in ks}
        out["cross"]["routed"] = ms([R[s]["info"]["cross"]["routed"] for s in XS])
        out["cross_n"] = len(XS)
    out["test_curves_v2"] = {c: [R[s]["info"]["cascades"][c]["test_curve"] for s in S] for c in R[S[0]]["info"]["cascades"] if "test_curve" in R[S[0]]["info"]["cascades"][c]}
    return out


if __name__ == "__main__":
    name, tag = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "random")
    seeds = range(10) if tag == "random" else (range(1) if tag == "chrono" else range(5))
    o = summarize(name, tag, seeds)
    json.dump(o, open(os.path.join(OUT, f"rev_summary_{name}_{tag}.json"), "w"), indent=1)
    print(name, tag, "splits:", o["n_splits"])
    for m, v in o["metrics"].items():
        print(f"  {m[:55]:55s} " + " ".join(f"{k} {a:6.2f}±{b:4.2f}" for k, (a, b) in v.items()))
    for c, v in o["cascades"].items():
        print(f"  {c[:55]:55s} tau {v['tau']} routed {v['routed'][0]:.1f}±{v['routed'][1]:.1f} any {v['n_splits_routing_any']}")
    for m, v in o["sig"].items():
        print(f"  vs {m[:50]:50s} dF1 {v['mean_diff_f1_pp']:+.2f} better {v['v2_better_splits']}/{o['n_splits']} wilc {v['wilcoxon_p']} mcn+ {v['mcnemar_sig_v2_better']} mcn- {v['mcnemar_sig_v2_worse']}")
    for k in ("svd_study", "svd_explained_var", "calibration", "lgf_gates", "lgf_gates_by_class", "cross_n"):
        if k in o:
            print(" ", k, json.dumps(o[k]))
    if "cross" in o:
        for k, v in o["cross"].items():
            print("   cross", k[:50], v)
