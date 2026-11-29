"""Isolate the threshold rule from the choice of Stage 2: rules A (validation accuracy within 0.2 pp of Stage 2)
and B (best validation F1) applied with the same early-fusion Stage 2 as rule C. Stage 1 and early fusion are
refitted with the regularization chosen in the main run, so their predictions equal the main run's."""
import json, os, sys
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

import rev_experiments as R
from run_experiments import OUT, metrics, split


def main(name):
    df, S, E, K = R.load(name)
    y = df.label.values
    rows = []
    for s in range(10):
        tr, va, te = split(y, s)
        V = R.Views(df.title.values, S, E, K, tr)
        J = json.load(open(os.path.join(OUT, f"rev_{name}_random_seed{s}.json")))
        info = J["info"]
        X1, Xc = V.X1(), V.Xcat()
        p1 = R.LR(info["Stage 1 (L + S, linear) | param"]).fit(X1[tr], y[tr]).predict_proba(X1)[:, 1]
        p2 = R.LR(info["Early fusion (mean) + LR | param"]).fit(Xc[tr], y[tr]).predict_proba(Xc)[:, 1]
        z = np.load(os.path.join(OUT, f"rev_{name}_random_seed{s}.npz"))
        print("max diff vs stored", abs(z["Early_fusion_(mean)_+_LR"] - p2[te]).max(), abs(z["Stage_1_(L_+_S,_linear)"] - p1[te]).max())
        acc2 = accuracy_score(y[va], (p2[va] >= 0.5).astype(int))
        tA = 1.0
        for t in R.TAUS:
            if accuracy_score(y[va], (R.cascade(p1[va], p2[va], t)[0] >= 0.5).astype(int)) >= acc2 - 0.002:
                tA = float(t); break
        fv = [f1_score(y[va], (R.cascade(p1[va], p2[va], t)[0] >= 0.5).astype(int)) for t in R.TAUS]
        tB = float(R.TAUS[int(np.argmax(fv))])
        r = {}
        for k, t in (("A_ef", tA), ("B_ef", tB)):
            pc, rt = R.cascade(p1, p2, t)
            r[k] = {"tau": t, "routed": float(rt[te].mean()), "f1": metrics(y[te], pc[te])["f1"]}
        k2 = "HyFND-v2: Stage 2 = early fusion, OOF cost-aware rule"
        r["C"] = {"tau": info["cascades"][k2]["tau"], "routed": info["cascades"][k2]["routed_test"], "f1": J["metrics"][k2]["f1"]}
        r["EF"] = J["metrics"]["Early fusion (mean) + LR"]["f1"]; r["S1"] = J["metrics"]["Stage 1 (L + S, linear)"]["f1"]
        rows.append(r)
        print(name, s, r, flush=True)
    json.dump(rows, open(os.path.join(OUT, f"rule_iso_{name}.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
