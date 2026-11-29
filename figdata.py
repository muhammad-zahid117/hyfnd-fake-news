"""Recompute split-0 test probabilities and fusion training histories for the figures,
and check that every recomputed score matches the stored results exactly."""
import json, os, sys
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from features import style_matrix
from fusion import GatedFusion
from run_experiments import OUT, build_views, f1_at_half, metrics, split, tune

LR = lambda C: LogisticRegression(C=C, class_weight="balanced", max_iter=3000, solver="liblinear")


def main(name, seed=0):
    df = pd.read_csv(os.path.join(OUT, f"{name}_clean.csv"))
    E = np.load(os.path.join(OUT, f"{name}_roberta.npy"))
    S_all = style_matrix(df.title.tolist())
    stored = json.load(open(os.path.join(OUT, f"results_{name}.json")))[str(seed)]
    titles, y = df.title.values, df.label.values
    tr, va, te = split(y, seed)
    lex, L_all, D, _ = build_views(titles, E, S_all, tr)
    P = {}
    m, _ = tune(LR, L_all[tr], y[tr], L_all[va], y[va], [0.25, 1, 4, 16]); P["LR + TF-IDF"] = m.predict_proba(L_all[te])[:, 1]
    m, _ = tune(LR, D["C"][tr], y[tr], D["C"][va], y[va], [0.01, 0.05, 0.25, 1]); P["RoBERTa (frozen) + LR"] = m.predict_proba(D["C"][te])[:, 1]
    X_cat = sparse.hstack([L_all, sparse.csr_matrix(D["S"]), sparse.csr_matrix(D["C"] / np.sqrt(768))]).tocsr()
    m, _ = tune(LR, X_cat[tr], y[tr], X_cat[va], y[va], [0.25, 1, 4, 16]); P["Concatenated features + LR"] = m.predict_proba(X_cat[te])[:, 1]
    X1 = sparse.hstack([L_all, sparse.csr_matrix(D["S"])]).tocsr()
    st1, _ = tune(LR, X1[tr], y[tr], X1[va], y[va], [0.25, 1, 4, 16]); p1 = st1.predict_proba(X1)[:, 1]
    P["HyFND Stage 1 only (L + S, linear)"] = p1[te]
    cfg = stored["info"]["HyFND full (L + S + C, gated)"]
    net = GatedFusion({v: D[v].shape[1] for v in "LSC"}, d=cfg["d"], hidden=cfg["d"] // 2, wd=cfg["wd"], seed=seed)
    net.track_loss = True
    net.fit({v: D[v][tr] for v in "LSC"}, y[tr], {v: D[v][va] for v in "LSC"}, y[va], f1_at_half)
    pf, g = net.predict_proba({v: D[v] for v in "LSC"})
    P["HyFND full (L + S + C, gated)"] = pf[te]
    tau = stored["info"]["tau"]
    route = np.maximum(p1[te], 1 - p1[te]) < tau
    P["HyFND cascade"] = np.where(route, pf[te], p1[te])
    check = {}
    for k, p in P.items():
        a, b = metrics(y[te], p)["f1"], stored["metrics"][k]["f1"]
        check[k] = (round(a, 6), round(b, 6), abs(a - b) < 1e-9)
    print(name, json.dumps(check, indent=0), flush=True)
    assert all(c[2] for c in check.values()), "recomputed scores differ from stored results"
    np.savez(os.path.join(OUT, f"figdata_{name}.npz"), y_test=y[te], gates_test=g[te],
             **{k.replace(" ", "_"): v for k, v in P.items()})
    json.dump({"history": net.history, "cfg": cfg, "tau": tau, "n_train": len(tr), "n_val": len(va), "n_test": len(te)},
              open(os.path.join(OUT, f"figdata_{name}.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
