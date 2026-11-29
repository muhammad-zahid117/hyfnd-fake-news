"""All experiments for HyFND on FakeNewsNet headlines: baselines, HyFND (full + cascade), ablations,
5 stratified 70/10/20 splits per dataset. Writes out/results_<dataset>.json."""
import json, os, sys, time
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import binomtest
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from features import Lexical, style_matrix
from fusion import GatedFusion

OUT = os.path.join(os.path.dirname(__file__), "out")
SEEDS = [0, 1, 2, 3, 4]
SVD_DIM = 300
FUSION_GRID = [(64, 1e-4), (64, 1e-3), (256, 1e-4), (256, 1e-3)]  # (projection size d, weight decay)


def metrics(y, prob=None, pred=None):
    pred = (prob >= 0.5).astype(int) if pred is None else pred
    r = dict(acc=accuracy_score(y, pred), prec=precision_score(y, pred, zero_division=0),
             rec=recall_score(y, pred), f1=f1_score(y, pred), macro_f1=f1_score(y, pred, average="macro"))
    if prob is not None:
        r["auc"] = roc_auc_score(y, prob)
    return {k: float(v) for k, v in r.items()}


def f1_at_half(y, p):
    return f1_score(y, (p >= 0.5).astype(int))


def tune(make, Xtr, ytr, Xva, yva, grid, proba=True):
    """Pick the hyper-parameter with best validation F1 (fake class)."""
    best = (-1, None, None)
    for g in grid:
        m = make(g).fit(Xtr, ytr)
        p = m.predict_proba(Xva)[:, 1] if proba else (m.decision_function(Xva) > 0).astype(float)
        s = f1_at_half(yva, p)
        if s > best[0]:
            best = (s, g, m)
    return best[2], best[1]


def split(y, seed):
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.20, stratify=y, random_state=seed)
    tr, va = train_test_split(tr, test_size=0.125, stratify=y[tr], random_state=seed)  # 70/10/20
    return tr, va, te


def build_views(titles, E, S_all, tr):
    lex = Lexical()
    Ltr = lex.fit_transform(titles[tr])
    L_all = lex.transform(titles)
    svd = TruncatedSVD(SVD_DIM, random_state=0).fit(Ltr)
    sc_L = StandardScaler().fit(svd.transform(Ltr))
    sc_S = StandardScaler().fit(S_all[tr])
    sc_C = StandardScaler().fit(E[tr])
    dense = {"L": sc_L.transform(svd.transform(L_all)), "S": sc_S.transform(S_all), "C": sc_C.transform(E)}
    return lex, L_all, dense, (svd, sc_L, sc_S, sc_C)


def run_seed(name, df, E, S_all, seed, log):
    titles, y = df.title.values, df.label.values
    tr, va, te = split(y, seed)
    lex, L_all, D, _ = build_views(titles, E, S_all, tr)
    W_all = lex.word(titles)
    res, preds, info = {}, {}, {}

    def record(key, prob=None, pred=None):
        res[key] = metrics(y[te], prob, pred)
        preds[key] = (pred if pred is not None else (prob >= 0.5).astype(int)).tolist()

    LR = lambda C: LogisticRegression(C=C, class_weight="balanced", max_iter=3000, solver="liblinear")
    # --- classical baselines on TF-IDF
    m, c = tune(LR, L_all[tr], y[tr], L_all[va], y[va], [0.25, 1, 4, 16]); info["lr_C"] = c
    record("LR + TF-IDF", m.predict_proba(L_all[te])[:, 1])
    m, c = tune(lambda C: LinearSVC(C=C, class_weight="balanced", max_iter=20000), L_all[tr], y[tr],
                L_all[va], y[va], [0.05, 0.25, 1, 4], proba=False); info["svm_C"] = c
    record("Linear SVM + TF-IDF", pred=(m.decision_function(L_all[te]) > 0).astype(int))
    m, a = tune(lambda a: MultinomialNB(alpha=a), W_all[tr], y[tr], W_all[va], y[va], [0.01, 0.1, 0.5, 1.0])
    info["nb_alpha"] = a
    pr = m.predict_proba(W_all[te])[:, 1]
    record("Naive Bayes + TF-IDF", pr)
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=2,
                                random_state=seed).fit(W_all[tr], y[tr])
    record("Random forest + TF-IDF", rf.predict_proba(W_all[te])[:, 1])
    # --- single-view baselines on the other views
    m, c = tune(LR, D["S"][tr], y[tr], D["S"][va], y[va], [0.25, 1, 4, 16])
    record("LR + stylistic features", m.predict_proba(D["S"][te])[:, 1])
    m, c = tune(LR, D["C"][tr], y[tr], D["C"][va], y[va], [0.01, 0.05, 0.25, 1]); info["roberta_lr_C"] = c
    record("RoBERTa (frozen) + LR", m.predict_proba(D["C"][te])[:, 1])
    # --- early-fusion hybrid baseline: concatenate all raw views into one linear model
    X_cat = sparse.hstack([L_all, sparse.csr_matrix(D["S"]), sparse.csr_matrix(D["C"] / np.sqrt(768))]).tocsr()
    m, c = tune(LR, X_cat[tr], y[tr], X_cat[va], y[va], [0.25, 1, 4, 16])
    record("Concatenated features + LR", m.predict_proba(X_cat[te])[:, 1])

    # --- HyFND stage 1: LR on sparse TF-IDF + stylistic
    X1 = sparse.hstack([L_all, sparse.csr_matrix(D["S"])]).tocsr()
    st1, c = tune(LR, X1[tr], y[tr], X1[va], y[va], [0.25, 1, 4, 16]); info["stage1_C"] = c
    p1 = st1.predict_proba(X1)[:, 1]
    record("HyFND Stage 1 only (L + S, linear)", p1[te])

    # --- HyFND full + ablations
    dims = {v: D[v].shape[1] for v in "LSC"}
    variants = {"HyFND full (L + S + C, gated)": ("LSC", "gate"),
                "w/o lexical view (S + C)": ("SC", "gate"),
                "w/o stylistic view (L + C)": ("LC", "gate"),
                "w/o contextual view (L + S)": ("LS", "gate"),
                "Concatenation instead of gating": ("LSC", "concat")}
    full_p = None
    for key, (views, fus) in variants.items():
        t0, best = time.time(), None
        for d_, wd_ in FUSION_GRID:  # selected on validation F1 only
            net = GatedFusion(dims, views=views, fusion=fus, d=d_, hidden=d_ // 2, wd=wd_, seed=seed)
            net.fit({v: D[v][tr] for v in views}, y[tr], {v: D[v][va] for v in views}, y[va], f1_at_half)
            if best is None or net.best_val > best[0].best_val + 1e-9:
                best = (net, d_, wd_)
        net = best[0]
        p, g = net.predict_proba({v: D[v] for v in views})
        record(key, p[te])
        info[key] = {"epochs": net.epochs_run, "train_s_grid": round(time.time() - t0, 1), "params": net.n_params(),
                     "d": best[1], "wd": best[2]}
        if key.startswith("HyFND full"):
            full_p, info["gates_test_mean"] = p, dict(zip("LSC", g[te].mean(0).tolist()))
            info["gates_test_by_class"] = {str(k): dict(zip("LSC", g[te][y[te] == k].mean(0).tolist())) for k in (0, 1)}
            info["full_params"] = net.n_params()

    # --- confidence cascade: tau chosen on validation
    full_va_acc = accuracy_score(y[va], (full_p[va] >= 0.5).astype(int))
    conf = np.maximum(p1, 1 - p1)
    tau_sel = 1.0
    for tau in np.round(np.arange(0.50, 1.0001, 0.01), 2):
        route = conf[va] < tau
        pc = np.where(route, full_p[va], p1[va])
        if accuracy_score(y[va], (pc >= 0.5).astype(int)) >= full_va_acc - 0.002:
            tau_sel = float(tau)
            break
    route_te = conf[te] < tau_sel
    pc_te = np.where(route_te, full_p[te], p1[te])
    record("HyFND cascade", pc_te)
    info.update(tau=tau_sel, routing_rate_test=float(route_te.mean()), routing_rate_val=float((conf[va] < tau_sel).mean()))
    # routing curve on test for the trade-off figure
    curve = []
    for tau in np.round(np.arange(0.50, 1.0001, 0.05), 2):
        r_ = conf[te] < tau
        curve.append({"tau": float(tau), "routed": float(r_.mean()),
                      "acc": float(accuracy_score(y[te], (np.where(r_, full_p[te], p1[te]) >= 0.5).astype(int)))})
    info["routing_curve_test"] = curve

    # --- McNemar (exact) HyFND cascade vs each baseline
    ref = np.array(preds["HyFND cascade"]) == y[te]
    info["mcnemar_vs"] = {}
    for k in preds:
        if k == "HyFND cascade":
            continue
        o = np.array(preds[k]) == y[te]
        b, c_ = int((ref & ~o).sum()), int((~ref & o).sum())
        info["mcnemar_vs"][k] = {"hyfnd_only_right": b, "other_only_right": c_,
                                 "p": float(binomtest(b, b + c_, 0.5).pvalue) if b + c_ else 1.0}
    info["n_train"], info["n_val"], info["n_test"] = len(tr), len(va), len(te)
    log(f"[{name} seed {seed}] tau={tau_sel} routed={route_te.mean():.3f} "
        + " | ".join(f"{k}: F1 {v['f1']:.4f}" for k, v in res.items()))
    return {"metrics": res, "info": info}


def main(name, seeds=SEEDS):
    df = pd.read_csv(os.path.join(OUT, f"{name}_clean.csv"))
    E = np.load(os.path.join(OUT, f"{name}_roberta.npy"))
    S_all = style_matrix(df.title.tolist())
    logf = open(os.path.join(OUT, f"log_{name}.txt"), "a")
    log = lambda s: (print(s, flush=True), logf.write(s + "\n"), logf.flush())
    for s in seeds:
        r = run_seed(name, df, E, S_all, s, log)
        json.dump(r, open(os.path.join(OUT, f"results_{name}_seed{s}.json"), "w"), indent=1)


def merge(name):
    runs = {str(s): json.load(open(os.path.join(OUT, f"results_{name}_seed{s}.json"))) for s in SEEDS}
    json.dump(runs, open(os.path.join(OUT, f"results_{name}.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[2:] == ["merge"]:
        merge(sys.argv[1])
    else:
        main(sys.argv[1], [int(x) for x in sys.argv[2:]] or SEEDS)
