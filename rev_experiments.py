"""Revision experiments requested by the reviewers.

Per split (random stratified 70/10/20, seeds 0-9; or a chronological split):
  * all baselines of the paper, plus RoBERTa [CLS] pooling and early fusion with [CLS];
  * Stage 1 (LR on sparse TF-IDF + stylistic), the original gated fusion network (SVD-300, grid of 4);
  * HyFND-LGF: late gated fusion over three view classifiers (lexical stays sparse), and plain stacking (no gate);
  * cascades: original rule (Stage 2 = gated network, tau by validation accuracy within 0.2 pp),
    validation-F1 rule, and a cost-aware rule on out-of-fold predictions over train+val, with
    Stage 2 = early-fusion LR or HyFND-LGF;
  * confidence calibration (isotonic map from Stage-1 margin to probability of being correct);
  * SVD-dimension sensitivity of the gated network (seeds 0-4 of the random splits);
  * predictions on the other dataset (cross-dataset), and test probabilities saved for error analysis.
Writes out/rev_<dataset>_<tag>_seed<k>.json and .npz."""
import json, os, sys, time
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import binomtest
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from features import Lexical, style_matrix
from fusion import GatedFusion
from latefusion import LateGate
from run_experiments import FUSION_GRID, OUT, f1_at_half, metrics, split, tune

C_GRID = [0.25, 1, 4, 16]
C_GRID_EMB = [0.01, 0.05, 0.25, 1]
TAUS = np.round(np.arange(0.50, 1.0001, 0.01), 2)
EPS_F1 = 0.001  # cost-aware rule: smallest tau whose out-of-fold F1 is within 0.1 pp of the best


def LR(C):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=3000, solver="liblinear")


def ece(y, p, bins=10):
    """Expected calibration error of P(fake) in equal-width bins."""
    e, n = 0.0, len(y)
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (p >= lo) & (p < lo + 1.0 / bins) if lo < 0.9 else (p >= lo)
        if m.any():
            e += m.sum() / n * abs(p[m].mean() - y[m].mean())
    return float(e)


def conf_ece(correct, c, bins=10):
    """Calibration error of a confidence score against whether the prediction was right."""
    e, n = 0.0, len(c)
    edges = np.linspace(c.min(), 1.0, bins + 1)
    for i in range(bins):
        m = (c >= edges[i]) & ((c < edges[i + 1]) if i < bins - 1 else (c <= edges[i + 1]))
        if m.any():
            e += m.sum() / n * abs(c[m].mean() - correct[m].mean())
    return float(e)


class Views:
    """All feature views, fitted on one training index set."""

    def __init__(self, titles, S_all, E, Ecls, tr, svd_dim=300):
        self.lex = Lexical()
        self.lex.fit_transform(titles[tr])
        self.titles = titles
        self.L = self.lex.transform(titles)
        self.W = self.lex.word(titles)
        self.scS = StandardScaler().fit(S_all[tr]); self.S = self.scS.transform(S_all)
        self.scC = StandardScaler().fit(E[tr]); self.C = self.scC.transform(E)
        self.scK = StandardScaler().fit(Ecls[tr]); self.K = self.scK.transform(Ecls)
        self.svd_cache, self.tr = {}, tr

    def dense_L(self, dim):
        if dim not in self.svd_cache:
            svd = TruncatedSVD(dim, random_state=0).fit(self.L[self.tr])
            sc = StandardScaler().fit(svd.transform(self.L[self.tr]))
            self.svd_cache[dim] = (svd, sc)
        svd, sc = self.svd_cache[dim]
        return sc.transform(svd.transform(self.L))

    def X1(self):
        return sparse.hstack([self.L, sparse.csr_matrix(self.S)]).tocsr()

    def Xcat(self, cls=False):
        C = self.K if cls else self.C
        return sparse.hstack([self.L, sparse.csr_matrix(self.S), sparse.csr_matrix(C / np.sqrt(768))]).tocsr()

    def transform_ext(self, titles_x, S_x, E_x, Ecls_x):
        """Same fitted views applied to another dataset (cross-dataset evaluation)."""
        o = Views.__new__(Views)
        o.lex, o.titles = self.lex, titles_x
        o.L, o.W = self.lex.transform(titles_x), self.lex.word(titles_x)
        o.S, o.C, o.K = self.scS.transform(S_x), self.scC.transform(E_x), self.scK.transform(Ecls_x)
        o.svd_cache, o.tr = self.svd_cache, self.tr
        return o


def base_logits(V, fit_idx, C_l, C_s, C_c, inner_folds=0, seed=0, y=None):
    """Lexical, stylistic and contextual LR logits. With inner_folds>0, logits on fit_idx are out-of-fold."""
    mats = [(V.L, C_l), (V.S, C_s), (V.C, C_c)]
    models = [LR(c).fit(X[fit_idx], y[fit_idx]) for X, c in mats]
    oof = None
    if inner_folds:
        oof = np.zeros((len(fit_idx), 3))
        skf = StratifiedKFold(inner_folds, shuffle=True, random_state=seed)
        for a, b in skf.split(fit_idx, y[fit_idx]):
            for j, (X, c) in enumerate(mats):
                m = LR(c).fit(X[fit_idx[a]], y[fit_idx[a]])
                oof[b, j] = m.decision_function(X[fit_idx[b]])
    return models, oof


def gate_inputs(S, Lg):
    return np.hstack([S, Lg, np.abs(Lg)])


def cascade(p1, p2, tau):
    route = np.maximum(p1, 1 - p1) < tau
    return np.where(route, p2, p1), route


def pick_tau_costaware(y, p1, p2):
    f = np.array([f1_score(y, (cascade(p1, p2, t)[0] >= 0.5).astype(int)) for t in TAUS])
    tau = float(TAUS[np.where(f >= f.max() - EPS_F1)[0][0]])
    return tau, f


def run_split(name, df, S_all, E, Ecls, tr, va, te, seed, tag, ext=None, svd_study=False, log=print):
    t_start = time.time()
    titles, y = df.title.values, df.label.values
    V = Views(titles, S_all, E, Ecls, tr)
    P, info, preds = {}, {}, {}

    def fitpred(key, make, X, grid, proba=True, store=None):
        m, c = tune(make, X[tr], y[tr], X[va], y[va], grid, proba=proba)
        info[key + " | param"] = c
        p = m.predict_proba(X)[:, 1] if proba else (m.decision_function(X) > 0).astype(float)
        P[key] = p
        return m, c

    m_l, C_l = fitpred("LR + TF-IDF", LR, V.L, C_GRID)
    fitpred("Linear SVM + TF-IDF", lambda C: LinearSVC(C=C, class_weight="balanced", max_iter=20000), V.L,
            [0.05, 0.25, 1, 4], proba=False)
    fitpred("Naive Bayes + TF-IDF", lambda a: MultinomialNB(alpha=a), V.W, [0.01, 0.1, 0.5, 1.0])
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=1, random_state=seed)
    P["Random forest + TF-IDF"] = rf.fit(V.W[tr], y[tr]).predict_proba(V.W)[:, 1]
    m_s, C_s = fitpred("LR + stylistic features", LR, V.S, C_GRID)
    m_c, C_c = fitpred("RoBERTa mean + LR", LR, V.C, C_GRID_EMB)
    m_k, C_k = fitpred("RoBERTa CLS + LR", LR, V.K, C_GRID_EMB)
    X_cat, X_catk, X1 = V.Xcat(False), V.Xcat(True), V.X1()
    m_cat, C_cat = fitpred("Early fusion (mean) + LR", LR, X_cat, C_GRID)
    fitpred("Early fusion (CLS) + LR", LR, X_catk, C_GRID)
    m_1, C_1 = fitpred("Stage 1 (L + S, linear)", LR, X1, C_GRID)
    p1 = P["Stage 1 (L + S, linear)"]

    # ---- original gated fusion network (SVD-300, grid of 4 configurations, chosen on validation F1)
    D = {"L": V.dense_L(300), "S": V.S, "C": V.C}
    dims = {k: v.shape[1] for k, v in D.items()}
    best = None
    for d_, wd_ in FUSION_GRID:
        net = GatedFusion(dims, d=d_, hidden=d_ // 2, wd=wd_, seed=seed)
        net.fit({v: D[v][tr] for v in "LSC"}, y[tr], {v: D[v][va] for v in "LSC"}, y[va], f1_at_half)
        if best is None or net.best_val > best[0].best_val + 1e-9:
            best = (net, d_, wd_)
    gnet = best[0]
    P["Gated fusion network (SVD-300)"], g = gnet.predict_proba(D)
    info["gated_cfg"] = {"d": best[1], "wd": best[2], "epochs": gnet.epochs_run}

    # ---- SVD-dimension sensitivity (gated network, d in {64, 256}, weight decay 1e-4)
    if svd_study:
        info["svd_study"] = {}
        for dim in (100, 300, 1000):
            Dd = {"L": V.dense_L(dim), "S": V.S, "C": V.C}
            dd = {k: v.shape[1] for k, v in Dd.items()}
            bb = None
            for d_ in (64, 256):
                net = GatedFusion(dd, d=d_, hidden=d_ // 2, wd=1e-4, seed=seed)
                net.fit({v: Dd[v][tr] for v in "LSC"}, y[tr], {v: Dd[v][va] for v in "LSC"}, y[va], f1_at_half)
                if bb is None or net.best_val > bb.best_val + 1e-9:
                    bb = net
            pp = bb.predict_proba(Dd)[0]
            info["svd_study"][str(dim)] = metrics(y[te], pp[te])
            # the same network without the lexical compression problem: lexical view replaced by its LR logit
        info["svd_study_explained_var"] = {str(dim): float(V.svd_cache[dim][0].explained_variance_ratio_.sum())
                                           for dim in (100, 300, 1000)}

    # ---- HyFND-LGF: late gated fusion over view classifiers; and stacking without a gate
    base_full, oof_tr = base_logits(V, tr, C_l, C_s, C_c, inner_folds=5, seed=seed, y=y)
    Lg_all = np.column_stack([mdl.decision_function(X) for mdl, X in zip(base_full, (V.L, V.S, V.C))])
    U_tr, U_all = gate_inputs(V.S[tr], oof_tr), gate_inputs(V.S, Lg_all)
    lgf = LateGate(U_tr.shape[1], seed=seed).fit(U_tr, oof_tr, y[tr], U_all[va], Lg_all[va], y[va], f1_at_half)
    P["HyFND-LGF (late gated fusion)"], g_lgf = lgf.predict_proba(U_all, Lg_all)
    stack, C_st = tune(LR, oof_tr, y[tr], Lg_all[va], y[va], C_GRID)
    P["Stacking without gate + LR"] = stack.predict_proba(Lg_all)[:, 1]
    info["lgf"] = {"best_epoch": lgf.best_epoch, "gate_test_mean": dict(zip("LSC", g_lgf[te].mean(0).tolist())),
                   "gate_test_by_class": {str(k): dict(zip("LSC", g_lgf[te][y[te] == k].mean(0).tolist())) for k in (0, 1)}}

    # ---- out-of-fold predictions over train+val for threshold selection (no test data used)
    pool = np.concatenate([tr, va])
    oof = {k: np.zeros(len(pool)) for k in ("s1", "cat", "lgf")}
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    for a, b in skf.split(pool, y[pool]):
        fa, fb = pool[a], pool[b]
        oof["s1"][b] = LR(C_1).fit(X1[fa], y[fa]).predict_proba(X1[fb])[:, 1]
        oof["cat"][b] = LR(C_cat).fit(X_cat[fa], y[fa]).predict_proba(X_cat[fb])[:, 1]
        bm, oo = base_logits(V, fa, C_l, C_s, C_c, inner_folds=3, seed=seed, y=y)
        Lb = np.column_stack([mdl.decision_function(X[fb]) for mdl, X in zip(bm, (V.L, V.S, V.C))])
        lg = LateGate(U_tr.shape[1], seed=seed).fit(gate_inputs(V.S[fa], oo), oo, y[fa], epochs=lgf.best_epoch)
        oof["lgf"][b] = lg.predict_proba(gate_inputs(V.S[fb], Lb), Lb)[0]
    yp = y[pool]

    # ---- cascades
    full = P["Gated fusion network (SVD-300)"]
    acc_full_va = accuracy_score(y[va], (full[va] >= 0.5).astype(int))
    tau0 = 1.0
    for t in TAUS:  # original rule
        if accuracy_score(y[va], (cascade(p1[va], full[va], t)[0] >= 0.5).astype(int)) >= acc_full_va - 0.002:
            tau0 = float(t); break
    fva = np.array([f1_score(y[va], (cascade(p1[va], full[va], t)[0] >= 0.5).astype(int)) for t in TAUS])
    tau_vf1 = float(TAUS[np.argmax(fva)])  # reviewer's alternative: best validation F1
    cas = {}
    for key, p2, tau in [("Cascade A: original (gated net, val-accuracy rule)", full, tau0),
                         ("Cascade B: gated net, val-F1 rule", full, tau_vf1)]:
        pc, rt = cascade(p1, p2, tau)
        P[key] = pc; cas[key] = {"tau": tau, "routed_test": float(rt[te].mean())}
    for key, p2, ok in [("HyFND-v2: Stage 2 = early fusion, OOF cost-aware rule", P["Early fusion (mean) + LR"], oof["cat"]),
                        ("HyFND-v2: Stage 2 = LGF, OOF cost-aware rule", P["HyFND-LGF (late gated fusion)"], oof["lgf"])]:
        tau, fcurve = pick_tau_costaware(yp, oof["s1"], ok)
        pc, rt = cascade(p1, p2, tau)
        P[key] = pc
        cas[key] = {"tau": tau, "routed_test": float(rt[te].mean()), "oof_f1_curve": fcurve.round(5).tolist(),
                    "test_curve": [{"tau": float(t), "routed": float(cascade(p1[te], p2[te], t)[1].mean()),
                                    "f1": float(f1_score(y[te], (cascade(p1[te], p2[te], t)[0] >= 0.5).astype(int))),
                                    "acc": float(accuracy_score(y[te], (cascade(p1[te], p2[te], t)[0] >= 0.5).astype(int)))}
                                   for t in TAUS[::5]]}
    info["cascades"] = cas

    # ---- calibration of the Stage-1 confidence
    corr_oof = ((oof["s1"] >= 0.5).astype(int) == yp).astype(float)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(np.abs(oof["s1"] - 0.5), corr_oof)
    c_raw = np.maximum(p1, 1 - p1)[te]
    c_cal = iso.predict(np.abs(p1 - 0.5))[te]
    corr_te = (((p1 >= 0.5).astype(int))[te] == y[te]).astype(float)
    info["calibration"] = {"ece_pfake_stage1_test": ece(y[te], p1[te]),
                           "conf_ece_raw_test": conf_ece(corr_te, c_raw), "conf_ece_isotonic_test": conf_ece(corr_te, c_cal),
                           "spearman_raw_vs_cal": float(pd.Series(c_raw).corr(pd.Series(c_cal), method="spearman"))}

    # ---- metrics, McNemar of the v2 cascade (early fusion) against every model
    res = {k: metrics(y[te], p[te] if not k.startswith("Linear SVM") else None,
                      pred=(p[te] >= 0.5).astype(int) if k.startswith("Linear SVM") else None) for k, p in P.items()}
    ref_key = "HyFND-v2: Stage 2 = early fusion, OOF cost-aware rule"
    ref = ((P[ref_key][te] >= 0.5).astype(int) == y[te])
    info["mcnemar_vs_v2"] = {}
    for k, p in P.items():
        if k == ref_key:
            continue
        o = ((p[te] >= 0.5).astype(int) == y[te])
        b, c_ = int((ref & ~o).sum()), int((~ref & o).sum())
        info["mcnemar_vs_v2"][k] = {"v2_only_right": b, "other_only_right": c_,
                                    "p": float(binomtest(b, b + c_, 0.5).pvalue) if b + c_ else 1.0}

    # ---- cross-dataset predictions (same fitted models, other dataset)
    if ext is not None:
        tx, Sx, Ex, Kx, yx = ext
        Vx = V.transform_ext(tx, Sx, Ex, Kx)
        q = {"LR + TF-IDF": m_l.predict_proba(Vx.L)[:, 1], "RoBERTa mean + LR": m_c.predict_proba(Vx.C)[:, 1],
             "RoBERTa CLS + LR": m_k.predict_proba(Vx.K)[:, 1],
             "Early fusion (mean) + LR": m_cat.predict_proba(Vx.Xcat(False))[:, 1],
             "Stage 1 (L + S, linear)": m_1.predict_proba(Vx.X1())[:, 1]}
        Dx = {"L": V.svd_cache[300][1].transform(V.svd_cache[300][0].transform(Vx.L)), "S": Vx.S, "C": Vx.C}
        q["Gated fusion network (SVD-300)"] = gnet.predict_proba(Dx)[0]
        Lgx = np.column_stack([mdl.decision_function(X) for mdl, X in zip(base_full, (Vx.L, Vx.S, Vx.C))])
        q["HyFND-LGF (late gated fusion)"] = lgf.predict_proba(gate_inputs(Vx.S, Lgx), Lgx)[0]
        tau = cas[ref_key]["tau"]
        q[ref_key], rx = cascade(q["Stage 1 (L + S, linear)"], q["Early fusion (mean) + LR"], tau)
        info["cross"] = {k: metrics(yx, v) for k, v in q.items()}
        info["cross"]["routed"] = float(rx.mean())

    info.update(n_train=len(tr), n_val=len(va), n_test=len(te), seconds=round(time.time() - t_start, 1))
    np.savez_compressed(os.path.join(OUT, f"rev_{name}_{tag}_seed{seed}.npz"), te=te, y_te=y[te],
                        **{k.replace(" ", "_").replace("/", "-"): v[te] for k, v in P.items()},
                        gates_lgf=g_lgf[te])
    log(f"[{name} {tag} seed {seed}] {time.time() - t_start:.0f}s | " +
        " | ".join(f"{k[:28]}: {v['f1']:.4f}" for k, v in res.items()))
    return {"metrics": res, "info": info}


def load(name):
    df = pd.read_csv(os.path.join(OUT, f"{name}_clean.csv"))
    return (df, style_matrix(df.title.tolist()), np.load(os.path.join(OUT, f"{name}_roberta.npy")),
            np.load(os.path.join(OUT, f"{name}_roberta_cls.npy")))


def main(name, seeds):
    other = "politifact" if name == "gossipcop" else "gossipcop"
    df, S, E, K = load(name)
    dfo, So, Eo, Ko = load(other)
    ext = (dfo.title.values, So, Eo, Ko, dfo.label.values)
    logf = open(os.path.join(OUT, f"revlog_{name}.txt"), "a")
    log = lambda s: (print(s, flush=True), logf.write(s + "\n"), logf.flush())
    for s in seeds:
        tr, va, te = split(df.label.values, s)
        r = run_split(name, df, S, E, K, tr, va, te, s, "random", ext=ext if s < 5 else None,
                      svd_study=s < 5, log=log)
        json.dump(r, open(os.path.join(OUT, f"rev_{name}_random_seed{s}.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2:]])
