"""(1) End-to-end inference timing from raw headline text on this CPU.
(2) Cross-dataset generalization: train on one FakeNewsNet subset, test on the other.
Uses split seed 0 and the fusion configuration chosen on validation in results_<name>.json."""
import json, os, time
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from features import Lexical, style_matrix
from fusion import GatedFusion
from roberta_np import Roberta
from run_experiments import OUT, SVD_DIM, f1_at_half, metrics, split, tune

LR = lambda C: LogisticRegression(C=C, class_weight="balanced", max_iter=3000, solver="liblinear")


class Pipeline:
    """Fitted HyFND components; every predict_* starts from raw text."""

    def __init__(self, titles, y, E, tr, va, cfg, seed=0):
        S = style_matrix(list(titles))
        self.lex = Lexical(); Ltr = self.lex.fit_transform(titles[tr]); L = self.lex.transform(titles)
        self.svd = TruncatedSVD(SVD_DIM, random_state=0).fit(Ltr)
        self.scL = StandardScaler().fit(self.svd.transform(Ltr))
        self.scS = StandardScaler().fit(S[tr]); self.scC = StandardScaler().fit(E[tr])
        Ds, Dc = self.scS.transform(S), self.scC.transform(E)
        Dl = self.scL.transform(self.svd.transform(L))
        X1 = sparse.hstack([L, sparse.csr_matrix(Ds)]).tocsr()
        self.st1, _ = tune(LR, X1[tr], y[tr], X1[va], y[va], [0.25, 1, 4, 16])
        self.lr, _ = tune(LR, L[tr], y[tr], L[va], y[va], [0.25, 1, 4, 16])
        self.rlr, _ = tune(LR, Dc[tr], y[tr], Dc[va], y[va], [0.01, 0.05, 0.25, 1])
        D = {"L": Dl, "S": Ds, "C": Dc}
        self.net = GatedFusion({v: D[v].shape[1] for v in "LSC"}, d=cfg["d"], hidden=cfg["d"] // 2,
                               wd=cfg["wd"], seed=seed)
        self.net.fit({v: D[v][tr] for v in "LSC"}, y[tr], {v: D[v][va] for v in "LSC"}, y[va], f1_at_half)
        self.tau = cfg["tau"]

    def p_lr(self, t):
        return self.lr.predict_proba(self.lex.transform(t))[:, 1]

    def p_roberta(self, t, enc):
        return self.rlr.predict_proba(self.scC.transform(enc.embed(list(t))))[:, 1]

    def _stage2(self, t, L, Ds, enc):
        D = {"L": self.scL.transform(self.svd.transform(L)), "S": Ds, "C": self.scC.transform(enc.embed(list(t)))}
        return self.net.predict_proba(D)[0]

    def p_full(self, t, enc):
        L = self.lex.transform(t); Ds = self.scS.transform(style_matrix(list(t)))
        return self._stage2(t, L, Ds, enc)

    def p_stage1(self, t):
        L = self.lex.transform(t); Ds = self.scS.transform(style_matrix(list(t)))
        return self.st1.predict_proba(sparse.hstack([L, sparse.csr_matrix(Ds)]).tocsr())[:, 1], L, Ds

    def p_cascade(self, t, enc):
        p1, L, Ds = self.p_stage1(t)
        route = np.maximum(p1, 1 - p1) < self.tau
        out = p1.copy()
        if route.any():
            out[route] = self._stage2(t[route], L[route], Ds[route], enc)
        return out, route.mean()


def cfg_for(name):
    r = json.load(open(os.path.join(OUT, f"results_{name}.json")))["0"]["info"]
    k = r["HyFND full (L + S + C, gated)"]
    return {"d": k["d"], "wd": k["wd"], "tau": r["tau"]}


def timed(fn, reps=3):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); out = fn(); ts.append(time.perf_counter() - t0)
    return out, float(np.median(ts))


def main():
    enc = Roberta("split_before")
    data = {n: (pd.read_csv(os.path.join(OUT, f"{n}_clean.csv")), np.load(os.path.join(OUT, f"{n}_roberta.npy")))
            for n in ["politifact", "gossipcop"]}
    pipes, result = {}, {"timing": {}, "cross": {}}
    for n, (df, E) in data.items():
        t, y = df.title.values, df.label.values
        tr, va, te = split(y, 0)
        pipes[n] = Pipeline(t, y, E, tr, va, cfg_for(n))
        if n == "gossipcop":  # timing on 1,000 GossipCop test headlines
            sample = t[te][:1000]
            _, a = timed(lambda: pipes[n].p_lr(sample))
            _, b = timed(lambda: pipes[n].p_stage1(sample))
            _, c = timed(lambda: pipes[n].p_roberta(sample, enc), reps=1)
            _, d = timed(lambda: pipes[n].p_full(sample, enc), reps=1)
            (_, rr), e = timed(lambda: pipes[n].p_cascade(sample, enc), reps=1)
            result["timing"] = {"n_titles": len(sample), "LR + TF-IDF": a, "HyFND Stage 1": b,
                                "RoBERTa (frozen) + LR": c, "HyFND full": d, "HyFND cascade": e,
                                "cascade_routed_share": float(rr), "cpu_cores": os.cpu_count(),
                                "params": {"roberta_base": 124055040, "fusion_head": pipes[n].net.n_params()}}
            print("timing", result["timing"], flush=True)
    class Cached:  # cross-dataset accuracy only: reuse the embeddings already computed by the same encoder
        def __init__(self, df, E):
            self.m = dict(zip(df.title.values, E))

        def embed(self, titles):
            return np.stack([self.m[x] for x in titles])

    for src, dst in [("gossipcop", "politifact"), ("politifact", "gossipcop")]:
        P = pipes[src]; df, E_dst = data[dst]; t, y = df.title.values, df.label.values
        enc = Cached(df, E_dst)
        pc, rr = P.p_cascade(t, enc)
        result["cross"][f"{src}->{dst}"] = {
            "LR + TF-IDF": metrics(y, P.p_lr(t)), "RoBERTa (frozen) + LR": metrics(y, P.p_roberta(t, enc)),
            "HyFND Stage 1": metrics(y, P.p_stage1(t)[0]), "HyFND full": metrics(y, P.p_full(t, enc)),
            "HyFND cascade": metrics(y, pc), "routed": float(rr)}
        print(src, "->", dst, {k: round(v["f1"], 4) for k, v in result["cross"][f"{src}->{dst}"].items() if k != "routed"}, flush=True)
    json.dump(result, open(os.path.join(OUT, "results_extra.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
