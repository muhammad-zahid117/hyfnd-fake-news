"""End-to-end inference timing from raw headline text, every pipeline measured the same way:
3 timed runs each on the same 1,000 GossipCop test headlines (split 0), median reported, one process,
NumPy/OpenBLAS with 2 threads, batch size 64 for the encoder. Models are fitted on split 0."""
import json, os, platform, time
import numpy as np
from scipy import sparse

import rev_experiments as R
from fusion import GatedFusion
from features import style_matrix
from roberta_np import Roberta
from run_experiments import OUT, f1_at_half, split


def main():
    df, S, E, K = R.load("gossipcop")
    titles, y = df.title.values, df.label.values
    tr, va, te = split(y, 0)
    V = R.Views(titles, S, E, K, tr)
    info = json.load(open(os.path.join(OUT, "rev_gossipcop_random_seed0.json")))["info"]
    prm = lambda k: info[k + " | param"]
    m_l = R.LR(prm("LR + TF-IDF")).fit(V.L[tr], y[tr])
    m_c = R.LR(prm("RoBERTa mean + LR")).fit(V.C[tr], y[tr])
    m_1 = R.LR(prm("Stage 1 (L + S, linear)")).fit(V.X1()[tr], y[tr])
    m_cat = R.LR(prm("Early fusion (mean) + LR")).fit(V.Xcat()[tr], y[tr])
    D = {"L": V.dense_L(300), "S": V.S, "C": V.C}
    cfg = info["gated_cfg"]
    gnet = GatedFusion({k: v.shape[1] for k, v in D.items()}, d=cfg["d"], hidden=cfg["d"] // 2, wd=cfg["wd"], seed=0)
    gnet.fit({v: D[v][tr] for v in "LSC"}, y[tr], {v: D[v][va] for v in "LSC"}, y[va], f1_at_half)
    svd, scL = V.svd_cache[300]
    tau_v2 = info["cascades"]["HyFND-v2: Stage 2 = early fusion, OOF cost-aware rule"]["tau"]
    tau_a = info["cascades"]["Cascade A: original (gated net, val-accuracy rule)"]["tau"]
    enc = Roberta("split_before")
    sample = list(titles[te][:1000])

    def lex_style(t):
        return V.lex.transform(t), V.scS.transform(style_matrix(t))

    def emb(t):
        return V.scC.transform(enc.embed(t)) if len(t) else np.zeros((0, 768))

    def lr_tfidf(t):
        return m_l.predict_proba(V.lex.transform(t))[:, 1]

    def stage1(t):
        L, Ss = lex_style(t)
        return m_1.predict_proba(sparse.hstack([L, sparse.csr_matrix(Ss)]).tocsr())[:, 1], L, Ss

    def roberta_lr(t):
        return m_c.predict_proba(emb(t))[:, 1]

    def early_fusion(t, L=None, Ss=None):
        if L is None:
            L, Ss = lex_style(t)
        C = emb(t)
        return m_cat.predict_proba(sparse.hstack([L, sparse.csr_matrix(Ss), sparse.csr_matrix(C / np.sqrt(768))]).tocsr())[:, 1]

    def gated(t, L=None, Ss=None):
        if L is None:
            L, Ss = lex_style(t)
        return gnet.predict_proba({"L": scL.transform(svd.transform(L)), "S": Ss, "C": emb(t)})[0]

    def cascade(stage2, tau):
        def run(t):
            p1, L, Ss = stage1(t)
            route = np.maximum(p1, 1 - p1) < tau
            out = p1.copy()
            if route.any():
                idx = np.where(route)[0]
                out[idx] = stage2([t[i] for i in idx], L[idx], Ss[idx])
            return out, float(route.mean())
        return run

    pipes = {"LR + TF-IDF": lr_tfidf, "Stage 1 (L + S, linear)": lambda t: stage1(t)[0],
             "RoBERTa mean + LR": roberta_lr, "Early fusion (mean) + LR": early_fusion,
             "Gated fusion network (SVD-300)": gated,
             "Cascade A: original (gated net, val-accuracy rule)": cascade(gated, tau_a),
             "HyFND-v2: Stage 2 = early fusion, OOF cost-aware rule": cascade(early_fusion, tau_v2)}
    res = {}
    for k, f in pipes.items():
        f(sample[:50])  # warm-up
        ts, extra = [], None
        for _ in range(3):
            t0 = time.perf_counter(); o = f(sample); ts.append(time.perf_counter() - t0)
            extra = o[1] if isinstance(o, tuple) else None
        res[k] = {"runs_s": [round(x, 3) for x in ts], "median_s": float(np.median(ts)), "routed": extra}
        print(k, res[k], flush=True)
    res["_env"] = {"cpu": platform.processor() or platform.machine(), "cores": os.cpu_count(),
                   "threads": os.environ.get("OPENBLAS_NUM_THREADS", "default"), "n_headlines": len(sample),
                   "batch_size": 64, "runs": 3, "tau_v2": tau_v2, "tau_a": tau_a}
    json.dump(res, open(os.path.join(OUT, "rev_timing.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
