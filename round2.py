"""Round-2 checks: SVM AUC from decision scores, corrected resampled t-tests, near-duplicate threshold sensitivity."""
import json, os
import numpy as np
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.svm import LinearSVC

import rev_experiments as R
from run_experiments import OUT, split

V2 = "HyFND-v2: Stage 2 = early fusion, OOF cost-aware rule"
out = {}

# ---------------------------------------------------------------- 1. SVM AUC from decision scores
for name in ["politifact", "gossipcop"]:
    df, S, E, K = R.load(name)
    y = df.label.values
    aucs, f1s, f1_stored = [], [], []
    for s in range(10):
        tr, va, te = split(y, s)
        V = R.Views(df.title.values, S, E, K, tr)
        J = json.load(open(os.path.join(OUT, f"rev_{name}_random_seed{s}.json")))
        C = J["info"]["Linear SVM + TF-IDF | param"]
        m = LinearSVC(C=C, class_weight="balanced", max_iter=20000).fit(V.L[tr], y[tr])
        d = m.decision_function(V.L[te])
        aucs.append(roc_auc_score(y[te], d) * 100)
        f1s.append(f1_score(y[te], (d > 0).astype(int)) * 100)
        f1_stored.append(J["metrics"]["Linear SVM + TF-IDF"]["f1"] * 100)
    print(name, "SVM F1 reproduced:", np.allclose(f1s, f1_stored, atol=1e-6), "AUC", np.mean(aucs), np.std(aucs, ddof=1))
    out[f"svm_auc_{name}"] = [float(np.mean(aucs)), float(np.std(aucs, ddof=1))]
    out[f"svm_auc_{name}_per_split"] = aucs

# ---------------------------------------------------------------- 2. corrected resampled t-test (Nadeau and Bengio, 2003)
def per_split(name, key, metric="f1"):
    return np.array([json.load(open(os.path.join(OUT, f"rev_{name}_random_seed{s}.json")))["metrics"][key][metric] for s in range(10)]) * 100


def corrected_t(a, b, n_train, n_test):
    d = a - b; k = len(d)
    var = d.var(ddof=1)
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return float(d.mean()), float(t), float(p)


SIZES = {"politifact": (664, 190), "gossipcop": (14191, 4055)}
pairs = [(V2, "Stage 1 (L + S, linear)"), (V2, "Early fusion (mean) + LR"), (V2, "Stacking without gate + LR"),
         (V2, "LR + TF-IDF"), (V2, "Gated fusion network (SVD-300)"), (V2, "Cascade A: original (gated net, val-accuracy rule)"),
         ("HyFND-LGF (late gated fusion)", "Gated fusion network (SVD-300)"), ("HyFND-LGF (late gated fusion)", "Stacking without gate + LR"),
         ("Early fusion (mean) + LR", "HyFND-LGF (late gated fusion)")]
tt = {}
for name in ["politifact", "gossipcop"]:
    ntr, nte = SIZES[name]
    for a, b in pairs:
        A, B = per_split(name, a), per_split(name, b)
        md, t, p = corrected_t(A, B, ntr, nte)
        w = stats.wilcoxon(A, B).pvalue
        tt[f"{name}|{a}|{b}"] = {"diff": md, "t": t, "p_corrected": p, "p_wilcoxon": float(w)}
        print(f"{name:10s} {a[:22]:22s} vs {b[:28]:28s} diff {md:+.2f}  corrected p={p:.3f}  wilcoxon p={w:.3f}")
out["corrected_t"] = tt

# ---------------------------------------------------------------- 3. near-duplicate threshold sensitivity
KEYS = {"TF-IDF + LR": "LR_+_TF-IDF", "Stage 1": "Stage_1_(L_+_S,_linear)", "RoBERTa + LR": "RoBERTa_mean_+_LR",
        "Early fusion": "Early_fusion_(mean)_+_LR", "HyFND": V2.replace(" ", "_")}
TF = [0.4, 0.5, 0.6, 0.7]
RB = [0.85, 0.9, 0.95]
sens = {}
for name in ["politifact", "gossipcop"]:
    df, S, E, K = R.load(name)
    t, y = df.title.values, df.label.values
    acc = {}
    for s in range(10):
        tr, va, te = split(y, s)
        Ec = E - E[tr].mean(0); En = Ec / np.linalg.norm(Ec, axis=1, keepdims=True)
        v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english").fit(t[tr])
        A, B = v.transform(t[te]), v.transform(t[tr])
        tf_max = np.asarray((A @ B.T).max(axis=1).todense()).ravel()
        rb_max = (En[te] @ En[tr].T).max(axis=1)
        z = np.load(os.path.join(OUT, f"rev_{name}_random_seed{s}.npz"))
        for a in TF:
            for b in RB:
                keep = (tf_max < a) & (rb_max < b)
                rec = acc.setdefault(f"{a}|{b}", {"kept": []} | {k: [] for k in KEYS})
                rec["kept"].append(keep.mean() * 100)
                for lab, k in KEYS.items():
                    rec[lab].append(f1_score(z["y_te"][keep], (z[k][keep] >= 0.5).astype(int)) * 100)
        # label agreement of the closest training headline, by similarity band (is closeness an easy case?)
        if s == 0:
            pass
    sens[name] = {k: {kk: float(np.mean(vv)) for kk, vv in rec.items()} for k, rec in acc.items()}
    print(name)
    for k, rec in sens[name].items():
        rank = sorted(KEYS, key=lambda m: -rec[m])
        print(f"  tfidf<{k.split('|')[0]} rob<{k.split('|')[1]}: kept {rec['kept']:.1f}%  HyFND {rec['HyFND']:.2f}  EF {rec['Early fusion']:.2f}  "
              f"S1 {rec['Stage 1']:.2f}  TFIDF {rec['TF-IDF + LR']:.2f}  RoB {rec['RoBERTa + LR']:.2f}  rank: {' > '.join(rank)}")
out["overlap_sensitivity"] = sens
json.dump(out, open(os.path.join(OUT, "round2.json"), "w"), indent=1)
