"""Post-hoc analyses on saved test predictions (no refitting of the main models).
1. Train-test overlap: for each test headline, its highest cosine similarity to any training headline
   (word TF-IDF and RoBERTa mean embeddings); model scores on test headlines without a close training match.
2. Entity reliance: proper-noun-like tokens (words never written in lower case anywhere in the corpus) are
   masked, and the lexical models are retrained; the drop in F1 measures how much they lean on names.
3. Error analysis on split 0: agreement of the lexical and contextual models, and representative errors."""
import json, os, re, sys
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score

import rev_experiments as R
from run_experiments import OUT, split, tune

KEYS = ["LR_+_TF-IDF", "RoBERTa_mean_+_LR", "Early_fusion_(mean)_+_LR", "Stage_1_(L_+_S,_linear)",
        "HyFND-v2:_Stage_2_=_early_fusion,_OOF_cost-aware_rule"]


def npz(name, s, tag="random"):
    return np.load(os.path.join(OUT, f"rev_{name}_{tag}_seed{s}.npz"))


def overlap(name, seeds=range(10)):
    df, S, E, K = R.load(name)
    t, y = df.title.values, df.label.values
    rows = []
    for s in seeds:
        tr, va, te = split(y, s)
        Ec = E - E[tr].mean(0)  # centred: raw mean-pooled embeddings are anisotropic (all cosines high)
        En = Ec / np.linalg.norm(Ec, axis=1, keepdims=True)
        v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english").fit(t[tr])
        A, B = v.transform(t[te]), v.transform(t[tr])
        tf_max = np.asarray((A @ B.T).max(axis=1).todense()).ravel()
        rb_max = (En[te] @ En[tr].T).max(axis=1)
        z = npz(name, s)
        assert (z["te"] == te).all()
        row = {"seed": s, "tfidf_ge_0.5": float((tf_max >= 0.5).mean()), "tfidf_ge_0.8": float((tf_max >= 0.8).mean()),
               "roberta_ge_0.9": float((rb_max >= 0.9).mean()), "roberta_ge_0.95": float((rb_max >= 0.95).mean())}
        keep = (tf_max < 0.5) & (rb_max < 0.9)
        row["kept_share"] = float(keep.mean())
        for k in KEYS:
            row["f1_all|" + k] = float(f1_score(z["y_te"], (z[k] >= 0.5).astype(int)))
            row["f1_kept|" + k] = float(f1_score(z["y_te"][keep], (z[k][keep] >= 0.5).astype(int)))
        rows.append(row)
        if s == 0:  # examples of close pairs, for the reader to judge
            ex = []
            for i in np.argsort(-tf_max)[:int(len(te) * 0.25):max(1, int(len(te) * 0.25) // 12)]:
                j = np.asarray((A[i] @ B.T).todense()).ravel().argmax()
                ex.append({"tfidf": round(float(tf_max[i]), 3), "roberta_c": round(float(rb_max[i]), 3), "test": t[te][i], "train": t[tr][j],
                           "labels": [int(y[te][i]), int(y[tr][j])]})
            json.dump(ex, open(os.path.join(OUT, f"overlap_examples_{name}.json"), "w"), indent=1)
    d = pd.DataFrame(rows)
    out = {c: [float(d[c].mean() * 100), float(d[c].std(ddof=1) * 100)] for c in d.columns if c != "seed"}
    json.dump(out, open(os.path.join(OUT, f"overlap_{name}.json"), "w"), indent=1)
    return out


def proper_vocab(all_titles):
    """Words never written in lower case anywhere, seen at least twice: a proxy for names."""
    tok = re.compile(r"[A-Za-z][A-Za-z'\-]+")
    low, cap = {}, {}
    for t in all_titles:
        for w in tok.findall(t):
            k = w.lower()
            if w[0].isupper():
                cap[k] = cap.get(k, 0) + 1
            else:
                low[k] = low.get(k, 0) + 1
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    return {k for k, c in cap.items() if c >= 2 and k not in low and k not in ENGLISH_STOP_WORDS}


def mask(t, names):
    return re.sub(r"[A-Za-z][A-Za-z'\-]+", lambda m: "ENT" if m.group(0).lower() in names else m.group(0), t)


def entity(name, seeds=range(10)):
    df, S, E, K = R.load(name)
    other = R.load("politifact" if name == "gossipcop" else "gossipcop")[0]
    names = proper_vocab(list(df.title) + list(other.title))
    t, y = df.title.values, df.label.values
    tm = np.array([mask(x, names) for x in t])
    share = float(np.mean([any(w == "ENT" for w in x.split()) for x in tm]))
    rows = []
    for s in seeds:
        tr, va, te = split(y, s)
        r = {}
        for lab, tt in (("original", t), ("masked", tm)):
            V = R.Views(tt, S, E, K, tr)
            m, _ = tune(R.LR, V.L[tr], y[tr], V.L[va], y[va], R.C_GRID)
            r[lab] = float(f1_score(y[te], m.predict(V.L[te])))
            if s == 0 and lab == "original":
                vocab = np.array(V.lex.w.get_feature_names_out())
                coef = m.coef_.ravel()[:len(vocab)]
                top_f = vocab[np.argsort(-coef)[:25]].tolist(); top_r = vocab[np.argsort(coef)[:25]].tolist()
                r["top_fake"], r["top_real"] = top_f, top_r
                r["top_fake_is_name"] = float(np.mean([all(w in names for w in x.split()) for x in top_f]))
                r["top_real_is_name"] = float(np.mean([all(w in names for w in x.split()) for x in top_r]))
        rows.append(r)
    out = {"n_name_words": len(names), "share_headlines_with_name": share,
           "f1_original": [100 * np.mean([r["original"] for r in rows]), 100 * np.std([r["original"] for r in rows], ddof=1)],
           "f1_masked": [100 * np.mean([r["masked"] for r in rows]), 100 * np.std([r["masked"] for r in rows], ddof=1)],
           "top_fake": rows[0]["top_fake"], "top_real": rows[0]["top_real"],
           "top_fake_is_name": rows[0]["top_fake_is_name"], "top_real_is_name": rows[0]["top_real_is_name"],
           "masked_example": [tm[i] for i in range(5)]}
    json.dump(out, open(os.path.join(OUT, f"entity_{name}.json"), "w"), indent=1)
    return out


def errors(name, seed=0):
    df = pd.read_csv(os.path.join(OUT, f"{name}_clean.csv"))
    z = npz(name, seed)
    te, yt = z["te"], z["y_te"]
    lex = (z["LR_+_TF-IDF"] >= 0.5).astype(int); ctx = (z["RoBERTa_mean_+_LR"] >= 0.5).astype(int)
    cat = (z["Early_fusion_(mean)_+_LR"] >= 0.5).astype(int)
    v2 = (z["HyFND-v2:_Stage_2_=_early_fusion,_OOF_cost-aware_rule"] >= 0.5).astype(int)
    agree = lex == ctx
    out = {"n_test": int(len(te)), "agree_share": float(agree.mean()),
           "acc_when_agree": float((lex[agree] == yt[agree]).mean()),
           "disagree": {"n": int((~agree).sum()), "lexical_right": float((lex[~agree] == yt[~agree]).mean()),
                        "contextual_right": float((ctx[~agree] == yt[~agree]).mean()),
                        "early_fusion_right": float((cat[~agree] == yt[~agree]).mean()),
                        "v2_right": float((v2[~agree] == yt[~agree]).mean())},
           "v2_fp": int(((v2 == 1) & (yt == 0)).sum()), "v2_fn": int(((v2 == 0) & (yt == 1)).sum())}
    titles = df.title.values[te]
    pick = lambda m, k=8: [titles[i] for i in np.where(m)[0][:k]]
    out["examples"] = {"false_positive_v2": pick((v2 == 1) & (yt == 0)), "false_negative_v2": pick((v2 == 0) & (yt == 1)),
                       "lexical_right_contextual_wrong": pick((lex == yt) & (ctx != yt)),
                       "contextual_right_lexical_wrong": pick((ctx == yt) & (lex != yt))}
    json.dump(out, open(os.path.join(OUT, f"errors_{name}.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    name, what = sys.argv[1], sys.argv[2:]
    if "overlap" in what:
        print(json.dumps(overlap(name), indent=1))
    if "entity" in what:
        print(json.dumps(entity(name), indent=1))
    if "errors" in what:
        print(json.dumps(errors(name), indent=1))
