"""Load FakeNewsNet headline data, clean and deduplicate, then compute frozen RoBERTa embeddings."""
import json, os, re, time, unicodedata
import numpy as np
import pandas as pd

ROOT = os.path.dirname(__file__)
DATA, OUT = os.path.join(ROOT, "data"), os.path.join(ROOT, "out")
os.makedirs(OUT, exist_ok=True)


def norm_key(t):
    t = unicodedata.normalize("NFKC", t).lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def load(name):
    parts = []
    for lab, f in [(1, "fake"), (0, "real")]:
        df = pd.read_csv(os.path.join(DATA, f"{name}_{f}.csv"), usecols=["id", "title"], dtype=str)
        df["label"] = lab
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    stats = {"raw_total": len(df), "raw_fake": int((df.label == 1).sum()), "raw_real": int((df.label == 0).sum())}
    df["title"] = df["title"].fillna("").map(lambda s: re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip())
    df = df[df.title.str.split().str.len() >= 3].copy()          # drop empty / 1-2 word titles
    stats["after_short_removed"] = len(df)
    df["key"] = df.title.map(norm_key)
    conflict = df.groupby("key").label.nunique()
    bad = set(conflict[conflict > 1].index)
    stats["conflicting_label_keys"] = len(bad)
    df = df[~df.key.isin(bad)].drop_duplicates("key").reset_index(drop=True)
    stats.update(final_total=len(df), final_fake=int((df.label == 1).sum()), final_real=int((df.label == 0).sum()))
    return df[["id", "title", "label"]], stats


if __name__ == "__main__":
    from roberta_np import Roberta
    allstats = {}
    model = Roberta("split_before")
    for name in ["politifact", "gossipcop"]:
        df, st = load(name)
        df.to_csv(os.path.join(OUT, f"{name}_clean.csv"), index=False)
        allstats[name] = st
        print(name, st, flush=True)
        t = time.time()
        E, Ecls = model.embed(df.title.tolist(), batch_size=64, max_len=64, with_cls=True)
        st["roberta_seconds"] = round(time.time() - t, 1)
        np.save(os.path.join(OUT, f"{name}_roberta.npy"), E)
        np.save(os.path.join(OUT, f"{name}_roberta_cls.npy"), Ecls)
        print(name, "embedded", E.shape, st["roberta_seconds"], "s", flush=True)
    json.dump(allstats, open(os.path.join(OUT, "data_stats.json"), "w"), indent=2)
