"""Check that the cleaned data and the splits match the ones used in the paper."""
import os
import numpy as np
import pandas as pd
from run_experiments import split

ok = True
for n in ["politifact", "gossipcop"]:
    mine = pd.read_csv(os.path.join("out", f"{n}_clean.csv"))
    ref = pd.read_csv(os.path.join("data", f"retained_ids_{n}.csv"))
    same = len(mine) == len(ref) and (mine.id.values == ref.id.values).all() and (mine.label.values == ref.label.values).all()
    print(f"{n}: {len(mine)} headlines, IDs and order match: {same}")
    ok &= same
    sp = pd.read_csv(os.path.join("splits", f"{n}_random_splits.csv"))
    y = mine.label.values
    for s in range(10):
        tr, va, te = split(y, s)
        lab = np.empty(len(y), dtype=object); lab[tr] = "train"; lab[va] = "val"; lab[te] = "test"
        ok &= (sp[sp.seed == s].split.values == lab).all()
    print(f"{n}: splits for seeds 0-9 match: {ok}")
print("ALL OK" if ok else "MISMATCH")
