"""Sensitivity of the gated fusion network to learning rate and batch size (Reviewer 1, comment 6).
For each split: the d and weight decay chosen on validation in the main run are kept, and the network is
retrained for every learning rate x batch size pair. Reported: validation F1 (what a selection would see)
and test F1."""
import json, os, sys
import numpy as np

import rev_experiments as R
from fusion import GatedFusion
from run_experiments import OUT, f1_at_half, metrics, split

LRS, BATCHES = (3e-4, 1e-3, 3e-3), (32, 64, 128)


def main(name, seeds):
    df, S, E, K = R.load(name)
    y = df.label.values
    for s in seeds:
        tr, va, te = split(y, s)
        V = R.Views(df.title.values, S, E, K, tr)
        D = {"L": V.dense_L(300), "S": V.S, "C": V.C}
        cfg = json.load(open(os.path.join(OUT, f"rev_{name}_random_seed{s}.json")))["info"]["gated_cfg"]
        out = []
        for lr in LRS:
            for b in BATCHES:
                net = GatedFusion({k: v.shape[1] for k, v in D.items()}, d=cfg["d"], hidden=cfg["d"] // 2,
                                  wd=cfg["wd"], lr=lr, batch=b, seed=s)
                net.fit({v: D[v][tr] for v in "LSC"}, y[tr], {v: D[v][va] for v in "LSC"}, y[va], f1_at_half)
                p = net.predict_proba(D)[0]
                out.append({"lr": lr, "batch": b, "val_f1": float(net.best_val), "test_f1": metrics(y[te], p[te])["f1"]})
                print(name, s, out[-1], flush=True)
        json.dump(out, open(os.path.join(OUT, f"hp_{name}_seed{s}.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2:]])
