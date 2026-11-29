"""Mean ± std over seeds for every model and metric; writes out/summary_<name>.csv."""
import json, os, sys
import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(__file__), "out")


def summarize(name):
    R = json.load(open(os.path.join(OUT, f"results_{name}.json")))
    rows = []
    for model in R["0"]["metrics"]:
        row = {"model": model}
        for met in ["acc", "prec", "rec", "f1", "macro_f1", "auc"]:
            vals = [R[s]["metrics"][model].get(met) for s in R]
            if None in vals:
                continue
            row[met] = 100 * np.mean(vals); row[met + "_sd"] = 100 * np.std(vals, ddof=1)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, f"summary_{name}.csv"), index=False)
    info = {s: R[s]["info"] for s in R}
    extra = {
        "tau": [info[s]["tau"] for s in info],
        "routing_test": [round(info[s]["routing_rate_test"], 4) for s in info],
        "gates_mean": {v: float(np.mean([info[s]["gates_test_mean"][v] for s in info])) for v in "LSC"},
        "gates_by_class": {c: {v: float(np.mean([info[s]["gates_test_by_class"][c][v] for s in info])) for v in "LSC"} for c in "01"},
        "full_cfg": [(info[s]["HyFND full (L + S + C, gated)"]["d"], info[s]["HyFND full (L + S + C, gated)"]["wd"],
                      info[s]["HyFND full (L + S + C, gated)"]["params"]) for s in info],
        "n": (info["0"]["n_train"], info["0"]["n_val"], info["0"]["n_test"]),
        "mcnemar_p_vs": {k: [round(info[s]["mcnemar_vs"][k]["p"], 4) for s in info] for k in info["0"]["mcnemar_vs"]},
    }
    return df, extra


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    df, extra = summarize(sys.argv[1])
    print(df.round(2).to_string(index=False))
    print(json.dumps(extra, indent=1))
