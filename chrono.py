"""Chronological evaluation. FakeNewsNet gives no publication dates, but each story lists the IDs of the tweets
that shared it; tweet IDs are Twitter 'snowflake' IDs whose top bits encode the posting time in milliseconds.
A story's date = the time of its earliest tweet. Stories without tweets are left out.
Split: oldest 70% train, next 10% validation, newest 20% test. For comparison, the same subset is also
evaluated with random stratified 70/10/20 splits (seeds 0-4)."""
import json, os, sys
import numpy as np
import pandas as pd

import rev_experiments as R
from prep import load as raw_load, norm_key
from run_experiments import OUT, split

TW_EPOCH_MS = 1288834974657  # Twitter snowflake epoch


def first_tweet_ms(cell):
    if not isinstance(cell, str) or not cell.strip():
        return np.nan
    ids = [int(t) for t in cell.split() if t.isdigit()]
    if not ids:
        return np.nan
    # snowflake IDs (from 4 Nov 2010) carry their time; older sequential IDs are dated at the snowflake epoch
    return min(float(i >> 22) + TW_EPOCH_MS if i >= 10 ** 14 else float(TW_EPOCH_MS) for i in ids)


def dates(name):
    """Earliest-tweet date for every cleaned headline, matched back through the dedup key."""
    raw = []
    for f in ("fake", "real"):
        d = pd.read_csv(os.path.join(os.path.dirname(__file__), "data", f"{name}_{f}.csv"), dtype=str)
        raw.append(d)
    raw = pd.concat(raw, ignore_index=True)
    raw["t"] = raw["tweet_ids"].map(first_tweet_ms)
    clean = pd.read_csv(os.path.join(OUT, f"{name}_clean.csv"), dtype={"id": str})
    t = clean["id"].map(dict(zip(raw["id"], raw["t"])))
    return t.values


def main(name, mode):
    df, S, E, K = R.load(name)
    t = dates(name)
    ok = np.where(~np.isnan(t))[0]
    y = df.label.values
    stats = {"n_all": len(df), "n_dated": int(len(ok)), "fake_share_dated": float(y[ok].mean()),
             "first": pd.to_datetime(np.nanmin(t), unit="ms").strftime("%Y-%m-%d"),
             "last": pd.to_datetime(np.nanmax(t), unit="ms").strftime("%Y-%m-%d")}
    order = ok[np.argsort(t[ok], kind="stable")]
    n = len(order); a, b = int(0.7 * n), int(0.8 * n)
    tr, va, te = order[:a], order[a:b], order[b:]
    stats.update(train_period=[pd.to_datetime(t[tr].min(), unit="ms").strftime("%Y-%m-%d"),
                               pd.to_datetime(t[tr].max(), unit="ms").strftime("%Y-%m-%d")],
                 test_period=[pd.to_datetime(t[te].min(), unit="ms").strftime("%Y-%m-%d"),
                              pd.to_datetime(t[te].max(), unit="ms").strftime("%Y-%m-%d")],
                 fake_share=[float(y[tr].mean()), float(y[va].mean()), float(y[te].mean())])
    print(name, stats, flush=True)
    json.dump(stats, open(os.path.join(OUT, f"chrono_stats_{name}.json"), "w"), indent=1)
    logf = open(os.path.join(OUT, f"revlog_{name}.txt"), "a")
    log = lambda s: (print(s, flush=True), logf.write(s + "\n"), logf.flush())
    if mode == "chrono":
        r = R.run_split(name, df, S, E, K, tr, va, te, 0, "chrono", log=log)
        json.dump(r, open(os.path.join(OUT, f"rev_{name}_chrono_seed0.json"), "w"), indent=1)
    else:  # random splits restricted to the same dated subset
        for s in [int(x) for x in mode.split(",")]:
            a_, b_, c_ = split(y[ok], s)
            r = R.run_split(name, df, S, E, K, ok[a_], ok[b_], ok[c_], s, "datedrandom", log=log)
            json.dump(r, open(os.path.join(OUT, f"rev_{name}_datedrandom_seed{s}.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
