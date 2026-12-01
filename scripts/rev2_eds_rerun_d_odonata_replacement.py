"""EDS-2026-0083.R1 -> R2, rerun (d): Reviewer 2 on the additive design of the Odonata check.

In R1 the Odonata contamination is additive: every high-accuracy presence of Pyrrhosoma nymphula
is kept and low-accuracy presences are added, so the training set grows with the level. The
crayfish design replaces benchmark presences and keeps the sample size. Here the Odonata check
is repeated with the crayfish design:

  benchmark          High + background, seed 0 (as in R1)
  contaminated(L, r) High[keep] + Low[sel] + background, seed 1000 + r: L% of the high-accuracy
                     presences are replaced by low-accuracy presences drawn without replacement
  null(L, r)         High[keep] + High[dup] + background, seed 1000 + r: the same retained
                     presences, the replaced ones duplicated from the retained ones (drawn with
                     replacement), as in the crayfish null

Data, predictors (bio_1-bio_19 at record points), model (random forest, 300 trees,
min_samples_leaf 2), background, bands, evaluation domains (all records; records never used in a
fit and sharing no climate vector with one) and the minimum of 200 records per band are those of
rev_eds_odonata_null.py. Net inflation = contaminated minus null, paired by replicate; 95%
interval over the 30 paired differences.

Reading fixed before the run, on each domain:
  (1) outside the core, net inflation is positive in the bands [0, 0.1) and [0.1, 0.3) at L3,
      L10 and L20, rises with level, and its 95% paired interval excludes zero at L10 and L20;
  (2) net inflation in the core band [0.7, 1.0) lies below that of the [0.1, 0.3) band at every
      level.
A criterion is not evaluated on a band with fewer than 200 records. If (1) holds, the two
systems agree under one design and the additive analysis of R1 becomes the sensitivity; if it
fails, the cross-taxon claim is limited to the additive design and the text says so.

Outputs: reports/rev2_eds/rerun_d_odonata_replacement_reps.csv (per replicate),
         reports/rev2_eds/rerun_d_odonata_replacement_bands.csv (summary, with the additive
         values of R1 alongside).
Usage: rev2_eds_rerun_d_odonata_replacement.py [--budget SECONDS]
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

import rev2_eds_common as C

FB = C.REPO.parent / "filter_bias"
ANNOT = FB / "reports/odonata_de_annotated.csv"
ENV = [f"bio_{i}" for i in range(1, 20)]
LON_MIN, LON_MAX, LAT_MIN, LAT_MAX = 5.5, 15.5, 47.0, 55.5
BANDS = [0.0, 0.1, 0.3, 0.5, 0.7, 1.0001]
TARGET = "Pyrrhosoma nymphula"
REPS, NBG, N_TREES, MIN_N = 30, 10000, 300, 200
PART = C.WORK / "odonata_replacement"


def rf_predict(X_tr, y_tr, X_dom, seed):
    rf = RandomForestClassifier(n_estimators=N_TREES, n_jobs=-1, random_state=seed, min_samples_leaf=2)
    rf.fit(X_tr, y_tr)
    return rf.predict_proba(X_dom)[:, 1]


def q025(s):
    return float(np.percentile(s, 2.5))


def q975(s):
    return float(np.percentile(s, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=0)
    args = ap.parse_args()
    if not ANNOT.exists():
        sys.exit(f"missing {ANNOT}")
    budget = C.Budget(args.budget)
    df = pd.read_csv(ANNOT)
    inbox = (df["decimalLongitude"].between(LON_MIN, LON_MAX) & df["decimalLatitude"].between(LAT_MIN, LAT_MAX))
    df = df[inbox].dropna(subset=ENV).reset_index(drop=True)
    tgt = df["species"] == TARGET
    X_high = df.loc[tgt & (df["accuracy_class"] == "High"), ENV].to_numpy()
    X_low = df.loc[tgt & (df["accuracy_class"] == "Low"), ENV].to_numpy()
    bg_pool = df.loc[~tgt, ENV]
    bg = bg_pool.sample(n=min(NBG, len(bg_pool)), random_state=0)
    X_bg, X_dom, n_high = bg.to_numpy(), df[ENV].to_numpy(), len(X_high)
    key = pd.util.hash_pandas_object(df[ENV], index=False).to_numpy()
    used = tgt.to_numpy().copy()
    used[bg.index.to_numpy()] = True
    domains = {"full": np.ones(len(df), dtype=bool), "held_out": ~np.isin(key, np.unique(key[used]))}
    print(f"{len(df)} records; target {n_high} High, {len(X_low)} Low; background {len(X_bg)}; held-out domain "
          f"{int(domains['held_out'].sum())} records")

    PART.mkdir(parents=True, exist_ok=True)
    bpath = PART / "benchmark.npy"
    if bpath.exists():
        p_bench = np.load(bpath)
    else:
        p_bench = rf_predict(np.vstack([X_high, X_bg]), np.r_[np.ones(n_high), np.zeros(len(X_bg))], X_dom, seed=0)
        np.save(bpath, p_bench)
    band = pd.cut(pd.Series(p_bench), BANDS, right=False, include_lowest=True)
    cats = [str(c) for c in band.cat.categories]
    codes = band.cat.codes.to_numpy()
    K = len(cats)
    y = np.r_[np.ones(n_high), np.zeros(len(X_bg))]

    todo = 0
    for L in C.LEVELS:
        k = int(round(L / 100.0 * n_high))
        assert k <= len(X_low), f"L{L}: {k} low-accuracy presences needed, {len(X_low)} available"
        rng = np.random.default_rng(L)
        rng_null = np.random.default_rng(100 + L)
        for rep in range(REPS):
            keep = rng.choice(n_high, size=n_high - k, replace=False)
            sel = rng.choice(len(X_low), size=k, replace=False)
            dup = rng_null.choice(keep, size=k, replace=True)
            path = PART / f"L{L}_rep{rep:02d}.csv"
            if path.exists():
                continue
            if not budget.left():
                todo += 1
                continue
            rows = []
            for arm, X_add in (("contaminated", X_low[sel]), ("null", X_high[dup])):
                d = rf_predict(np.vstack([X_high[keep], X_add, X_bg]), y, X_dom, seed=1000 + rep) - p_bench
                for name, m in domains.items():
                    s = np.bincount(codes[m], weights=d[m], minlength=K)
                    n = np.bincount(codes[m], minlength=K)
                    rows += [{"domain": name, "level": L, "rep": rep, "arm": arm, "band_index": j, "band": cats[j],
                              "n": int(n[j]), "mean_div": s[j] / n[j]} for j in range(K) if n[j]]
            pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6f")
    if todo:
        print(f"replicates still to do: {todo}")
        sys.exit(3)

    reps = pd.concat([pd.read_csv(p, keep_default_na=False, na_values=[""]) for p in sorted(PART.glob("L*_rep*.csv"))],
                     ignore_index=True)
    C.OUT.mkdir(parents=True, exist_ok=True)
    reps.to_csv(C.OUT / "rerun_d_odonata_replacement_reps.csv", index=False, float_format="%.6f")
    w = reps.pivot_table(index=["domain", "level", "band_index", "band", "n", "rep"], columns="arm",
                         values="mean_div").reset_index()
    w["net"] = w["contaminated"] - w["null"]
    summ = (w.groupby(["domain", "level", "band_index", "band", "n"])
            .agg(cont_mean=("contaminated", "mean"), null_mean=("null", "mean"), net_mean=("net", "mean"),
                 net_lo=("net", q025), net_hi=("net", q975)).reset_index())
    add = pd.read_csv(C.R1 / "odonata_null_bands.csv")[["domain", "level", "band_index", "excess_mean", "excess_lo",
                                                         "excess_hi"]]
    summ = summ.merge(add.rename(columns={"excess_mean": "additive_net_mean", "excess_lo": "additive_net_lo",
                                          "excess_hi": "additive_net_hi"}), on=["domain", "level", "band_index"],
                      how="left")
    summ.round(5).to_csv(C.OUT / "rerun_d_odonata_replacement_bands.csv", index=False)
    for name in domains:
        s = summ[summ["domain"] == name]
        print(f"\n{name}: net inflation by band, replacement (this rerun) against addition (R1)")
        for _, r in s.iterrows():
            print(f"  L{int(r['level']):>2} {r['band']:12s} n={int(r['n']):>6}  replacement {r['net_mean']:+.4f} "
                  f"[{r['net_lo']:+.4f}, {r['net_hi']:+.4f}]   addition {r['additive_net_mean']:+.4f}")
    print("\nreading fixed before the run:")
    for name in domains:
        s = summ[summ["domain"] == name]
        res = []
        for j in (0, 1):
            e = s[s["band_index"] == j].set_index("level").reindex(C.LEVELS)
            if e["n"].isna().any() or e["n"].min() < MIN_N:
                res.append(f"{cats[j]} not evaluable")
                continue
            m = e["net_mean"].to_numpy()
            ok = bool((m > 0).all() and (np.diff(m) > 0).all() and (e.loc[[10, 20], "net_lo"] > 0).all())
            res.append(f"{cats[j]} " + "/".join(f"{v:+.4f}" for v in m) + f" {'MET' if ok else 'NOT MET'}")
        e = s[s["band_index"] == 1].set_index("level").reindex(C.LEVELS)
        c = s[s["band_index"] == 4].set_index("level").reindex(C.LEVELS)
        if c["n"].isna().any() or c["n"].min() < MIN_N:
            res.append("(2) core band not evaluable")
        else:
            res.append("(2) core " + "/".join(f"{v:+.4f}" for v in c["net_mean"]) +
                       f" {'MET' if (c['net_mean'].to_numpy() < e['net_mean'].to_numpy()).all() else 'NOT MET'}")
        print(f"  {name}: (1) " + "; ".join(res))


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"\ntotal {time.time() - t0:.0f}s")
