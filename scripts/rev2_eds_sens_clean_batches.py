"""EDS-2026-0083.R1 -> R2: does the Protocol B result depend on the records with inconsistent
sub-catchment IDs?

In the master table, 9,116 records (7.9%) carry a sub-catchment ID whose other records lie more
than 5 km away; predictors and basin IDs are attached by that ID. Nearly all of them are in the
WoCID batches WI, WJ and WK (21-32% of each), with 6% in WH and at most 1% in every other batch
(rev2_eds_id_audit.py). Records alone in a wrong sub-catchment cannot be detected this way, so
flagged records are not simply dropped: the whole analysis is repeated on the batches in which
the problem is absent (all but WH-WK).

Per unit and track (local-only, combined): the benchmark set, the low-accuracy pool and the
modelling domain are rebuilt from those batches; the 12 predictors of the GLM and GAM are
re-selected on the clean subset (same procedure); the four members are fitted to the clean, the
contaminated and the null training sets; Platt maps come from the clean out-of-fold predictions;
coverage, net inflation and the out-of-sample gate are computed as in R1. A level is run only
if the subset pool can supply it.

Reading fixed before the run, over the units and levels available:
  (1) mean coverage falls with contamination level and stays above 0.95 for the null;
  (2) net inflation is positive at every level and rises with level;
  (3) the units miscovered at L20 in R1 (A. astacus, A. torrentium, F. limosus, P. leniusculus)
      are again the least well covered, and conditions below 0.90 pass the gate.
If (1) and (2) hold, the findings of the paper do not rest on the affected records, and the
revision can proceed while the table is corrected. If they fail, the R1 results cannot be
separated from the ID problem and the analysis has to wait for a corrected table.

Outputs: reports/rev2_eds/sens_clean_batches.csv (per condition, with the R1 values alongside),
         reports/rev2_eds/sens_clean_batches_units.csv (sizes of the subsets)
Usage: rev2_eds_sens_clean_batches.py [--entities ...] [--tracks ...] [--budget SECONDS] [--summarize]
"""
import argparse
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import rev2_eds_common as C

PART = C.WORK / "sens_clean_batches"
GATE, THRESH = 0.70, 0.90
DEFAULT_UNITS = ["Astacus astacus", "Austropotamobius torrentium (pooled)", "Faxonius limosus (alien)",
                 "Pacifastacus leniusculus (alien)", "Pontastacus leptodactylus (pooled)",
                 "Austropotamobius fulcisianus (pooled)"]


def cv_auc(oof, maps):
    s = np.column_stack([maps[a](oof[a].to_numpy(dtype=float)) for a in C.ALGOS]).mean(axis=1)
    per = []
    for f in sorted(oof["fold"].unique()):
        m = (oof["fold"] == f).to_numpy()
        y = oof.loc[m, "y"].to_numpy()
        if len(np.unique(y)) == 2:
            per.append(roc_auc_score(y, s[m]))
    return float(np.mean(per))


def run(args):
    warnings.simplefilter("ignore")
    rpb = C.load_runner()
    from sdm_robustness.pipeline.core import clean_predictors, get_track_columns
    budget = C.Budget(args.budget)
    todo = 0
    PART.mkdir(parents=True, exist_ok=True)
    for entity in args.entities:
        edir = C.edir_of(entity)
        inp = None
        for track in args.tracks:
            out = PART / f"{edir}__{track}.json"
            if out.exists():
                continue
            if not budget.left():
                todo += 1
                continue
            if inp is None:
                inp = C.entity_inputs_clean_batches(entity)
            bench, pool, acc = inp["benchmark"], inp["pool"], inp["acc"]
            t0 = time.time()
            full = clean_predictors(bench, get_track_columns(bench, track), missing_threshold_pct=rpb.MISSING_THRESHOLD_PCT)
            med = bench[full].median(numeric_only=True)
            neg = acc.sample(n=min(len(bench), len(acc)), replace=False, random_state=rpb.SEED)
            X = pd.concat([bench[full].fillna(med), neg[full].fillna(med)], axis=0).reset_index(drop=True)
            reduced = C.vif_select(X, np.r_[np.ones(len(bench)), np.zeros(len(neg))].astype(int))
            clean_pres = C.contaminated_presences(rpb, bench, pool, 0)
            o0, _ = C.cv_oof(rpb, bench, acc, clean_pres, reduced, full, nested=False)
            maps = {a: C.platt_map(o0[a].to_numpy(dtype=float), o0["y"].to_numpy(dtype=int)) for a in C.ALGOS}
            auc_clean = cv_auc(o0, maps)

            def surface(pres):
                m = C.fit_members(rpb, bench, acc, pres, reduced, full)
                return np.column_stack([maps[a](m[a].to_numpy(dtype=float)) for a in C.ALGOS])

            b = surface(bench.copy()).mean(axis=1)
            rows = []
            for level in C.LEVELS:
                need = int(round(len(bench) * level / 100.0))
                if need > len(pool):
                    continue
                pres = C.contaminated_presences(rpb, bench, pool, level)
                cs, ns = surface(pres), surface(C.null_presences(rpb, bench, level))
                res = {}
                for name, v in (("cont", cs), ("null", ns)):
                    lo, hi = np.percentile(v, [2.5, 97.5], axis=1)
                    res[f"coverage_{name}"] = float(np.mean((b >= lo) & (b <= hi)))
                    res[f"div_{name}"] = float(np.mean(v.mean(axis=1) - b))
                oc, _ = C.cv_oof(rpb, bench, acc, pres, reduced, full, nested=False)
                rows.append({"entity_dir": edir, "track": track, "level": level, "n_presences": len(bench),
                             "pool": len(pool), "domain": len(acc), "n_predictors": len(full),
                             "coverage": res["coverage_cont"], "null_coverage": res["coverage_null"],
                             "net_inflation": res["div_cont"] - res["div_null"], "auc_clean": auc_clean,
                             "auc_cont": cv_auc(oc, maps)})
            with open(out, "w") as f:
                json.dump(rows, f)
            print(f"{edir} {track}: n {len(bench)}, pool {len(pool)}, domain {len(acc)}, levels "
                  f"{[r['level'] for r in rows]}, {time.time() - t0:.0f}s", flush=True)
    return todo


def summarize():
    rows = []
    for p in sorted(PART.glob("*.json")):
        with open(p) as f:
            rows += json.load(f)
    if not rows:
        print("nothing to summarise yet")
        return 1
    d = pd.DataFrame(rows)
    d["miscovered"] = d["coverage"] < THRESH
    d["silent"] = d["miscovered"] & (d["auc_clean"] >= GATE) & (d["auc_cont"] >= GATE)
    r1 = pd.read_csv(C.R1 / "protocol_b_platt_panel.csv")
    r1 = r1[r1["method"] == "platt"][["entity_dir", "track", "level", "coverage"]].rename(columns={"coverage": "coverage_r1"})
    bins = pd.read_csv(C.R1 / "protocol_b_platt_bins.csv")
    bins = bins[bins["method"] == "platt"]
    net = (bins.assign(w=bins["n"] * bins["excess"]).groupby(["entity_dir", "track", "level"])
           .apply(lambda g: g["w"].sum() / g["n"].sum()).rename("net_inflation_r1").reset_index())
    oos = pd.read_csv(C.R1 / "protocol_b_platt_oos.csv")
    oos = oos[oos["method"] == "platt"]
    d = (d.merge(r1, on=["entity_dir", "track", "level"], how="left").merge(net, on=["entity_dir", "track", "level"], how="left")
         .merge(oos[oos["level"] == 0][["entity_dir", "track", "auc"]].rename(columns={"auc": "auc_clean_r1"}),
                on=["entity_dir", "track"], how="left"))
    C.OUT.mkdir(parents=True, exist_ok=True)
    d.round(4).to_csv(C.OUT / "sens_clean_batches.csv", index=False)
    u = d.drop_duplicates(["entity_dir"])[["entity_dir", "n_presences", "pool", "domain"]]
    u.to_csv(C.OUT / "sens_clean_batches_units.csv", index=False)
    pd.set_option("display.width", 220)
    print("subsets (batches other than WH-WK):")
    print(u.to_string(index=False))
    print("\nper condition, clean batches against R1:")
    print(d[["entity_dir", "track", "level", "coverage", "coverage_r1", "null_coverage", "net_inflation",
             "net_inflation_r1", "auc_clean", "auc_cont", "miscovered", "silent"]].round(3).to_string(index=False))
    s = d.groupby("level").agg(conditions=("coverage", "size"), coverage=("coverage", "mean"),
                               coverage_r1=("coverage_r1", "mean"), null_coverage=("null_coverage", "mean"),
                               net_inflation=("net_inflation", "mean"), net_inflation_r1=("net_inflation_r1", "mean"),
                               miscovered=("miscovered", "sum"), silent=("silent", "sum"))
    print("\nmean over the conditions available at each level (R1 on the same conditions):")
    print(s.round(4).to_string())
    cov, net_ = s["coverage"].to_numpy(), s["net_inflation"].to_numpy()
    c1 = bool((np.diff(cov) < 0).all() and (s["null_coverage"] > 0.95).all())
    c2 = bool((net_ > 0).all() and (np.diff(net_) > 0).all())
    print(f"criterion (1), coverage falls with level and the null stays above 0.95: {'MET' if c1 else 'NOT MET'}")
    print(f"criterion (2), net inflation positive and rising: {'MET' if c2 else 'NOT MET'}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entities", nargs="*", default=DEFAULT_UNITS)
    ap.add_argument("--tracks", nargs="*", default=C.MAIN_TRACKS)
    ap.add_argument("--budget", type=float, default=0)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        sys.exit(summarize())
    todo = run(args)
    sys.exit(3 if todo else summarize())


if __name__ == "__main__":
    main()
