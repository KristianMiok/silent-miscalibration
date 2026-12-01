"""EDS-2026-0083.R1 -> R2: the main-text analysis (Protocol B, local-only and combined tracks)
on another master table, in practice the re-aligned one written by rev2_eds_realign_master.py.

Per modelling unit and track: benchmark set, low-accuracy pool and domain rebuilt from the given
table; the 12 predictors of the GLM and GAM re-selected on the clean data (same VIF procedure);
four members fitted to the clean, contaminated and null training sets; Platt maps from the clean
out-of-fold predictions; coverage of the benchmark, coverage of the null, net inflation, and the
basin-blocked cross-validated AUC of the clean and of the contaminated consensus. Design, seeds
and thresholds are those of R1. The work is cut into steps (predictor sets, clean cross-validation,
clean fit, and per level two fits and one cross-validation) that are written to
data/rev2_eds/pb_<tag>/ and skipped when present, so the run can be resumed.

This gives the numbers of Tables 2 and 3 on the new table, and the conformal step (leave-one-
basin-out, as in scripts/evaluate_protocol_b.py) from the same surfaces. Protocol A, the
upstream-only track and the figures come from the full pipeline.

Outputs: reports/rev2_eds/protocol_b_<tag>.csv (per condition, R1 values alongside),
         reports/rev2_eds/protocol_b_<tag>_units.csv (sizes of the sets, R1 alongside)
Usage: rev2_eds_protocol_b_table.py --master TABLE.csv --tag realigned [--entities ...]
       [--tracks ...] [--budget SECONDS] [--gate-only-if-miscovered] [--summarize]
"""
import argparse
import json
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

import rev2_eds_common as C
from rev2_eds_sens_clean_batches import cv_auc

GATE, THRESH = 0.70, 0.90


class Stop(Exception):
    """The time budget is used up; what is finished stays on disk."""


def step(path, fn, budget):
    """Result of fn(), computed once and kept in `path`; not started when the budget is used up."""
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    if not budget.left():
        raise Stop
    t0 = time.time()
    v = fn()
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(v, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.rename(path)
    print(f"{path.parent.name} {path.stem}: {time.time() - t0:.0f}s", flush=True)
    return v


def run(args):
    warnings.simplefilter("ignore")
    rpb = C.load_runner()
    from sdm_robustness.pipeline.core import clean_predictors, get_track_columns
    budget = C.Budget(args.budget)
    root = C.WORK / f"pb_{args.tag}"
    todo = 0
    for entity in (args.entities or rpb.ENTITIES):
        edir = C.edir_of(entity)
        inp = None
        for track in args.tracks:
            d = root / f"{edir}__{track}"
            if all((d / f"L{l}.done").exists() for l in C.LEVELS):
                continue
            try:
                if inp is None:
                    if not budget.left():
                        raise Stop
                    inp = C.entity_inputs_table(entity, args.master, args.tag)
                bench, pool, acc = inp["benchmark"], inp["pool"], inp["acc"]
                d.mkdir(parents=True, exist_ok=True)

                def select():
                    full = clean_predictors(bench, get_track_columns(bench, track),
                                            missing_threshold_pct=rpb.MISSING_THRESHOLD_PCT)
                    med = bench[full].median(numeric_only=True)
                    neg = acc.sample(n=min(len(bench), len(acc)), replace=False, random_state=rpb.SEED)
                    X = pd.concat([bench[full].fillna(med), neg[full].fillna(med)], axis=0).reset_index(drop=True)
                    return {"full": full,
                            "reduced": C.vif_select(X, np.r_[np.ones(len(bench)), np.zeros(len(neg))].astype(int))}

                def members(pres):
                    return C.fit_members(rpb, bench, acc, pres, reduced, full)[C.ALGOS].to_numpy(dtype=float)

                def oof(pres):
                    return C.cv_oof(rpb, bench, acc, pres, reduced, full, nested=False)[0][["fold", "y"] + C.ALGOS]

                if (d / "clean.pkl").exists():          # one unit was done before the steps were split
                    with open(d / "clean.pkl", "rb") as f:
                        cl = pickle.load(f)
                    full, reduced, o0, m0 = cl["full"], cl["reduced"], cl["o0"], np.asarray(cl["members"], dtype=float)
                else:
                    sets = step(d / "sets.pkl", select, budget)
                    full, reduced = sets["full"], sets["reduced"]
                    o0 = step(d / "cv0.pkl", lambda: oof(C.contaminated_presences(rpb, bench, pool, 0)), budget)
                    m0 = step(d / "fit0.pkl", lambda: members(bench.copy()), budget)
                maps = {a: C.platt_map(o0[a].to_numpy(dtype=float), o0["y"].to_numpy(dtype=int)) for a in C.ALGOS}
                b = np.column_stack([maps[a](m0[:, k]) for k, a in enumerate(C.ALGOS)]).mean(axis=1)
                for level in C.LEVELS:
                    if (d / f"L{level}.done").exists():
                        continue
                    row = {"entity_dir": edir, "track": track, "level": level, "n_presences": len(bench),
                           "pool": len(pool), "domain": len(acc), "basins": int(bench["basin_id"].nunique())}
                    if int(round(len(bench) * level / 100.0)) <= len(pool):
                        pres = C.contaminated_presences(rpb, bench, pool, level)
                        fitted = {"cont": step(d / f"fit_cont_L{level}.pkl", lambda: members(pres), budget),
                                  "null": step(d / f"fit_null_L{level}.pkl",
                                               lambda: members(C.null_presences(rpb, bench, level)), budget)}
                        for name, mm in fitted.items():
                            v = np.column_stack([maps[a](mm[:, k]) for k, a in enumerate(C.ALGOS)])
                            lo, hi = np.percentile(v, [2.5, 97.5], axis=1)
                            row[f"coverage_{name}"] = float(np.mean((b >= lo) & (b <= hi)))
                            row[f"div_{name}"] = float(np.mean(v.mean(axis=1) - b))
                        row["auc_clean"] = cv_auc(o0, maps)
                        # the gate on the contaminated model decides only where coverage is below 0.90
                        if not args.gate_only_if_miscovered or row["coverage_cont"] < THRESH:
                            row["auc_cont"] = cv_auc(step(d / f"cv_L{level}.pkl", lambda: oof(pres), budget), maps)
                    with open(d / f"L{level}.json", "w") as f:
                        json.dump(row, f)
                    (d / f"L{level}.done").touch()
            except Stop:
                todo += 1
    print(f"unit-track pairs still to do: {todo}")
    return todo


def lobo_conformal(b, lo, hi, basin, alpha=0.05):
    """Leave-one-basin-out split conformal as in scripts/evaluate_protocol_b.conformal_row:
    for each basin the margin q is the finite-sample (1 - alpha) quantile of the scores
    max(lo - b, b - hi, 0) on all other basins, and the interval becomes [lo - q, hi + q].
    Coverage is pooled over sites; widths are per-basin medians weighted by the number of sites."""
    s = np.clip(np.maximum(lo - b, b - hi), 0.0, None)
    width = hi - lo
    n_test, cov, w_unc, w_cor, qs = [], [], [], [], []
    for g in pd.unique(basin[~pd.isna(basin)]):
        test = basin == g
        cal = s[~test]
        if len(cal) == 0:
            continue
        q = float(np.quantile(cal, min(1.0, np.ceil((len(cal) + 1) * (1 - alpha)) / len(cal)), method="higher"))
        n_test.append(int(test.sum()))
        cov.append(float(np.mean((b[test] >= lo[test] - q) & (b[test] <= hi[test] + q))))
        w_unc.append(float(np.median(width[test])))
        w_cor.append(float(np.median(width[test] + 2 * q)))
        qs.append(q)
    w = np.asarray(n_test, dtype=float)
    return {"coverage_conformal": float(np.sum(np.asarray(cov) * w) / w.sum()),
            "width_ratio": float(np.average(w_cor, weights=w) / np.average(w_unc, weights=w)),
            "median_q_hat": float(np.median(qs))}


def conformal_rows(tag):
    """The conformal step for every finished condition, from the surfaces kept by run()."""
    root = C.WORK / f"pb_{tag}"
    rows = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        edir, track = d.name.split("__")
        with open(C.WORK / f"inputs_{tag}" / f"{edir}.pkl", "rb") as f:
            basin = pickle.load(f)["acc"]["basin_id"].to_numpy()
        if (d / "clean.pkl").exists():
            with open(d / "clean.pkl", "rb") as f:
                cl = pickle.load(f)
            o0, m0 = cl["o0"], np.asarray(cl["members"], dtype=float)
        elif (d / "fit0.pkl").exists():
            with open(d / "cv0.pkl", "rb") as f:
                o0 = pickle.load(f)
            with open(d / "fit0.pkl", "rb") as f:
                m0 = pickle.load(f)
        else:
            continue
        maps = {a: C.platt_map(o0[a].to_numpy(dtype=float), o0["y"].to_numpy(dtype=int)) for a in C.ALGOS}
        b = np.column_stack([maps[a](m0[:, k]) for k, a in enumerate(C.ALGOS)]).mean(axis=1)
        for level in C.LEVELS:
            out = d / f"conformal_L{level}.json"
            if not out.exists():
                if not (d / f"fit_cont_L{level}.pkl").exists():
                    continue
                with open(d / f"fit_cont_L{level}.pkl", "rb") as f:
                    mm = pickle.load(f)
                v = np.column_stack([maps[a](mm[:, k]) for k, a in enumerate(C.ALGOS)])
                lo, hi = np.percentile(v, [2.5, 97.5], axis=1)
                with open(out, "w") as f:
                    json.dump({"entity_dir": edir, "track": track, "level": level, **lobo_conformal(b, lo, hi, basin)}, f)
            with open(out) as f:
                rows.append(json.load(f))
    return pd.DataFrame(rows)


def summarize(tag):
    rows = []
    for p in sorted((C.WORK / f"pb_{tag}").glob("*/L*.json")):
        with open(p) as f:
            rows.append(json.load(f))
    d = pd.DataFrame(rows)
    if d.empty or "coverage_cont" not in d:
        print("nothing to summarise yet")
        return 1
    if "auc_cont" not in d:
        d["auc_cont"] = np.nan
    d = d.dropna(subset=["coverage_cont"]).rename(columns={"coverage_cont": "coverage", "coverage_null": "null_coverage"})
    d["net_inflation"] = d["div_cont"] - d["div_null"]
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
         .merge(oos[oos["level"] > 0][["entity_dir", "track", "level", "auc"]].rename(columns={"auc": "auc_cont_r1"}),
                on=["entity_dir", "track", "level"], how="left"))
    d["miscovered_r1"] = d["coverage_r1"] < THRESH
    cf = conformal_rows(tag)
    r1c = pd.read_csv(C.R1 / "protocol_b_platt_panel.csv")
    r1c = r1c[r1c["method"] == "platt"][["entity_dir", "track", "level", "coverage_conformal", "width_inflation_factor"]]
    r1c = r1c.rename(columns={"coverage_conformal": "coverage_conformal_r1", "width_inflation_factor": "width_ratio_r1"})
    d = d.merge(cf, on=["entity_dir", "track", "level"], how="left").merge(r1c, on=["entity_dir", "track", "level"], how="left")
    C.OUT.mkdir(parents=True, exist_ok=True)
    d.drop(columns=["div_cont", "div_null"]).round(4).to_csv(C.OUT / f"protocol_b_{tag}.csv", index=False)
    s1 = pd.read_csv(C.R1 / "table_s1_units.csv")
    u = d.drop_duplicates("entity_dir")[["entity_dir", "n_presences", "pool", "domain", "basins"]]
    u = u.merge(s1, on="entity_dir", how="left", suffixes=("", "_r1"))
    u.to_csv(C.OUT / f"protocol_b_{tag}_units.csv", index=False)
    pd.set_option("display.width", 230)
    print(u.iloc[:, :9].to_string(index=False))
    for name, g in (("local-only and combined", d[d["track"].isin(C.MAIN_TRACKS)]), ("upstream-only", d[d["track"] == "upstream_only"])):
        if g.empty:
            continue
        t = g.groupby("level").agg(conditions=("coverage", "size"), coverage=("coverage", "mean"), coverage_r1=("coverage_r1", "mean"),
                                   lowest=("coverage", "min"), null_coverage=("null_coverage", "mean"),
                                   net_inflation=("net_inflation", "mean"), net_inflation_r1=("net_inflation_r1", "mean"),
                                   miscovered=("miscovered", "sum"), silent=("silent", "sum"), miscovered_r1=("miscovered_r1", "sum"))
        print(f"\n{name}:")
        print(t.round(4).to_string())
        same = (g["coverage_conformal"] - g["coverage"]).abs() < 1e-12
        print(f"conformal step, {len(g)} conditions: mean coverage {g['coverage'].mean():.3f} -> {g['coverage_conformal'].mean():.3f} "
              f"(range after {g['coverage_conformal'].min():.3f}-{g['coverage_conformal'].max():.3f}; unchanged in {int(same.sum())}; "
              f"below 0.90 after: {int((g['coverage_conformal'] < THRESH).sum())}); R1 on the same conditions "
              f"{g['coverage_r1'].mean():.3f} -> {g['coverage_conformal_r1'].mean():.3f}; "
              f"width ratio where coverage changed: median {g.loc[~same, 'width_ratio'].median():.2f}, max {g['width_ratio'].max():.2f}")
        m = g[g["miscovered"]]
        print("conditions below 0.90:")
        print(m[["entity_dir", "track", "level", "coverage", "coverage_r1", "auc_clean", "auc_cont", "auc_cont_r1", "silent",
                 "coverage_conformal", "width_ratio"]].round(3).to_string(index=False))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", default=None)
    ap.add_argument("--tag", default="realigned")
    ap.add_argument("--entities", nargs="*", default=None)
    ap.add_argument("--tracks", nargs="*", default=C.MAIN_TRACKS)
    ap.add_argument("--budget", type=float, default=0)
    ap.add_argument("--gate-only-if-miscovered", action="store_true",
                    help="cross-validate the contaminated model only where coverage is below 0.90 (saves time; "
                         "auc_cont is then empty for the other conditions)")
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        sys.exit(summarize(args.tag))
    if not args.master:
        sys.exit("--master TABLE.csv is required")
    todo = run(args)
    sys.exit(3 if todo else summarize(args.tag))


if __name__ == "__main__":
    main()
