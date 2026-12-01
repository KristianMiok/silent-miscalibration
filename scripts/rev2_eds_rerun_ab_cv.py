"""EDS-2026-0083.R1 -> R2, reruns (a) and (b): Reviewer 2 on data leakage in the predictor
selection of the GLM and GAM, and on TSS at a fixed threshold.

(a) In R1 the 12 predictors of the GLM and GAM were selected once per configuration on the full
    clean data (response-aware VIF elimination) and frozen. The fitted surfaces are unaffected,
    but the cross-validated AUC of those two members, and of the consensus, has seen the test
    folds through the selection. Here the selection is repeated inside every training fold
    (same procedure, same threshold and cap), on the data being cross-validated (clean at L0,
    contaminated at L3-L20), and the consensus is re-evaluated. The unsupervised screens
    (missing share, |r| > 0.98) do not use the response and stay as they are.
(b) TSS is reported at the fixed threshold of 0.5 (as in R1) and at the threshold that maximises
    it on each test fold (max-TSS, Youden's J). The second is an upper bound, because the
    threshold is tuned on the fold it is scored on.

Folds, background draws, seeds, members and Platt maps are those of R1 (rev_eds_protocol_b_cv.py,
rev_eds_protocol_b_calibrated.py): the consensus score is the mean of the four members after a
Platt map fitted on the clean out-of-fold predictions; with nested selection the maps of the GLM
and GAM are refitted on their nested clean out-of-fold predictions.

Reading fixed before the run:
  (1) gate. With the frozen sets, this script must reproduce the R1 values of
      reports/rev_eds/protocol_b_platt_oos.csv (the difference is reported; it should be at the
      level of the computing environment).
  (2) what can change. Only the gate status of a condition: a configuration passes if its clean
      consensus AUC is at least 0.70, and a miscovered condition is silent if its contaminated
      consensus AUC is at least 0.70. Coverage does not depend on this rerun. If nested selection
      moves a condition across 0.70, the counts of the paper change and the new counts are
      reported as they come out. Two miscovered L20 conditions of A. astacus are close to the
      gate in R1 (0.708 local-only, 0.722 combined).
  (3) max-TSS is descriptive; no claim depends on it.

Outputs
  data/rev2_eds/cv/<cell>/{oof.parquet, nested_sets.json}   record level, local
  reports/rev2_eds/rerun_a_nested_vif.csv    per cell: consensus AUC and TSS, frozen and nested
  reports/rev2_eds/rerun_a_gate.csv          per condition: coverage (R1), gate status, silent
  reports/rev2_eds/rerun_b_max_tss.csv       per configuration (clean): TSS at 0.5 and max-TSS
Usage: rev2_eds_rerun_ab_cv.py [--tracks local_only combined] [--entities ...] [--budget SECONDS]
       rev2_eds_rerun_ab_cv.py --summarize
"""
import argparse
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

import rev2_eds_common as C

CV = C.WORK / "cv"
GATE, THRESH = 0.70, 0.90


def fold_metrics(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    pred = s >= 0.5
    sens = pred[y == 1].mean()
    spec = (~pred[y == 0]).mean()
    return {"auc": roc_auc_score(y, s), "tss": sens + spec - 1, "max_tss": float(np.max(tpr - fpr))}


def score(oof, cols, maps):
    """Mean over folds of AUC, TSS at 0.5 and max-TSS for the calibrated consensus of `cols`."""
    s = np.column_stack([maps[c](oof[c].to_numpy(dtype=float)) for c in cols]).mean(axis=1)
    per = []
    for f in sorted(oof["fold"].unique()):
        m = (oof["fold"] == f).to_numpy()
        y = oof.loc[m, "y"].to_numpy()
        if len(np.unique(y)) == 2:
            per.append(fold_metrics(y, s[m]))
    return {k: float(np.mean([p[k] for p in per])) for k in per[0]} | {"n_folds": len(per)}


def run(args):
    warnings.simplefilter("ignore")
    rpb = C.load_runner()
    budget = C.Budget(args.budget)
    todo = done = 0
    for entity in (args.entities or rpb.ENTITIES):
        inp = None
        for track in args.tracks:
            for level in args.levels:
                cdir = CV / C.cell_name(entity, track, level)
                if (cdir / "oof.parquet").exists():
                    continue
                if not budget.left():
                    todo += 1
                    continue
                if inp is None:
                    inp = C.entity_inputs(entity)
                bench, acc = inp["benchmark"], inp["acc"]
                reduced, full = C.predictor_sets(rpb, bench, entity, track)
                t0 = time.time()
                pres = C.contaminated_presences(rpb, bench, inp["pool"], level)
                oof, chosen = C.cv_oof(rpb, bench, acc, pres, reduced, full, nested=True)
                cdir.mkdir(parents=True, exist_ok=True)
                with open(cdir / "nested_sets.json", "w") as f:
                    json.dump({"frozen": reduced, "per_fold": chosen}, f)
                oof.to_parquet(cdir / "oof.parquet", index=False)
                done += 1
                print(f"{cdir.name}: {time.time() - t0:.0f}s, {oof['fold'].nunique()} folds, n {len(oof)}", flush=True)
    print(f"cells written {done}, still to do {todo}")
    return todo


def summarize(tracks):
    rpb = C.load_runner()
    rows, tss_rows, missing = [], [], []
    for entity in rpb.ENTITIES:
        edir = C.edir_of(entity)
        for track in tracks:
            p0 = CV / C.cell_name(entity, track, 0) / "oof.parquet"
            if not p0.exists():
                missing.append(p0.parent.name)
                continue
            o0 = pd.read_parquet(p0)
            y0 = o0["y"].to_numpy(dtype=int)
            maps = {c: C.platt_map(o0[c].to_numpy(dtype=float), y0)
                    for c in C.ALGOS + ["glm_nested", "gam_nested"]}
            with open(p0.parent / "nested_sets.json") as f:
                sets = json.load(f)
            overlap = np.mean([len(set(v) & set(sets["frozen"])) for v in sets["per_fold"].values()])
            for level in [0] + C.LEVELS:
                p = CV / C.cell_name(entity, track, level) / "oof.parquet"
                if not p.exists():
                    missing.append(p.parent.name)
                    continue
                o = pd.read_parquet(p)
                fz = score(o, C.ALGOS, maps)
                ne = score(o, ["glm_nested", "gam_nested", "random_forest", "xgboost"], maps)
                row = {"entity_dir": edir, "track": track, "level": level, "n_folds": fz["n_folds"],
                       "auc_frozen": fz["auc"], "auc_nested": ne["auc"], "tss_frozen": fz["tss"],
                       "tss_nested": ne["tss"], "max_tss_frozen": fz["max_tss"], "max_tss_nested": ne["max_tss"]}
                for m in ("glm", "gam"):
                    row[f"auc_{m}_frozen"] = score(o, [m], maps)["auc"]
                    row[f"auc_{m}_nested"] = score(o, [f"{m}_nested"], maps)["auc"]
                rows.append(row)
                if level == 0:
                    tss_rows.append({"entity_dir": edir, "track": track, "auc": ne["auc"], "tss_at_0.5": ne["tss"],
                                     "max_tss": ne["max_tss"], "auc_frozen": fz["auc"], "tss_at_0.5_frozen": fz["tss"],
                                     "max_tss_frozen": fz["max_tss"],
                                     "mean_predictors_shared_with_frozen_set": overlap})
    if missing:
        print(f"{len(missing)} cells not yet run, e.g. {missing[:3]}")
    if not rows:
        return 1
    res = pd.DataFrame(rows)
    C.OUT.mkdir(parents=True, exist_ok=True)
    res.round(4).to_csv(C.OUT / "rerun_a_nested_vif.csv", index=False)
    pd.DataFrame(tss_rows).round(4).to_csv(C.OUT / "rerun_b_max_tss.csv", index=False)

    r1 = pd.read_csv(C.R1 / "protocol_b_platt_oos.csv")
    r1 = r1[r1["method"] == "platt"].rename(columns={"auc": "auc_r1", "tss": "tss_r1"})
    g = res.merge(r1, on=["entity_dir", "track", "level"])
    print(f"(1) gate: frozen sets against R1 protocol_b_platt_oos.csv, {len(g)} cells: max |diff| AUC "
          f"{(g['auc_frozen'] - g['auc_r1']).abs().max():.1e}, TSS {(g['tss_frozen'] - g['tss_r1']).abs().max():.1e}")

    d = res["auc_nested"] - res["auc_frozen"]
    print(f"\n(a) consensus AUC, nested minus frozen, {len(res)} cells: mean {d.mean():+.4f}, "
          f"min {d.min():+.4f}, max {d.max():+.4f}")
    for m in ("glm", "gam"):
        dm = res[f"auc_{m}_nested"] - res[f"auc_{m}_frozen"]
        print(f"    {m.upper()} member alone: mean {dm.mean():+.4f}, min {dm.min():+.4f}, max {dm.max():+.4f}")
    print(res.pivot_table(index="entity_dir", columns=["track", "level"], values="auc_nested").round(3).to_string())

    pan = pd.read_csv(C.R1 / "protocol_b_platt_panel.csv")
    pan = pan[pan["method"] == "platt"][["entity_dir", "track", "level", "coverage"]]
    clean = res[res["level"] == 0][["entity_dir", "track", "auc_frozen", "auc_nested"]].rename(
        columns={"auc_frozen": "clean_frozen", "auc_nested": "clean_nested"})
    j = pan.merge(res, on=["entity_dir", "track", "level"]).merge(clean, on=["entity_dir", "track"])
    j["miscovered"] = j["coverage"] < THRESH
    for v in ("frozen", "nested"):
        j[f"passes_{v}"] = (j[f"clean_{v}"] >= GATE) & (j[f"auc_{v}"] >= GATE)
        j[f"silent_{v}"] = j["miscovered"] & j[f"passes_{v}"]
    j.round(4).to_csv(C.OUT / "rerun_a_gate.csv", index=False)
    print("\n(2) miscovered and silent conditions by track and level:")
    print(j.groupby(["track", "level"])[["miscovered", "silent_frozen", "silent_nested"]].sum().to_string())
    ch = j[j["passes_frozen"] != j["passes_nested"]]
    print(f"conditions whose gate status changes with nested selection: {len(ch)}")
    if len(ch):
        print(ch[["entity_dir", "track", "level", "coverage", "auc_frozen", "auc_nested", "clean_frozen",
                  "clean_nested"]].round(3).to_string(index=False))
    cl = res[res["level"] == 0]
    print(f"clean configurations below {GATE} with nested selection: {int((cl['auc_nested'] < GATE).sum())} of {len(cl)}")

    t = pd.DataFrame(tss_rows)
    print("\n(b) clean models, nested selection: TSS at 0.5 and max-TSS")
    print(t.pivot_table(index="entity_dir", columns="track", values=["tss_at_0.5", "max_tss"]).round(3).to_string())
    print(f"mean number of the 12 predictors shared with the frozen set: "
          f"{t['mean_predictors_shared_with_frozen_set'].mean():.1f}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entities", nargs="*", default=None)
    ap.add_argument("--tracks", nargs="*", default=C.MAIN_TRACKS)
    ap.add_argument("--levels", nargs="*", type=int, default=[0] + C.LEVELS)
    ap.add_argument("--budget", type=float, default=0)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        sys.exit(summarize(args.tracks))
    todo = run(args)
    sys.exit(3 if todo else summarize(args.tracks))


if __name__ == "__main__":
    main()
