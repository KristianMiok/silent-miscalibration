"""EDS-2026-0083.R1 -> R2, rerun (c): Reviewer 2 on the snapping-distance confound.

The benchmark set holds records flagged high accuracy and snapped within 200 m of a stream
segment; the low-accuracy pool holds records flagged low accuracy with no distance filter, and
17% of them are snapped beyond 200 m. The two classes therefore differ by construction in more
than the flag. Here the contaminants are drawn from the low-accuracy records snapped within
200 m only, so that the flag is the one difference left, and Protocol B is refitted.

Everything else is R1: the retained benchmark presences, the background draw, the seeds, the
frozen predictor sets, the four members, the Platt maps (fitted on the clean out-of-fold
predictions written by rev2_eds_rerun_ab_cv.py with the frozen sets), the benchmark surface and
the matched null (which does not depend on the pool). The full-pool panel is refitted alongside
as the like-for-like comparison and as a gate on this environment.

Two units cannot supply L20 from the restricted pool (P. leniusculus: 774 sub-catchments for 834
needed; A. fulcisianus: 144 for 149). They are run at L3 and L10 only, and every comparison
between pools is made on the same conditions.

Reading fixed before the run, on the local-only and combined tracks:
  (1) gate. The full-pool coverage refitted here reproduces
      reports/rev_eds/protocol_b_platt_panel.csv (difference reported).
  (2) the effect survives the restriction if, with the restricted pool, net inflation (mean signed
      divergence, contaminated minus null, mean over units) is positive at L3, L10 and L20 and
      rises with level, and mean coverage falls with level.
  (3) how much of it survives. The ratio of restricted-pool to full-pool net inflation, on the
      same conditions, is reported per level. If it is below 0.5 at L20, snapping distance
      carries most of the effect and sections 2.1 and 4.6 have to say so; if it is at least 0.5,
      the flag carries most of it.

Outputs
  data/rev2_eds/pool200/<cell>__<arm>.parquet   calibrated member surfaces, record level, local
  reports/rev2_eds/rerun_c_pool200.csv          per condition and arm: coverage, divergence
  reports/rev2_eds/rerun_c_pool200_bins.csv     per condition, pool and benchmark quintile
  reports/rev2_eds/rerun_c_pool_sizes.csv       per unit: records and sub-catchments in each pool
Usage: rev2_eds_rerun_c_pool200.py [--tracks ...] [--entities ...] [--budget SECONDS] [--summarize]
"""
import argparse
import sys
import time
import warnings

import numpy as np
import pandas as pd

import rev2_eds_common as C

SURF = C.WORK / "pool200"
CV = C.WORK / "cv"
ARMS = ("clean", "full", "pool200", "null")
N_BINS = 5
THRESH = 0.90


def feasible(inp, level, arm):
    need = int(round(len(inp["benchmark"]) * level / 100.0))
    if level > 0 and need > len(inp["pool"]):
        return False          # not reachable even with the full pool (A. fulcisianus at 20% on the repaired table)
    return arm != "pool200" or need <= len(inp["pool200"])


def run(args):
    warnings.simplefilter("ignore")
    rpb = C.load_runner()
    budget = C.Budget(args.budget)
    todo = done = 0
    for entity in (args.entities or rpb.ENTITIES):
        inp = C.entity_inputs(entity)
        bench, acc = inp["benchmark"], inp["acc"]
        for track in args.tracks:
            maps = None
            for level, arm in [(0, "clean")] + [(l, a) for l in C.LEVELS for a in ARMS[1:]]:
                if not feasible(inp, level, arm):
                    continue
                path = SURF / f"{C.cell_name(entity, track, level)}__{arm}.parquet"
                if path.exists():
                    continue
                if not budget.left():
                    todo += 1
                    continue
                if maps is None:
                    p0 = CV / C.cell_name(entity, track, 0) / "oof.parquet"
                    if not p0.exists():
                        sys.exit(f"missing {p0}: run rev2_eds_rerun_ab_cv.py first (it writes the clean "
                                 "out-of-fold predictions the Platt maps are fitted on)")
                    o0 = pd.read_parquet(p0)
                    maps = {a: C.platt_map(o0[a].to_numpy(dtype=float), o0["y"].to_numpy(dtype=int)) for a in C.ALGOS}
                    reduced, full = C.predictor_sets(rpb, bench, entity, track)
                t0 = time.time()
                if arm == "clean":
                    pres = bench.copy()
                elif arm == "null":
                    pres = C.null_presences(rpb, bench, level)
                else:
                    pres = C.contaminated_presences(rpb, bench, inp["pool" if arm == "full" else "pool200"], level)
                m = C.fit_members(rpb, bench, acc, pres, reduced, full)
                for a in C.ALGOS:
                    m[a] = maps[a](m[a].to_numpy(dtype=float))
                path.parent.mkdir(parents=True, exist_ok=True)
                m.rename_axis("subc_id").reset_index().to_parquet(path, index=False)
                done += 1
                print(f"{path.stem}: {time.time() - t0:.0f}s", flush=True)
    print(f"surfaces written {done}, still to do {todo}")
    return todo


def load(entity, track, level, arm):
    p = SURF / f"{C.cell_name(entity, track, level)}__{arm}.parquet"
    return pd.read_parquet(p).set_index("subc_id")[C.ALGOS] if p.exists() else None


def summarize(tracks):
    rpb = C.load_runner()
    rows, bins, sizes = [], [], []
    for entity in rpb.ENTITIES:
        edir = C.edir_of(entity)
        inp = C.entity_inputs(entity)
        sizes.append({"entity_dir": edir, **inp["counts"],
                      "needed_L20": int(round(len(inp["benchmark"]) * 0.20))})
        for track in tracks:
            clean = load(entity, track, 0, "clean")
            if clean is None:
                continue
            b = clean.mean(axis=1)
            q = pd.qcut(b, q=N_BINS, duplicates="drop").cat.codes
            for level in C.LEVELS:
                null = load(entity, track, level, "null")
                for arm in ("full", "pool200", "null"):
                    m = load(entity, track, level, arm)
                    if m is None or null is None:
                        continue
                    v = m.loc[b.index].to_numpy()
                    lo, hi = np.percentile(v, [2.5, 97.5], axis=1)
                    d = v.mean(axis=1) - b.to_numpy()
                    rows.append({"entity_dir": edir, "track": track, "level": level, "arm": arm,
                                 "coverage": float(np.mean((b.to_numpy() >= lo) & (b.to_numpy() <= hi))),
                                 "mean_width": float(np.mean(hi - lo)), "mean_divergence": float(d.mean())})
                    if arm != "null":
                        dn = null.loc[b.index].to_numpy().mean(axis=1) - b.to_numpy()
                        g = pd.DataFrame({"bin": q.to_numpy(), "d": d, "dn": dn}).groupby("bin")
                        bins.append(pd.DataFrame({"bin": g.size().index, "n": g.size().to_numpy(),
                                                  "net_inflation": (g["d"].mean() - g["dn"].mean()).to_numpy()})
                                    .assign(entity_dir=edir, track=track, level=level, pool=arm))
    if not rows:
        print("nothing to summarise yet")
        return 1
    res = pd.DataFrame(rows)
    C.OUT.mkdir(parents=True, exist_ok=True)
    res.round(5).to_csv(C.OUT / "rerun_c_pool200.csv", index=False)
    pd.concat(bins, ignore_index=True).round(5).to_csv(C.OUT / "rerun_c_pool200_bins.csv", index=False)
    sz = pd.DataFrame(sizes)
    sz["share_of_pool_kept"] = (sz["pool200"] / sz["pool"]).round(3)
    sz.to_csv(C.OUT / "rerun_c_pool_sizes.csv", index=False)
    print("pools (sub-catchments) and what L20 needs:")
    print(sz[["entity_dir", "pool", "pool200", "share_of_pool_kept", "needed_L20"]].to_string(index=False))

    r1 = pd.read_csv(C.R1 / "protocol_b_platt_panel.csv")
    r1 = r1[r1["method"] == "platt"][["entity_dir", "track", "level", "coverage"]].rename(columns={"coverage": "r1"})
    g = res[res["arm"] == "full"].merge(r1, on=["entity_dir", "track", "level"])
    r1n = pd.read_csv(C.R1 / "null_coverage.csv", keep_default_na=False, na_values=[""])
    r1n = r1n[(r1n["method"] == "platt") & (r1n["source"] == "null")][["entity_dir", "track", "level", "coverage"]]
    gn = res[res["arm"] == "null"].merge(r1n.rename(columns={"coverage": "r1"}), on=["entity_dir", "track", "level"])
    print(f"\n(1) gate against R1: full-pool coverage, {len(g)} conditions, max |diff| "
          f"{(g['coverage'] - g['r1']).abs().max():.1e}; null coverage, {len(gn)} conditions, max |diff| "
          f"{(gn['coverage'] - gn['r1']).abs().max():.1e}")

    w = res.pivot_table(index=["entity_dir", "track", "level"], columns="arm", values=["coverage", "mean_divergence"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w = w.reset_index()
    for pool in ("full", "pool200"):
        w[f"net_{pool}"] = w[f"mean_divergence_{pool}"] - w["mean_divergence_null"]
    both = w.dropna(subset=["net_pool200"])
    s = both.groupby("level").agg(conditions=("net_full", "size"), coverage_full=("coverage_full", "mean"),
                                  coverage_pool200=("coverage_pool200", "mean"), coverage_null=("coverage_null", "mean"),
                                  net_inflation_full=("net_full", "mean"), net_inflation_pool200=("net_pool200", "mean"))
    s["ratio"] = s["net_inflation_pool200"] / s["net_inflation_full"]
    s["below_0.90_full"] = both.assign(m=both["coverage_full"] < THRESH).groupby("level")["m"].sum()
    s["below_0.90_pool200"] = both.assign(m=both["coverage_pool200"] < THRESH).groupby("level")["m"].sum()
    print("\n(2), (3) conditions available under both pools, mean over conditions:")
    print(s.round(4).to_string())
    net = s["net_inflation_pool200"].to_numpy()
    cov = s["coverage_pool200"].to_numpy()
    ok2 = bool((net > 0).all() and (np.diff(net) > 0).all() and (np.diff(cov) < 0).all())
    print(f"criterion (2), positive and rising net inflation, falling coverage: {'MET' if ok2 else 'NOT MET'}")
    if 20 in s.index:
        print(f"criterion (3), ratio at L20 = {s.loc[20, 'ratio']:.2f}: "
              f"{'the flag carries most of the effect' if s.loc[20, 'ratio'] >= 0.5 else 'snapping distance carries most of the effect'}")
    print("\nper unit, net inflation restricted / full (mean over the two tracks):")
    u = both.groupby(["entity_dir", "level"])[["net_full", "net_pool200", "coverage_full", "coverage_pool200"]].mean()
    print(u.round(4).to_string())
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entities", nargs="*", default=None)
    ap.add_argument("--tracks", nargs="*", default=C.MAIN_TRACKS)
    ap.add_argument("--budget", type=float, default=0)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    if args.summarize:
        sys.exit(summarize(args.tracks))
    todo = run(args)
    sys.exit(3 if todo else summarize(args.tracks))


if __name__ == "__main__":
    main()
