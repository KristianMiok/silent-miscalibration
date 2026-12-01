#!/usr/bin/env python
"""R2: deployment-realism check (methods 2.8, results 3.6) on the repaired table.

Runs the R1 script run_m1_deployment.py unchanged in its method (P. leniusculus,
Random Forest, combined track; reference rebuilt from the unit's own
high-accuracy records with a 10-member Random Forest; LOBO conformal against the
benchmark and against the rebuilt reference), with three changes:

  1. the master table is read from TS_MASTER_CSV (R1 had a fixed path to the
     stored table);
  2. basins come from trustworthy_sdm.conformal._basin_id_lookup, as in every
     other R2 conformal analysis (R1 read data/results/basin_lookup.parquet,
     which the R2 Grid B output does not hold);
  3. the rebuilt reference is cached (reports/rev_eds/m1_reference.parquet), so
     the two steps can run separately.

Run from the R2 workspace (r2/):
    python scripts/rev2_eds_m1_deployment.py --step ref
    python scripts/rev2_eds_m1_deployment.py --step cov
Writes reports/rev_eds/m1_deployment_coverage.csv and m1_deployment_summary.csv.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import run_m1_deployment as m1  # noqa: E402
from trustworthy_sdm.conformal import _basin_id_lookup  # noqa: E402
from trustworthy_sdm.analysis import benchmark_for  # noqa: E402
from trustworthy_sdm.io import CellID  # noqa: E402

OUT = ROOT / "reports" / "rev_eds"
REF = OUT / "m1_reference.parquet"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["ref", "cov", "all"], default="all")
    a = ap.parse_args()
    master = os.environ.get("TS_MASTER_CSV")
    if not master or not Path(master).is_file():
        sys.exit("set TS_MASTER_CSV to the repaired master table")
    m1.MASTER = Path(master)
    OUT.mkdir(parents=True, exist_ok=True)

    preds = m1.predictors()
    bench = benchmark_for(m1.ENTITY, m1.ALGO, m1.TRACK, m1.PATHS)
    print(f"master: {m1.MASTER}")
    print(f"combined predictors ({len(preds)}); benchmark domain {len(bench)} sub-catchments")

    if a.step in ("ref", "all"):
        t = time.time()
        p_ref = m1.reconstruct_reference(preds, set(bench.index))
        p_ref.to_frame().to_parquet(REF)
        print(f"reference rebuilt in {time.time() - t:.0f}s -> {REF}")
        if a.step == "ref":
            return

    p_ref = pd.read_parquet(REF)["p_ref"]
    shared = p_ref.index.intersection(bench.index)
    r = float(np.corrcoef(p_ref.loc[shared], bench.loc[shared])[0, 1])
    mae = float(np.abs(p_ref.loc[shared].to_numpy() - bench.loc[shared].to_numpy()).mean())
    print(f"rebuilt reference vs benchmark on {len(shared)} sub-catchments: r = {r:.3f}, MAE = {mae:.3f}")

    basins = _basin_id_lookup(m1.ENTITY)
    rows = []
    for L in m1.LEVELS:
        cell = CellID(m1.ENTITY, m1.ALGO, m1.TRACK, axis="lowacc", level=L)
        cu_b, cc_b, n_b = m1.lobo_coverage(cell, bench, basins)
        cu_r, cc_r, n_r = m1.lobo_coverage(cell, p_ref, basins)
        rows.append({"level": L,
                     "vs_benchmark_cov_uncorrected": cu_b, "vs_benchmark_cov_conformal": cc_b, "vs_benchmark_n": n_b,
                     "vs_reconstructed_cov_uncorrected": cu_r, "vs_reconstructed_cov_conformal": cc_r,
                     "vs_reconstructed_n": n_r})
        print(f"  L{L}: benchmark {cu_b:.3f} -> {cc_b:.3f} (n {n_b}) | rebuilt {cu_r:.3f} -> {cc_r:.3f} (n {n_r})")
    pd.DataFrame(rows).to_csv(OUT / "m1_deployment_coverage.csv", index=False)
    pd.DataFrame([{"pearson_r": r, "mae": mae, "n_shared": len(shared),
                   "n_benchmark_domain": len(bench)}]).to_csv(OUT / "m1_deployment_summary.csv", index=False)
    print(f"wrote {OUT / 'm1_deployment_coverage.csv'} and m1_deployment_summary.csv")


if __name__ == "__main__":
    main()
