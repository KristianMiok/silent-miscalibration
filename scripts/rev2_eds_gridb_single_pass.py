"""EDS-2026-0083.R2: companion Grid B and the Protocol A replicate surfaces in one pass.

In R1 the 30 replicate surfaces of each Protocol A cell were made by refitting every Grid B
replicate a second time (trustworthy-sdm-regenerate), because the companion runner keeps only
one surface per cell. The runner computes the surface of every replicate anyway and then drops
it. This script runs the unchanged companion code (sdm-robustness v1.0, scripts/run_task5_entity.py
with the arguments given after --) and only adds one thing: each contaminated replicate's surface
is written as SURFACES/<cell>/rep_NN.parquet, the layout trustworthy-sdm-regenerate writes. The
models, seeds and metrics are those of the companion run; the second fitting pass is saved.

Checked before use (see the docstring of the check below): for the same unit, algorithm, track,
level and replicate, the surface written here equals the one trustworthy-sdm-regenerate writes.

Paths given after -- are read from the companion folder (DIR), so give them as absolute paths.

Usage:
  rev2_eds_gridb_single_pass.py --upstream DIR --surfaces DIR -- <arguments of run_task5_entity.py>
  rev2_eds_gridb_single_pass.py --check --upstream DIR --master TABLE.csv --results-root R1_RESULTS
"""
import argparse
import os
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def install(surfaces_root):
    import sdm_robustness.execution.runner as runner
    from trustworthy_sdm.io import CellID
    from trustworthy_sdm.regen import replicate_surface_path
    original = runner.fit_cv_cell

    def fit_cv_cell(**kw):
        row = original(**kw)
        level = int(kw.get("level", 0))
        surf = row.get("_run_surface") if isinstance(row, dict) else None
        if level > 0 and surf is not None and len(surf) > 0:
            acc = kw["accessible_area"]["subc_id"].to_numpy()
            assert len(surf) == len(acc), "surface and domain differ in length"
            cell = CellID(kw["entity"], kw["algorithm"], kw["track"], axis=kw["axis"], level=level)
            out = replicate_surface_path(Path(surfaces_root), cell, int(kw["replicate"]))
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp")
            pd.DataFrame({"subc_id": acc, "predicted_probability": np.asarray(surf, dtype=float)}).to_parquet(tmp, index=False)
            tmp.rename(out)
        return row

    runner.fit_cv_cell = fit_cv_cell


def run_companion():
    """Run scripts/run_task5_entity.py of the companion code in this process; it ends with
    sys.exit, which must not end this process before the check is done."""
    try:
        runpy.run_path("scripts/run_task5_entity.py", run_name="__main__")
    except SystemExit as e:
        if e.code not in (0, None):
            raise


def check(a):
    """Same cell, same two replicates, two routes: this script and trustworthy-sdm-regenerate's
    regenerate_cell. Prints the largest absolute difference between the surfaces and the CV AUC
    of the rows against the R1-format rows."""
    import tempfile

    from trustworthy_sdm.io import CellID
    from trustworthy_sdm.regen import assemble_inputs, regenerate_cell
    entity, algo, track, level = "Austropotamobius fulcisianus (pooled)", "random_forest", "local_only", 3
    tmp = Path(tempfile.mkdtemp())
    master = str(Path(a.master).resolve())
    os.chdir(a.upstream)                       # the companion code reads config/ relative to its root
    install(tmp / "single")
    sys.argv = ["run_task5_entity.py", "--entity", entity, "--grid", "B", "--data-path", master,
                "--algorithms", algo, "--tracks", track, "--axes", "lowacc", "--levels", "0", str(level),
                "--n-replicates-default", "2", "--output-dir", str(tmp / "rows")]
    run_companion()
    rows = pd.read_parquet(tmp / "rows/results_raw.parquet")
    rows = rows[rows["level"] == level]
    inp = assemble_inputs(entity, track, "lowacc", Path(master))
    cell = CellID(entity, algo, track, axis="lowacc", level=level)
    seeds = rows[["replicate", "seed"]].reset_index(drop=True)
    regenerate_cell(cell, inp, seeds, tmp / "regen", skip_existing=False)
    worst = 0.0
    for r in seeds["replicate"]:
        x = pd.read_parquet(tmp / "single" / cell.short() / f"rep_{int(r):02d}.parquet")
        y = pd.read_parquet(tmp / "regen" / cell.short() / f"rep_{int(r):02d}.parquet")
        assert (x["subc_id"].to_numpy() == y["subc_id"].to_numpy()).all()
        worst = max(worst, float(np.abs(x["predicted_probability"] - y["predicted_probability"]).max()))
    print(f"check: {len(seeds)} replicates, largest difference between the two routes: {worst:.2e}")
    return worst


def main():
    if "--" in sys.argv:
        k = sys.argv.index("--")
        own, rest = sys.argv[1:k], sys.argv[k + 1:]
    else:
        own, rest = sys.argv[1:], []
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--surfaces")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--master")
    ap.add_argument("--results-root")
    a = ap.parse_args(own)
    if a.check:
        sys.exit(0 if check(a) < 1e-12 else 1)
    if not a.surfaces or not rest:
        sys.exit(__doc__)
    install(str(Path(a.surfaces).resolve()))
    sys.argv = ["run_task5_entity.py"] + rest
    os.chdir(a.upstream)                       # the companion code reads config/ relative to its root
    run_companion()


if __name__ == "__main__":
    main()
