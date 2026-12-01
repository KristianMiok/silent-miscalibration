"""EDS-2026-0083.R2: put the rerun of the companion Grid B (repaired master table) into the form
the Protocol A scripts read, and check it.

1. With --parts DIR (the single-machine run, one folder per unit, algorithm and track): the parts
   of a unit are joined into RESULTS_ROOT/grid_b_full/<unit>_rfxgb/ (results_raw.parquet,
   variable_importance_vectors.parquet, surfaces/).
2. All units are merged into RESULTS_ROOT/grid_b_merged/grid_b_results_raw_merged.parquet.
3. The seeds are compared with those of the R1 run. Seeds depend on unit, algorithm, track, axis,
   level and replicate only, so they must be identical.
4. With --surfaces DIR: the number of replicate surfaces per cell is counted.

Usage: rev2_eds_merge_gridb.py RESULTS_ROOT [R1_MERGED.parquet] [--parts DIR] [--surfaces DIR]
"""
import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

KEY = ["entity", "algorithm", "track", "axis", "level", "replicate"]


def assemble(parts, root):
    units = {}
    for p in sorted(Path(parts).glob("*__*__*/results_raw.parquet")):
        units.setdefault(p.parent.name.split("__")[0], []).append(p.parent)
    for unit, dirs in units.items():
        dst = root / "grid_b_full" / f"{unit}_rfxgb"
        (dst / "surfaces").mkdir(parents=True, exist_ok=True)
        for name in ("results_raw.parquet", "variable_importance_vectors.parquet"):
            frames = [pd.read_parquet(d / name) for d in dirs if (d / name).exists()]
            if frames:
                pd.concat(frames, ignore_index=True).to_parquet(dst / name, index=False)
        for d in dirs:
            for s in (d / "surfaces").glob("*.parquet"):
                shutil.copy2(s, dst / "surfaces" / s.name)
        print(f"{unit}: {len(dirs)} parts, {len(list((dst / 'surfaces').glob('*.parquet')))} clean surfaces")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("r1_merged", nargs="?")
    ap.add_argument("--parts")
    ap.add_argument("--surfaces")
    a = ap.parse_args()
    root = Path(a.root)
    if a.parts:
        assemble(a.parts, root)
    parts = [pd.read_parquet(p).assign(source_dir=p.parent.name)
             for p in sorted((root / "grid_b_full").glob("*_rfxgb/results_raw.parquet"))]
    if not parts:
        sys.exit(f"no */results_raw.parquet under {root / 'grid_b_full'}")
    d = pd.concat(parts, ignore_index=True)
    dup = int(d.duplicated(KEY).sum())
    out = root / "grid_b_merged" / "grid_b_results_raw_merged.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out, index=False)
    n = d.groupby(KEY[:-1]).size()
    print(f"{len(parts)} units, {len(d)} rows, {len(n)} cells (expected: 8 units; per unit, algorithm and track one clean "
          f"cell with 1 replicate and three cells with 30); replicates per cell: {n.value_counts().to_dict()}; duplicated rows: {dup}")
    if a.r1_merged:
        old = pd.read_parquet(a.r1_merged, columns=KEY + ["seed"])
        j = d[KEY + ["seed"]].merge(old, on=KEY, how="left", suffixes=("", "_r1"))
        print(f"seeds: {int((j['seed'] == j['seed_r1']).sum())} of {len(j)} equal to R1; "
              f"{int(j['seed_r1'].isna().sum())} cell-replicates not in the R1 file")
    if a.surfaces:
        cells = {c.name: len(list(c.glob("rep_*.parquet"))) for c in Path(a.surfaces).iterdir()
                 if c.is_dir() and c.name != "summaries"}
        short = {k: v for k, v in cells.items() if v != 30}
        print(f"replicate surfaces: {len(cells)} cells, {sum(cells.values())} files; cells without 30: {short or 'none'}")
    print("written", out)


if __name__ == "__main__":
    main()
