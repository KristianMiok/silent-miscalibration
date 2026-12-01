"""EDS-2026-0083.R2: compare every table of a new run with those of the reported run.

Usage: rev2_eds_compare_runs.py REF NEW [--tol 1e-9] [--out FILE]

REF and NEW are run folders (results_r2/ as committed, or a workspace such as r2/). Every CSV under
REF/reports and REF/figures is compared with the file of the same path under NEW: byte for byte,
then value for value (numbers within --tol, absolute). Files that only the steps needing
coordinates write are listed apart when NEW lacks them. Exit status 0 when every compared file
agrees within the tolerance.
"""
import argparse
import filecmp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# outputs of the steps that need coordinates (skipped on the deposited table)
COORD_ONLY = {"occurrences_by_region.csv", "id_audit_batches.csv", "id_audit_units.csv"}


def read(p):
    return pd.read_csv(p, keep_default_na=False, na_values=[""], low_memory=False)


def compare(a, b, tol):
    """'' if equal within tol, else a short reason."""
    if list(a.columns) != list(b.columns):
        return f"columns differ: {sorted(set(a.columns) ^ set(b.columns))[:6]}"
    if len(a) != len(b):
        return f"rows {len(a)} vs {len(b)}"
    worst, where = 0.0, ""
    for c in a.columns:
        x, y = a[c], b[c]
        xn, yn = pd.to_numeric(x, errors="coerce"), pd.to_numeric(y, errors="coerce")
        if xn.notna().sum() == x.notna().sum() and yn.notna().sum() == y.notna().sum():   # numeric column
            xv, yv = xn.to_numpy(float), yn.to_numpy(float)
            if not np.array_equal(np.isnan(xv), np.isnan(yv)):
                return f"missing values differ in {c}"
            m = ~np.isnan(xv)
            d = float(np.max(np.abs(xv[m] - yv[m]))) if m.any() else 0.0
            if d > worst:
                worst, where = d, c
        elif not x.astype(str).equals(y.astype(str)):
            i = int(np.argmax(x.astype(str).to_numpy() != y.astype(str).to_numpy()))
            return f"text differs in {c} (row {i}: {x.iloc[i]!r} vs {y.iloc[i]!r})"
    return "" if worst <= tol else f"max |difference| {worst:.3g} in {where}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--tol", type=float, default=1e-9)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    files = sorted(p for d in ("reports", "figures") for p in (a.ref / d).rglob("*.csv"))
    rows = []
    for p in files:
        rel = p.relative_to(a.ref)
        q = a.new / rel
        if not q.exists():
            rows.append((str(rel), "needs coordinates (not regenerated)" if p.name in COORD_ONLY else "MISSING", ""))
        elif filecmp.cmp(p, q, shallow=False):
            rows.append((str(rel), "identical", ""))
        else:
            why = compare(read(p), read(q), a.tol)
            rows.append((str(rel), "DIFFERS" if why else f"equal within {a.tol:g}", why))
    out = pd.DataFrame(rows, columns=["file", "result", "detail"])
    with pd.option_context("display.max_rows", None, "display.max_colwidth", 120, "display.width", 200):
        print(out[~out.result.isin(["identical"])].to_string(index=False) or "(all identical)")
    print("\n" + out.result.str.replace(r" within .*", " within tol", regex=True).value_counts().to_string())
    if a.out:
        out.to_csv(a.out, index=False)
    bad = out.result.isin(["DIFFERS", "MISSING"]).sum()
    print(f"\n{len(out)} tables of {a.ref} compared with {a.new}: {bad} differ or are missing")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
