"""Repair of the row misalignment in the master table (combined_data_true_master.csv).

What is wrong. In a contiguous stretch of the file (from about WH7190 to WK9813, some 32,600
rows) the hydrographic columns of a row belong to another row: the sub-catchment ID, the basin
ID and every predictor of occurrence row i are stored one row earlier, and further on three
rows earlier. The occurrence columns (WoCID, species, coordinates, accuracy, snapped
coordinates, snapping distance) are in place. Before and after the stretch the table is
aligned. This is what joining two tables by row position produces after one of them has lost a
row, then two more.

How it is established. For the batches outside WH-WK each sub-catchment ID has a known
location (the median coordinates of its records). For every row and every offset from -5 to
+2, the stored sub-catchment ID at row i + offset is looked up: a hit is a location within
5 km of the coordinates of row i. A piecewise-constant offset is then fitted to the whole file
(Viterbi path over the offsets, with a penalty for switching), so the result is a few segments
with one offset each, not a row-by-row choice.

What the repair does. In each segment the hydrographic block of row i is taken from row
i + offset. Rows between the last evidence for one offset and the first evidence for the next
cannot be assigned and are dropped, as are the last rows of the stretch, whose data were lost.
Nothing else is changed; all columns are kept.

Hydrographic block = the columns that are constant within a sub-catchment ID: subc_id,
basin_id, reg_id, strahler, area_sqm, sum_area_sqm, is_coastal and all l_ and u_ predictors.
hylak_id is moved with them. The snapping distance and the flags derived from it stay with the
occurrence row.

Checks printed at the end, before and after the repair, by batch:
  (1) share of records more than 5 km (and more than 10 x sqrt(area)) from the modal site of
      their sub-catchment ID (the audit of rev2_eds_id_audit.py);
  (2) share of rows at a site also sampled in the other batches that carry that site's ID;
  (3) share of rows whose basin differs from that of their neighbours within 2 km.
The repair is accepted only if (1) and (3) fall to the level of the unaffected batches.

Usage: rev2_eds_realign_master.py OUTPUT.csv     (input: TS_MASTER_CSV or the default path)
Then run the pipeline with TS_MASTER_CSV=OUTPUT.csv.
Outputs: OUTPUT.csv; reports/rev2_eds/realign_segments.csv; reports/rev2_eds/realign_checks.csv;
record-level and local only, in data/rev2_eds/: realign_row_map.csv (every row: unchanged,
realigned or dropped, with the stored and the repaired sub-catchment ID) and
realign_check_sample.csv (100 re-aligned records per offset with coordinates, for an independent
look-up of the sub-catchment ID, for instance in GeoFRESH).
"""
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import rev2_eds_common as C

SUSPECT = ("WH", "WI", "WJ", "WK")
OFFSETS = np.arange(-5, 3)
HIT_KM, SWITCH_PENALTY, MARGIN = 5.0, 12.0, 3


def hav(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def viterbi(score, penalty):
    """Best piecewise-constant state path for a (states x rows) score matrix."""
    k, n = score.shape
    back = np.zeros((k, n), dtype=np.int8)
    cur = score[:, 0].copy()
    for t in range(1, n):
        j = int(cur.argmax())
        stay = cur
        jump = cur[j] - penalty
        take = jump > stay
        back[:, t] = np.where(take, j, np.arange(k))
        cur = np.where(take, jump, stay) + score[:, t]
    path = np.empty(n, dtype=np.int8)
    path[-1] = int(cur.argmax())
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[path[t], t]
    return path


def checks(m, label):
    """The three checks by batch; m needs WoCID, coordinates, subc_id, basin_id, area_sqm."""
    batch = m["WoCID"].astype(str).str[:2]
    sus = batch.isin(SUSPECT).to_numpy()
    site = m["lat_or"].round(2).astype(str) + "_" + m["long_or"].round(2).astype(str)
    cnt = pd.DataFrame({"subc_id": m["subc_id"].to_numpy(), "site": site.to_numpy()}).value_counts().rename("k").reset_index()
    mod = cnt.sort_values(["subc_id", "k"], ascending=[True, False]).drop_duplicates("subc_id").set_index("subc_id")["site"]
    ms = mod.reindex(m["subc_id"]).str.split("_", expand=True).astype(float).to_numpy()
    km = hav(m["lat_or"].to_numpy(), m["long_or"].to_numpy(), ms[:, 0], ms[:, 1])
    flag = (km > 5) & (km > 10 * np.sqrt(m["area_sqm"].to_numpy() / 1e6))
    fine = m["lat_or"].round(3).astype(str) + "_" + m["long_or"].round(3).astype(str)
    ref = pd.DataFrame({"site": fine[~sus], "subc": m["subc_id"][~sus]}).groupby("site")["subc"].agg(
        lambda s: s.iloc[0] if s.nunique() == 1 else -1)
    true = fine.map(ref[ref != -1]).to_numpy()
    lat, lon = np.radians(m["lat_or"].to_numpy()), np.radians(m["long_or"].to_numpy())
    xyz = np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)] * 6371
    ci = np.where(~sus)[0]
    tree = cKDTree(xyz[ci])
    bas, sub = m["basin_id"].to_numpy(), m["subc_id"].to_numpy()
    rng = np.random.default_rng(0)
    rows = []
    for b in sorted(batch.unique()):
        idx = np.where((batch == b).to_numpy())[0]
        ok = ~pd.isna(true[idx])
        samp = idx if len(idx) <= 4000 else rng.choice(idx, 4000, replace=False)
        mis = []
        for i, lst in zip(samp, tree.query_ball_point(xyz[samp], r=2.0)):
            j = ci[lst]
            j = j[(j != i) & (sub[j] != sub[i])]
            if len(j) >= 2:
                mis.append(np.mean(bas[j] != bas[i]) > 0.5)
        rows.append({"table": label, "batch": b, "records": len(idx), "check1_flagged_share": float(flag[idx].mean()),
                     "check2_rows_at_known_sites": int(ok.sum()),
                     "check2_share_with_that_sites_id": float(np.mean(sub[idx][ok] == true[idx][ok])) if ok.any() else np.nan,
                     "check3_basin_differs_from_neighbours": float(np.mean(mis)) if mis else np.nan})
    return pd.DataFrame(rows)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out_path = sys.argv[1]
    m = pd.read_csv(C.MASTER, low_memory=False)
    n = len(m)
    block = ["subc_id", "basin_id", "reg_id", "strahler", "area_sqm", "sum_area_sqm", "is_coastal", "hylak_id"]
    block = [c for c in block if c in m.columns] + [c for c in m.columns if c.startswith(("l_", "u_"))]
    batch = m["WoCID"].astype(str).str[:2]
    sus = batch.isin(SUSPECT).to_numpy()

    ref = m[~sus].groupby("subc_id")[["lat_or", "long_or"]].median()
    rlat = m["subc_id"].map(ref["lat_or"]).to_numpy()
    rlon = m["subc_id"].map(ref["long_or"]).to_numpy()
    lat, lon = m["lat_or"].to_numpy(), m["long_or"].to_numpy()
    hit = np.zeros((len(OFFSETS), n), dtype=bool)
    for a, off in enumerate(OFFSETS):
        j = np.clip(np.arange(n) + off, 0, n - 1)
        hit[a] = np.nan_to_num(hav(lat, lon, rlat[j], rlon[j]), nan=1e9) < HIT_KM
    informative = hit.any(axis=0)
    score = np.where(hit, 1.0, np.where(informative, -1.0, 0.0))
    path = viterbi(score, SWITCH_PENALTY)
    off = OFFSETS[path]

    # rows that single out one offset; the stretch between such rows around a change is unassignable
    single = hit.sum(axis=0) == 1
    drop = np.zeros(n, dtype=bool)
    change = np.where(off[1:] != off[:-1])[0] + 1
    seg_start = np.r_[0, change]
    seg_end = np.r_[change, n]
    for c in change:
        left = np.where(single[:c] & hit[path[c - 1], :c])[0]
        right = np.where(single[c:] & hit[path[c], c:])[0]
        lo = (left[-1] + 1) if len(left) else c - MARGIN
        hi = (c + right[0]) if len(right) else c + MARGIN
        drop[max(lo - MARGIN, 0):min(hi + MARGIN, n)] = True
    src = np.arange(n) + off
    drop |= (src < 0) | (src >= n)

    before = checks(m, "as stored")
    idx = np.clip(src, 0, n - 1)
    # agreement of the assigned ID with its location in the other batches, where it has one
    has_ref = ~np.isnan(rlat[idx]) & ~drop
    agree = has_ref & (np.nan_to_num(hav(lat, lon, rlat[idx], rlon[idx]), nan=1e9) < HIT_KM)
    wocid = m["WoCID"].to_numpy().copy()
    subc_stored = m["subc_id"].to_numpy().copy()
    for c in block:                      # column by column: the table is too large to copy whole
        m[c] = m[c].to_numpy()[idx]
    fixed = m.loc[~drop].reset_index(drop=True)
    del m
    after = checks(fixed, "repaired")

    segs = pd.DataFrame({"first_row": seg_start, "last_row": seg_end - 1, "rows": seg_end - seg_start,
                         "first_WoCID": wocid[seg_start], "last_WoCID": wocid[seg_end - 1],
                         "offset": off[seg_start],
                         "rows_whose_assigned_id_has_a_reference": [int(has_ref[s:e].sum()) for s, e in zip(seg_start, seg_end)],
                         "of_these_within_5km": [int(agree[s:e].sum()) for s, e in zip(seg_start, seg_end)]})
    segs["share_within_5km"] = (segs["of_these_within_5km"] / segs["rows_whose_assigned_id_has_a_reference"]).round(4)
    C.OUT.mkdir(parents=True, exist_ok=True)
    segs.to_csv(C.OUT / "realign_segments.csv", index=False)
    chk = pd.concat([before, after], ignore_index=True)
    chk.round(4).to_csv(C.OUT / "realign_checks.csv", index=False)
    pd.set_option("display.width", 220)
    print("segments (offset = where the hydrographic block of a row is stored, in rows):")
    print(segs.round(3).to_string(index=False))
    moved = int(((off != 0) & ~drop).sum())
    changed = int((subc_stored[idx] != subc_stored)[(off != 0) & ~drop].sum())
    print(f"\nrows: {n}; re-aligned {moved}, of which the sub-catchment ID changes in {changed}; dropped {int(drop.sum())}; kept {len(fixed)}")
    w = chk.pivot(index="batch", columns="table", values=["check1_flagged_share", "check2_share_with_that_sites_id",
                                                           "check3_basin_differs_from_neighbours"]).round(3)
    print("\nchecks by batch (as stored / repaired):")
    print(w.to_string())
    fixed.to_csv(out_path, index=False)
    # record-level, local only: what was done to every row, and a sample for an independent check
    rmap = pd.DataFrame({"WoCID": wocid, "file_row": np.arange(n), "offset": off,
                         "action": np.where(drop, "dropped", np.where(off != 0, "realigned", "unchanged")),
                         "subc_id_stored": subc_stored, "subc_id_repaired": np.where(drop, -1, subc_stored[idx])})
    C.WORK.mkdir(parents=True, exist_ok=True)
    rmap.to_csv(C.WORK / "realign_row_map.csv", index=False)
    cand = rmap[(rmap["action"] == "realigned") & (rmap["subc_id_stored"] != rmap["subc_id_repaired"])].copy()
    cand["lat_or"], cand["long_or"] = lat[cand["file_row"].to_numpy()], lon[cand["file_row"].to_numpy()]
    samp = pd.concat([g.sample(n=min(100, len(g)), random_state=1) for _, g in cand.groupby("offset")])
    samp[["WoCID", "lat_or", "long_or", "offset", "subc_id_stored", "subc_id_repaired"]].to_csv(
        C.WORK / "realign_check_sample.csv", index=False)
    print(f"\nwritten {out_path}")


if __name__ == "__main__":
    main()
