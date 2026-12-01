"""Exact repair of the master table (combined_data_true_master.csv, md5 0670eba9...).

The file joins two blocks of columns row by row. The record block (coordinates, accuracy,
species, status, year, snapped coordinates, snapping distance, hylak_id, is_coastal, ab_*) is in
WoCID order without gaps. The environment block (WoCID, basin_id, subc_id, reg_id, strahler,
areas, all l_ and u_ predictors) has five rows out of place: WH7059, WJ4037, WJ4038, WK9827 and
WK9859 stand after WL0066. Between WH7060 and WL0066 (33,004 rows) every record is therefore
joined to the environment of the record one, three, four or five rows further down.

The repair sorts the environment block by WoCID and leaves the record block where it is. No
record is removed and no value is changed; rows outside the stretch are copied byte for byte.
The output is identical to master_table_repaired_v1 (md5 63999a8fd8cbfb5b70db94e29cf8997d).

Checks printed: the offsets found, the number of records whose sub-catchment changes, and the
share of records more than 5 km (and more than ten times the square root of the sub-catchment's
area) from the median position of the records with the same subc_id, before and after.
rev2_eds_realign_master.py finds the same misalignment from the coordinates alone, without
using the order of WoCID; the two agree for 114,784 of the 114,952 records that script keeps,
and the 168 others are rows it leaves untouched at the two ends of the stretch.

Usage: rev2_eds_repair_master.py STORED.csv REPAIRED.csv
"""
import collections
import hashlib
import sys

import numpy as np

RECORD = ["lat_or", "long_or", "Accuracy", "Crayfish_scientific_name", "Status", "Year_of_record", "lat_snap",
          "long_snap", "distance_m", "hylak_id", "is_coastal", "ab_200m", "ab_500m", "ab_1000m"]
MD5_STORED, MD5_REPAIRED = "0670eba9ae3098cb6c816493d8b13f79", "63999a8fd8cbfb5b70db94e29cf8997d"


def far_share(lat, lon, subc, area):
    order = np.argsort(subc, kind="stable")
    s, la, lo, ar = subc[order], lat[order], lon[order], area[order]
    start = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    grp = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(s)]))
    mla = np.array([np.median(x) for x in np.split(la, start[1:])])[grp]
    mlo = np.array([np.median(x) for x in np.split(lo, start[1:])])[grp]
    p = np.pi / 180
    a = np.sin((mla - la) * p / 2) ** 2 + np.cos(la * p) * np.cos(mla * p) * np.sin((mlo - lo) * p / 2) ** 2
    km = 2 * 6371 * np.arcsin(np.sqrt(a))
    return int(((km > 5) & (km > 10 * np.sqrt(ar / 1e6))).sum())


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    raw = open(sys.argv[1], "rb").read()
    if hashlib.md5(raw).hexdigest() != MD5_STORED:
        print("note: the input is not the file with md5", MD5_STORED)
    nl = b"\r\n" if b"\r\n" in raw[:20000] else b"\n"
    lines = raw.split(nl)
    trailing = lines[-1] == b""
    if trailing:
        lines = lines[:-1]
    del raw
    header = lines[0].split(b",")
    assert header[0] == b"WoCID", "the first column must be WoCID"
    rec = {header.index(c.encode()) for c in RECORD}
    env = [i for i in range(len(header)) if i not in rec]
    wocid = [line.split(b",", 1)[0] for line in lines[1:]]
    n = len(wocid)
    pos = {w: i for i, w in enumerate(wocid)}
    assert len(pos) == n, "WoCID is not unique"
    target = sorted(wocid)
    moved = [i for i in range(n) if wocid[i] != target[i]]
    out = list(lines)
    for i in moved:
        src, own = lines[1 + pos[target[i]]].split(b","), lines[1 + i].split(b",")
        assert len(src) == len(header) == len(own), "a field contains a comma; this script splits on commas"
        for j in env:
            own[j] = src[j]
        out[1 + i] = b",".join(own)
    data = nl.join(out) + (nl if trailing else b"")
    with open(sys.argv[2], "wb") as f:
        f.write(data)

    col = {c: header.index(c.encode()) for c in ("lat_or", "long_or", "subc_id", "area_sqm")}
    def column(rows, name, kind=float):
        j = col[name]
        return np.array([kind(float(r.split(b",", j + 1)[j])) for r in rows[1:]])
    lat, lon = column(lines, "lat_or"), column(lines, "long_or")
    s0, s1 = column(lines, "subc_id", int), column(out, "subc_id", int)
    offs = collections.Counter(pos[target[i]] - i for i in moved)
    print(f"rows {n}; rows whose environment block moves: {len(moved)}"
          + (f" ({target[moved[0]].decode()} to {target[moved[-1]].decode()})" if moved else ""))
    print("a record's environment was stored this many rows away (negative = above): "
          + ", ".join(f"{k}: {v}" for k, v in sorted(offs.items()) if v > 5)
          + "; rows that stood out of place: " + ", ".join(target[i].decode() for i in moved if pos[target[i]] - i > 5))
    print(f"records whose sub-catchment changes: {int((s0 != s1).sum())}")
    print(f"records far from the other records of their sub-catchment: {far_share(lat, lon, s0, column(lines, 'area_sqm'))} "
          f"before, {far_share(lat, lon, s1, column(out, 'area_sqm'))} after")
    md5 = hashlib.md5(data).hexdigest()
    print(f"written {sys.argv[2]}; md5 {md5}" + (" (as expected)" if md5 == MD5_REPAIRED else ""))


if __name__ == "__main__":
    main()
