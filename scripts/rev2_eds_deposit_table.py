"""EDS-2026-0083.R2: the deposited analysis table, without coordinates.

The analysis table (repaired table v1, made by rev2_eds_repair_master.py from the stored export)
holds four coordinate columns: lat_or, long_or (the record as stored in WoC) and lat_snap,
long_snap (the record snapped to the stream network). They are not published. The deposited
table is the repaired table without those four columns, keyed by WoCID; every other field is
copied byte for byte and the row order is kept.

    make     REPAIRED.csv DEPOSIT.csv.gz   repaired table v1 -> deposited table
    prepare  DEPOSIT.csv.gz PREPARED.csv   deposited table -> the column layout the code reads,
                                           with the four coordinate columns present and empty (NA)
    check    REPAIRED.csv PREPARED.csv     every field of the prepared table equals the repaired
                                           table, except the four coordinate fields

The analyses read the prepared table exactly as they read the repaired one. Only three steps use
coordinates (Figure 2 and the regional counts of P. clarkii; the map of Figure 6a and its corridor;
the identifier audit of the stored export); scripts/rev2_eds_chain.sh skips them on a table without
coordinates and keeps their committed outputs.
"""
from __future__ import annotations

import gzip
import hashlib
import sys
from pathlib import Path

COORDS = ("lat_or", "long_or", "lat_snap", "long_snap")
MD5_REPAIRED = "63999a8fd8cbfb5b70db94e29cf8997d"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def split(line: bytes) -> tuple[list[bytes], bytes]:
    end = b"\r\n" if line.endswith(b"\r\n") else (b"\n" if line.endswith(b"\n") else b"")
    body = line[: len(line) - len(end)]
    if b'"' in body:
        raise SystemExit("quoted field found: this script expects the unquoted table v1")
    return body.split(b","), end


def make(src: Path, dst: Path) -> None:
    got = md5(src)
    if got != MD5_REPAIRED:
        raise SystemExit(f"{src} is not the repaired table v1 (md5 {got})")
    n = 0
    with open(src, "rb") as f, open(dst, "wb") as raw, \
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as out:
        header, end = split(f.readline())
        drop = [header.index(c.encode()) for c in COORDS]
        keep = [i for i in range(len(header)) if i not in drop]
        out.write(b",".join(header[i] for i in keep) + end)
        for line in f:
            fields, end = split(line)
            if len(fields) != len(header):
                raise SystemExit(f"row {n + 2}: {len(fields)} fields, header has {len(header)}")
            out.write(b",".join(fields[i] for i in keep) + end)
            n += 1
    print(f"{dst}: {n:,} records, {len(keep)} columns (dropped {', '.join(COORDS)}); md5 {md5(dst)}")


def prepare(src: Path, dst: Path) -> None:
    # Column layout of the repaired table: the deposited columns in their order, with the four
    # coordinate columns put back where they stood (after WoCID; after the last predictor block).
    with gzip.open(src, "rb") as f, open(dst, "wb") as out:
        header, end = split(f.readline())
        names = [h.decode() for h in header]
        if any(c in names for c in COORDS):
            raise SystemExit(f"{src} already has coordinate columns")
        i_woc = names.index("WoCID")
        i_snap = names.index("hylak_id")          # lat_snap, long_snap stand just before hylak_id
        full = names[: i_woc + 1] + ["lat_or", "long_or"] + names[i_woc + 1: i_snap] \
            + ["lat_snap", "long_snap"] + names[i_snap:]
        pos = {c: full.index(c) for c in COORDS}
        out.write(",".join(full).encode() + end)
        n = 0
        for line in f:
            fields, end = split(line)
            row = fields[: i_woc + 1] + [b"NA", b"NA"] + fields[i_woc + 1: i_snap] \
                + [b"NA", b"NA"] + fields[i_snap:]
            out.write(b",".join(row) + end)
            n += 1
    print(f"{dst}: {n:,} records, {len(full)} columns; coordinate columns at {pos} are empty; md5 {md5(dst)}")


def check(repaired: Path, prepared: Path) -> None:
    n = diff = 0
    with open(repaired, "rb") as a, open(prepared, "rb") as b:
        ha, _ = split(a.readline())
        hb, _ = split(b.readline())
        if ha != hb:
            raise SystemExit("column layouts differ")
        idx = [i for i, h in enumerate(ha) if h.decode() not in COORDS]
        for la, lb in zip(a, b):
            fa, _ = split(la)
            fb, _ = split(lb)
            if [fa[i] for i in idx] != [fb[i] for i in idx]:
                diff += 1
            n += 1
        if a.readline() or b.readline():
            raise SystemExit("row counts differ")
    print(f"{n:,} records compared on {len(idx)} of {len(ha)} columns: {diff} differ")
    if diff:
        raise SystemExit(1)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("make", "prepare", "check"):
        raise SystemExit(__doc__)
    {"make": make, "prepare": prepare, "check": check}[sys.argv[1]](Path(sys.argv[2]), Path(sys.argv[3]))
