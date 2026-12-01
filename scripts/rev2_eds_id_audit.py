"""EDS-2026-0083.R1 -> R2: audit of the sub-catchment and basin IDs of the master table.

Found while preparing the occurrence-data figure: some records carry the IDs, and with them the
predictors, of a place they are not in. Predictors are identical for all records sharing a
subc_id, so a record with a wrong subc_id also has wrong predictors and a wrong basin_id. The
audit uses only the internal consistency of the table (it does not query Hydrography90m).

  A  a record is flagged when it lies more than 5 km, and more than 10 x sqrt(area of the
     sub-catchment), from the modal site of the sub-catchment whose ID it carries (sites are
     coordinates rounded to 0.01 degrees). A record alone in a wrong sub-catchment cannot be
     detected, so the count is a lower bound.
  B  a record is far from its basin when it lies more than 3,000 km from the median position of
     the records sharing its basin_id (basins on another continent).
  C  independent check with a predictor: l_CLI1 of a record minus the median l_CLI1 of the
     records within 10 km that are in other sub-catchments.

Outputs
  reports/rev2_eds/id_audit_batches.csv   per WoCID batch (first two letters): records, flagged
  reports/rev2_eds/id_audit_units.csv     per modelling unit: flagged share of the benchmark set,
                                          the low-accuracy pool and the domain; share from the
                                          batches WH-WK; domain brought in only by far records
  data/rev2_eds/id_audit_flagged_records.csv   record level, local: WoCID, subc_id, distance to
                                          the modal site, distance to the basin median
"""
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import rev2_eds_common as C

KM_MIN, AREA_FACTOR, BASIN_KM = 5.0, 10.0, 3000.0
COLS = ["WoCID", "lat_or", "long_or", "Accuracy", "Crayfish_scientific_name", "basin_id", "subc_id", "distance_m",
        "area_sqm", "l_CLI1"]


def hav(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def audit():
    m = pd.read_csv(C.MASTER, usecols=COLS, low_memory=False)
    m["site"] = m["lat_or"].round(2).astype(str) + "_" + m["long_or"].round(2).astype(str)
    cnt = m.groupby(["subc_id", "site"]).size().rename("k").reset_index()
    mod = cnt.sort_values(["subc_id", "k"], ascending=[True, False]).drop_duplicates("subc_id").set_index("subc_id")
    pos = m.drop_duplicates(["subc_id", "site"]).set_index(["subc_id", "site"])[["lat_or", "long_or"]]
    mod = mod.join(pos, on=["subc_id", "site"]).rename(columns={"lat_or": "mlat", "long_or": "mlon"})
    m = m.join(mod[["mlat", "mlon"]], on="subc_id")
    m["km_from_modal_site"] = hav(m["lat_or"], m["long_or"], m["mlat"], m["mlon"])
    m["flag_subc"] = (m["km_from_modal_site"] > KM_MIN) & (
        m["km_from_modal_site"] > AREA_FACTOR * np.sqrt(m["area_sqm"] / 1e6))
    med = m.groupby("basin_id")[["lat_or", "long_or"]].median().rename(columns={"lat_or": "blat", "long_or": "blon"})
    m = m.join(med, on="basin_id")
    m["km_from_basin_median"] = hav(m["lat_or"], m["long_or"], m["blat"], m["blon"])
    m["flag_basin"] = m["km_from_basin_median"] > BASIN_KM
    m["batch"] = m["WoCID"].astype(str).str[:2]
    return m


def climate_check(m):
    lat, lon = np.radians(m["lat_or"].to_numpy()), np.radians(m["long_or"].to_numpy())
    xyz = np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)] * 6371
    cli, sub = m["l_CLI1"].to_numpy(), m["subc_id"].to_numpy()
    ok = np.where(~np.isnan(cli))[0]
    nb = cKDTree(xyz[ok]).query_ball_point(xyz, r=10.0)
    dev = np.full(len(m), np.nan)
    for i, lst in enumerate(nb):
        j = ok[lst]
        j = j[sub[j] != sub[i]]
        if len(j) >= 3 and not np.isnan(cli[i]):
            dev[i] = cli[i] - np.median(cli[j])
    return dev


def main():
    warnings.simplefilter("ignore")
    m = audit()
    n = len(m)
    f = m["flag_subc"]
    print(f"A  flagged: {int(f.sum())} of {n} records ({100 * f.mean():.1f}%); farther than 20 / 50 / 200 / 1000 km: "
          + " / ".join(str(int((f & (m['km_from_modal_site'] > t)).sum())) for t in (20, 50, 200, 1000)))
    hi = m["Accuracy"].astype(str).str.lower().eq("high")
    print(f"   high accuracy and snapped within 200 m: {int((f & hi & (m['distance_m'] <= 200)).sum())}; "
          f"low accuracy: {int((f & ~hi).sum())}; flagged share by class: high {f[hi].mean():.3f}, low {f[~hi].mean():.3f}")
    print(f"B  farther than {BASIN_KM:.0f} km from the median of their basin_id: {int(m['flag_basin'].sum())} records, "
          f"in {m.loc[m['flag_basin'], 'basin_id'].nunique()} basin IDs")
    dev = pd.Series(climate_check(m), index=m.index).abs()
    for name, sel in (("not flagged", ~f), ("flagged", f)):
        d = dev[sel].dropna()
        print(f"C  |l_CLI1 - neighbours|, {name}: n {len(d)}, median {d.median():.2f}, 90% {d.quantile(0.9):.2f}, "
              f"share above 2: {(d > 2).mean():.3f}")

    b = m.groupby("batch").agg(records=("flag_subc", "size"), flagged=("flag_subc", "sum"),
                               far_from_basin=("flag_basin", "sum"), share_low_accuracy=("Accuracy", lambda s: (s.astype(str).str.lower() != "high").mean()))
    b["flagged_share"] = b["flagged"] / b["records"]
    C.OUT.mkdir(parents=True, exist_ok=True)
    b.round(4).to_csv(C.OUT / "id_audit_batches.csv")
    print("\nby WoCID batch:")
    print(b.round(3).to_string())

    flagged, far = set(m.loc[f, "WoCID"]), set(m.loc[m["flag_basin"], "WoCID"])
    rpb = C.load_runner()
    rows = []
    for e in rpb.ENTITIES:
        inp = C.entity_inputs(e)
        bench, acc = inp["benchmark"], inp["acc"]
        r = {"entity_dir": C.edir_of(e)}
        for k, d in (("benchmark", bench), ("pool", inp["pool"]), ("domain", acc)):
            r[f"{k}_n"] = len(d)
            r[f"{k}_flagged_share"] = float(d["WoCID"].isin(flagged).mean())
            r[f"{k}_share_batches_WH_WK"] = float(d["WoCID"].astype(str).str[:2].isin(C.SUSPECT_BATCHES).mean())
        fb = bench[bench["WoCID"].isin(far)]
        only_far = set(fb["basin_id"]) - set(bench.loc[~bench["WoCID"].isin(far), "basin_id"])
        r["benchmark_far_from_basin"] = len(fb)
        r["domain_share_from_basins_of_far_records_only"] = float(acc["basin_id"].isin(only_far).mean())
        rows.append(r)
    u = pd.DataFrame(rows)
    u.round(4).to_csv(C.OUT / "id_audit_units.csv", index=False)
    pd.set_option("display.width", 250)
    print("\nby modelling unit:")
    print(u.round(3).to_string(index=False))

    out = C.WORK / "id_audit_flagged_records.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    m.loc[f | m["flag_basin"], ["WoCID", "batch", "Crayfish_scientific_name", "Accuracy", "subc_id", "basin_id",
                                "km_from_modal_site", "km_from_basin_median", "flag_subc", "flag_basin"]].round(1).to_csv(out, index=False)
    print(f"\nrecord-level list (local): {out.relative_to(C.REPO)}")


if __name__ == "__main__":
    main()
