"""EDS-2026-0083.R1 -> R2: summary tables and the numbers sheet (all from committed CSVs).

Reviewer 1 asks for tables in place of the strings of numbers in Results 3.2 and 3.3; the
upstream-only track moves to the supplement, so every pooled number of the main text has to be
restated on the local-only and combined tracks. Nothing is refitted here: the script reads
reports/rev_eds/ and writes reports/rev2_eds/.

  table2_coverage_by_unit.csv   Protocol B (calibrated members): coverage of the clean benchmark
                                per unit, track and level; mean over units; coverage of the
                                matched null refits; conditions below 0.90
  table3_silent.csv             miscovered and silent conditions by protocol, track set and
                                level, with the cross-validated AUC of the contaminated models
  tableS_upstream_coverage.csv  the upstream-only counterpart of table 2 (supplement)
  tableS_protocol_a.csv         Protocol A replication by track and level (supplement)
  numbers_sheet.csv             every pooled number of the R1 text, as reported (three tracks)
                                and restated on local-only + combined
"""
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
R = REPO / "reports/rev_eds"
OUT = REPO / "reports/rev2_eds"
LEVELS = [3, 10, 20]
MAIN = ["local_only", "combined"]
THRESH, GATE = 0.90, 0.70
UNITS = {
    "Astacus_astacus": "A. astacus",
    "Austropotamobius_fulcisianus_pooled": "A. fulcisianus",
    "Austropotamobius_torrentium_pooled": "A. torrentium",
    "Faxonius_limosus_alien": "F. limosus",
    "Procambarus_clarkii_alien": "P. clarkii (non-native)",
    "Procambarus_clarkii_native": "P. clarkii (native)",
    "Pacifastacus_leniusculus_alien": "P. leniusculus",
    "Pontastacus_leptodactylus_pooled": "P. leptodactylus",
}


def load_b():
    """Protocol B, calibrated members: one row per condition with coverage, CV AUC and null coverage."""
    pan = pd.read_csv(R / "protocol_b_platt_panel.csv")
    pan = pan[pan["method"] == "platt"]
    oos = pd.read_csv(R / "protocol_b_platt_oos.csv")
    oos = oos[oos["method"] == "platt"]
    clean = oos[oos["level"] == 0][["entity_dir", "track", "auc"]].rename(columns={"auc": "auc_clean"})
    cont = oos[oos["level"] > 0][["entity_dir", "track", "level", "auc"]].rename(columns={"auc": "auc_cont"})
    nul = pd.read_csv(R / "null_coverage.csv", keep_default_na=False, na_values=[""])  # "null" is an NA token
    nul = nul[(nul["method"] == "platt") & (nul["source"] == "null")].rename(columns={"coverage": "null_coverage"})
    d = (pan.merge(cont, on=["entity_dir", "track", "level"]).merge(clean, on=["entity_dir", "track"])
         .merge(nul[["entity_dir", "track", "level", "null_coverage"]], on=["entity_dir", "track", "level"]))
    assert len(d) == len(pan), (len(d), len(pan))   # every calibrated condition has its AUC and null (72 in R1)
    d["miscovered"] = d["coverage"] < THRESH
    d["silent"] = d["miscovered"] & (d["auc_cont"] >= GATE)
    d["unchanged"] = np.isclose(d["median_width_conformal"], d["median_width_uncorrected"])
    return d


def coverage_table(d, tracks):
    piv = d[d["track"].isin(tracks)].pivot_table(index="entity_dir", columns=["track", "level"], values="coverage")
    piv = piv.reindex(index=list(UNITS), columns=pd.MultiIndex.from_product([tracks, LEVELS]))
    out = piv.copy()
    out.index = [UNITS[i] for i in out.index]
    sub = d[d["track"].isin(tracks)]
    g = sub.groupby(["track", "level"])
    out.loc["Mean over units"] = g["coverage"].mean().reindex(out.columns)
    out.loc["Null refits, mean"] = g["null_coverage"].mean().reindex(out.columns)
    out.loc["Null refits, minimum"] = g["null_coverage"].min().reindex(out.columns)
    out.loc["Conditions below 0.90 (of 8)"] = g["miscovered"].sum().reindex(out.columns)
    out.columns = [f"{t}_L{l}" for t, l in out.columns]
    return out


def silent_rows(d, a):
    rows = []
    sets = [("local-only", ["local_only"]), ("combined", ["combined"]), ("local-only + combined", MAIN),
            ("upstream-only", ["upstream_only"]), ("all three tracks", ["local_only", "combined", "upstream_only"])]
    for label, tracks in sets:
        for lvl in LEVELS:
            b = d[d["track"].isin(tracks) & (d["level"] == lvl)]
            rows.append({"protocol": "B (calibrated consensus)", "tracks": label, "level": f"L{lvl}",
                         "conditions": len(b), "miscovered": int(b["miscovered"].sum()),
                         "silent": int(b["silent"].sum()),
                         "mean_coverage": b["coverage"].mean(), "min_coverage": b["coverage"].min(),
                         "baseline_coverage": b["null_coverage"].mean(),
                         "cv_auc_contaminated_mean": b["auc_cont"].mean(),
                         "cv_auc_contaminated_min": b["auc_cont"].min(),
                         "cv_auc_change_mean": (b["auc_cont"] - b["auc_clean"]).mean()})
            p = a[a["track"].isin(tracks) & (a["level"] == lvl)]
            rows.append({"protocol": "A (30 replicates; RF and XGBoost)", "tracks": label, "level": f"L{lvl}",
                         "conditions": len(p), "miscovered": int(p["miscovered_adj"].sum()),
                         "silent": int(p["silent_adj"].sum()),
                         "mean_coverage": p["coverage_uncorrected"].mean(),
                         "min_coverage": p["coverage_uncorrected"].min(),
                         "baseline_coverage": p["null_coverage"].median(),
                         "cv_auc_contaminated_mean": p["auc_cont_oos"].mean(),
                         "cv_auc_contaminated_min": p["auc_cont_oos"].min(),
                         "cv_auc_change_mean": np.nan})
    return pd.DataFrame(rows).sort_values(["protocol", "tracks", "level"], key=lambda s: s.map(
        {"B (calibrated consensus)": 0, "A (30 replicates; RF and XGBoost)": 1, "local-only": 0, "combined": 1,
         "local-only + combined": 2, "upstream-only": 3, "all three tracks": 4, "L3": 0, "L10": 1, "L20": 2}))


def fmt3(v):
    return "/".join(f"{x:.3f}" for x in v)


def numbers_sheet(d, a):
    """One row per pooled statement of the R1 text: value on three tracks, value on local + combined."""
    two, three = d[d["track"].isin(MAIN)], d
    a2 = a[a["track"].isin(MAIN)]
    r314 = pd.read_csv(R / "r314_inflation_divergence.csv")
    r314 = r314[r314["method"] == "platt"].dropna(subset=["rho_signed"])
    agr = pd.read_csv(R / "protocol_b_platt_agreement.csv")
    agr = agr[agr["method"] == "platt"]
    t1 = pd.read_csv(R / "table1.csv")
    unc = pd.read_csv(R / "protocol_b_platt_panel.csv")
    unc = unc[unc["method"] == "uncalibrated"]
    sens = pd.read_csv(R / "four_unit_sensitivity.csv")
    sens = sens[(sens["subset"] == "all eight") & (sens["track"] == "local+combined")]
    rows = []

    def add(where, quantity, v3, v2, note=""):
        rows.append({"where_in_R1": where, "quantity": quantity, "R1_three_tracks": v3,
                     "R2_local_plus_combined": v2, "note": note})

    def worst(x):
        w = x.loc[x["coverage"].idxmin()]
        return f"{w['coverage']:.3f} ({UNITS[w['entity_dir']]}, {w['track'].replace('_', '-')}, L{w['level']})"

    def counts(x, col):
        return "/".join(str(int(x[(x["level"] == l)][col].sum())) for l in LEVELS)

    def of(x):
        return f" of {len(x) // 3}"

    add("Abstract; 3.2", "lowest coverage of any condition", worst(three), worst(two),
        "the 0.48 of the abstract is an upstream-only condition")
    add("3.2", "mean coverage, L3/L10/L20", fmt3(three.groupby("level")["coverage"].mean()),
        fmt3(two.groupby("level")["coverage"].mean()), "calibrated members")
    add("3.2", "mean coverage, uncalibrated members", fmt3(unc.groupby("level")["coverage"].mean()),
        fmt3(unc[unc["track"].isin(MAIN)].groupby("level")["coverage"].mean()), "")
    add("3.2", "null-refit coverage, mean by level", fmt3(three.groupby("level")["null_coverage"].mean()),
        fmt3(two.groupby("level")["null_coverage"].mean()), "the baseline without contamination")
    add("3.2", "null-refit coverage, minimum over conditions", f"{three['null_coverage'].min():.3f}",
        f"{two['null_coverage'].min():.3f}", "")
    add("3.2; 3.3", "conditions below 0.90, L3/L10/L20", counts(three, "miscovered") + of(three),
        counts(two, "miscovered") + of(two), "calibrated members")
    u3 = unc.assign(m=unc["coverage"] < THRESH)
    add("3.2; 3.3", "conditions below 0.90, uncalibrated", counts(u3, "m") + of(u3),
        counts(u3[u3["track"].isin(MAIN)], "m") + of(u3[u3["track"].isin(MAIN)]), "")
    add("3.3; 4.1; 4.2", "silent conditions (below 0.90, pass the gate after contamination)",
        counts(three, "silent") + " of " + counts(three, "miscovered"),
        counts(two, "silent") + " of " + counts(two, "miscovered"),
        "on local + combined every miscovered condition is silent")
    add("3.3", "contaminated CV AUC of the silent conditions, range",
        f"{three[three['silent']]['auc_cont'].min():.3f}-{three[three['silent']]['auc_cont'].max():.3f}",
        f"{two[two['silent']]['auc_cont'].min():.3f}-{two[two['silent']]['auc_cont'].max():.3f}",
        "two L20 conditions of A. astacus sit just above the 0.70 gate")
    add("3.1", "Protocol B configurations passing the clean gate; AUC range",
        f"{len(t1) * 3} of {len(t1) * 3}; {t1[[f'B_auc_{t}' for t in ('local_only', 'combined', 'upstream_only')]].min().min():.2f}-"
        f"{t1[[f'B_auc_{t}' for t in ('local_only', 'combined', 'upstream_only')]].max().max():.2f}",
        f"{len(t1) * 2} of {len(t1) * 2}; {t1[[f'B_auc_{t}' for t in MAIN]].min().min():.2f}-"
        f"{t1[[f'B_auc_{t}' for t in MAIN]].max().max():.2f}", "")
    add("3.1", "member agreement (mean pairwise Spearman), range and median",
        f"{agr['mean_spearman'].min():.2f}-{agr['mean_spearman'].max():.2f}, median {agr['mean_spearman'].median():.2f}",
        f"{agr[agr['track'].isin(MAIN)]['mean_spearman'].min():.2f}-{agr[agr['track'].isin(MAIN)]['mean_spearman'].max():.2f}, "
        f"median {agr[agr['track'].isin(MAIN)]['mean_spearman'].median():.2f}",
        "the 0.04 outlier is an upstream-only configuration")
    add("3.4", "net inflation (excess mean signed divergence over the null), L3/L10/L20", "not pooled over three tracks",
        fmt3(sens.sort_values("level")["b_excess_divergence"]), "already reported on local + combined in R1")
    add("Abstract; 3.6; 4.4", "mean coverage before -> after conformal calibration",
        f"{three['coverage_uncorrected'].mean():.3f} -> {three['coverage_conformal'].mean():.3f}",
        f"{two['coverage_uncorrected'].mean():.3f} -> {two['coverage_conformal'].mean():.3f}", "")
    add("3.6", "post-conformal coverage, range over conditions",
        f"{three['coverage_conformal'].min():.3f}-{three['coverage_conformal'].max():.3f} ({len(three)} conditions)",
        f"{two['coverage_conformal'].min():.3f}-{two['coverage_conformal'].max():.3f} ({len(two)} conditions)", "")
    add("3.6", "post-conformal mean coverage, L3/L10/L20", fmt3(three.groupby("level")["coverage_conformal"].mean()),
        fmt3(two.groupby("level")["coverage_conformal"].mean()), "")
    add("Abstract; 3.6; 4.4", "conditions whose median interval width is unchanged",
        f"{int(three['unchanged'].sum())} of {len(three)} ({counts(three, 'unchanged')})",
        f"{int(two['unchanged'].sum())} of {len(two)} ({counts(two, 'unchanged')})", "by level in brackets")
    c3, c2 = three[~three["unchanged"]], two[~two["unchanged"]]
    add("3.6; 4.4", "width ratio where the interval changes: n, median, range",
        f"{len(c3)}; {c3['width_inflation_factor'].median():.2f}; {c3['width_inflation_factor'].min():.2f}-{c3['width_inflation_factor'].max():.2f}",
        f"{len(c2)}; {c2['width_inflation_factor'].median():.2f}; {c2['width_inflation_factor'].min():.2f}-{c2['width_inflation_factor'].max():.2f}",
        "'width inflation factor' in R1")
    for t in MAIN:
        x = two[two["track"] == t]
        add("3.6; Fig. 4", f"median width ratio over all eight units, {t.replace('_', '-')}, L3/L10/L20", "as in R1",
            "/".join(f"{x[x['level'] == l]['width_inflation_factor'].median():.2f}" for l in LEVELS), "unchanged")
    r2 = r314[r314["track"].isin(MAIN)]
    add("3.6; 4.4", "rank correlation, per-sub-catchment width ratio vs divergence",
        f"defined in {len(r314)}; negative in {int((r314['rho_signed'] < 0).sum())}; median {r314['rho_signed'].median():+.2f}",
        f"defined in {len(r2)}; negative in {int((r2['rho_signed'] < 0).sum())}; median {r2['rho_signed'].median():+.2f}; "
        f"range {r2['rho_signed'].min():+.2f} to {r2['rho_signed'].max():+.2f}",
        "the six positive upstream conditions leave with the track")
    add("3.1", "Protocol A configurations passing the clean gate", "40 of 48", "32 of 32",
        "all eight failures are upstream-only configurations")
    add("3.2; 3.3", "Protocol A miscovered against its own null, L3/L10/L20", counts(a, "miscovered_adj") + " of 40",
        counts(a2, "miscovered_adj") + " of 32", "")
    add("3.3; 4.1", "Protocol A silent, L3/L10/L20", counts(a, "silent_adj") + " of " + counts(a, "miscovered_adj"),
        counts(a2, "silent_adj") + " of " + counts(a2, "miscovered_adj"),
        "on local + combined every miscovered condition is silent")
    add("3.2", "Protocol A null-refit coverage, median by level",
        fmt3(a.groupby("level")["null_coverage"].median()), fmt3(a2.groupby("level")["null_coverage"].median()), "")
    add("3.2", "Protocol A median coverage loss relative to the null",
        fmt3(a.groupby("level")["deficit_vs_null"].median()), fmt3(a2.groupby("level")["deficit_vs_null"].median()), "")
    add("3.2", "Protocol A lowest coverage at L20 (XGBoost; Random Forest)",
        "/".join(f"{a[(a['level'] == 20) & (a['algorithm'] == g)]['coverage_uncorrected'].min():.3f}" for g in ("xgboost", "random_forest")),
        "/".join(f"{a2[(a2['level'] == 20) & (a2['algorithm'] == g)]['coverage_uncorrected'].min():.3f}" for g in ("xgboost", "random_forest")), "")
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 70)
    d = load_b()
    a = pd.read_csv(R / "protocol_a_null_panel.csv")
    print(f"Protocol A null panel: {len(a)} cells (R1: 120)")

    t2 = coverage_table(d, MAIN)
    t2.round(3).to_csv(OUT / "table2_coverage_by_unit.csv")
    print("Table 2 (Protocol B, calibrated; coverage of the clean benchmark):")
    print(t2.round(3).to_string())

    ts = coverage_table(d, ["upstream_only"])
    ts.round(3).to_csv(OUT / "tableS_upstream_coverage.csv")

    t3 = silent_rows(d, a)
    t3.round(3).to_csv(OUT / "table3_silent.csv", index=False)
    print("\nTable 3 (miscovered and silent conditions):")
    print(t3.round(3).to_string(index=False))

    pa = (a.groupby(["track", "level"])
          .agg(configurations=("null_coverage", "size"), null_coverage_median=("null_coverage", "median"),
               coverage_median=("coverage_uncorrected", "median"), coverage_min=("coverage_uncorrected", "min"),
               loss_median=("deficit_vs_null", "median"), miscovered=("miscovered_adj", "sum"),
               silent=("silent_adj", "sum"), cv_auc_contaminated_mean=("auc_cont_oos", "mean")).reset_index())
    pa.round(3).to_csv(OUT / "tableS_protocol_a.csv", index=False)

    ns = numbers_sheet(d, a)
    ns.to_csv(OUT / "numbers_sheet.csv", index=False)
    print("\nNumbers sheet (R1 as reported on three tracks -> R2 on local-only + combined):")
    print(ns.drop(columns=["note"]).to_string(index=False))

    two = d[d["track"].isin(MAIN)]
    mis = two[two["miscovered"]].sort_values(["level", "entity_dir", "track"])
    print("\nMiscovered conditions on local-only + combined:")
    print(mis[["entity_dir", "track", "level", "coverage", "auc_clean", "auc_cont", "silent", "coverage_conformal",
               "width_inflation_factor"]].round(3).to_string(index=False))
    print(f"\nunits miscovered at L20 on both tracks: {mis[mis['level'] == 20].groupby('entity_dir').size().to_dict()}")


if __name__ == "__main__":
    main()
