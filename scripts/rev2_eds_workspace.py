"""EDS-2026-0083.R2: build the run workspace for the rerun on the repaired master table (v1).

The R1 analysis scripts write to fixed places in the repository (data/, reports/rev_eds,
figures/). So that the R2 rerun overwrites none of the R1 outputs, it runs in a workspace,
r2/ inside the repository (ignored by git): a copy of the code, with the inputs of the new
run linked in and a short list of documented changes applied. The R1 outputs stay where they
are and serve as the reference for comparisons.

What is linked in:
  data/results              -> r2_run/results_repaired_v1 (companion Grid B on v1, RF and XGBoost,
                               local-only and combined; made by r2_local.sh)
  data/replicate_surfaces   -> r2_run/replicate_surfaces_repaired_v1 (the 30 replicate surfaces per cell)
What is copied from R1, because it does not depend on the master table:
  reports/rev_eds/odonata_null_*.csv and reports/rev2_eds/rerun_d_odonata_replacement_*.csv (Odonata)

The changes (each is checked to apply exactly where intended; the run stops if one does not):
  * levels a unit cannot reach are skipped. On v1 the low-accuracy pool of A. fulcisianus holds
    132 sub-catchments, and 20% of its 743 benchmark presences is 149. R1 never met this case,
    so the R1 scripts assume every unit reaches every level;
  * run_protocol_b.py skips cells whose four surfaces exist, so an interrupted run resumes;
  * the benchmark-stability fits of the companion study are not rerun (they feed only the
    z_delta_auc column of an intermediate table), so their loader accepts their absence;
  * the Protocol A null step reads only replicates that ran (status ok);
  * paths to the neighbouring folders (companion code v1.0, filter_bias) come from TS_PAPERS,
    because the workspace sits one level deeper than the repository;
  * the count checks (72 conditions, 120 cells in R1) follow the number that exist;
  * Figure 5 (make_fig5.py) read a fixed path to the stored table; it now reads TS_MASTER_CSV
    like every other script. The chain always sets TS_MASTER_CSV to the repaired table.
The R1 reproduction gates (gate_protocol_b_repro, item2, item2b, item3, memorization control,
protocol_b_calibrated, worked_case_null) are kept unchanged: inside the workspace they compare
the R2 analyses with the R2 surfaces, i.e. they check that every analysis reads what the run
produced.

Usage: rev2_eds_workspace.py --workspace DIR --papers DIR --r2run DIR [--repo DIR]
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

SKIP_NOTE = "unit cannot reach this level (low-accuracy pool too small); see rev2_eds_workspace.py"

PATCHES = [
    # ---- Protocol B surfaces
    ("scripts/run_protocol_b.py",
     """            t0 = time.time()
            surf = consensus_surfaces_for_cell(inputs, track, 0, reduced_cols, full_cols, SEED)
            bench_dir = surfaces_root / f"{edir}__consensus__{track}__benchmark__L0"
            write_cell(surf, bench_dir)
""",
     """            t0 = time.time()
            bench_dir = surfaces_root / f"{edir}__consensus__{track}__benchmark__L0"
            if not (bench_dir / "rep_03.parquet").exists():          # R2: resume
                surf = consensus_surfaces_for_cell(inputs, track, 0, reduced_cols, full_cols, SEED)
                write_cell(surf, bench_dir)
""", "resume an interrupted run"),
    ("scripts/run_protocol_b.py",
     """                t0 = time.time()
                surf = consensus_surfaces_for_cell(inputs, track, level, reduced_cols, full_cols, SEED)
                cell_dir = surfaces_root / f"{edir}__consensus__{track}__lowacc__L{level}"
""",
     """                t0 = time.time()
                cell_dir = surfaces_root / f"{edir}__consensus__{track}__lowacc__L{level}"
                if int(round(len(inputs.benchmark) * level / 100.0)) > len(inputs.contamination_pool):
                    log.info(f"  {track} L{level}: skipped, {len(inputs.contamination_pool)} low-accuracy "
                             f"sub-catchments for {int(round(len(inputs.benchmark) * level / 100.0))} to replace")
                    continue                                          # R2: level not reachable
                if (cell_dir / "rep_03.parquet").exists():           # R2: resume
                    continue
                surf = consensus_surfaces_for_cell(inputs, track, level, reduced_cols, full_cols, SEED)
""", "skip a level the unit cannot reach; resume"),
    # ---- Protocol B cross-validation
    ("scripts/rev_eds_protocol_b_cv.py",
     """                if (cdir / "metrics.csv").exists() and not args.force:
                    continue
""",
     """                if (cdir / "metrics.csv").exists() and not args.force:
                    continue
                if level > 0 and not (REPO / "data/replicate_surfaces_protocol_b" / cell / "rep_03.parquet").exists():
                    print(f"{cell}: skipped, {SKIP}", flush=True)
                    continue
""", "skip a level the unit cannot reach"),
    ("scripts/rev_eds_item3_null_directional.py",
     """                ndir = NULL / cell
""",
     """                ndir = NULL / cell
                if not (SURF / cell / "rep_03.parquet").exists():
                    continue                                          # R2: level not reachable
""", "skip a level the unit cannot reach"),
    ("scripts/rev_eds_item2b_fixed_map_calibration.py",
     """                cell = f"{edir}__consensus__{track}__lowacc__L{lvl}"
""",
     """                cell = f"{edir}__consensus__{track}__lowacc__L{lvl}"
                if not (SURF / cell).exists():
                    continue                                          # R2: level not reachable
""", "skip a level the unit cannot reach"),
    # ---- calibrated Protocol B (four loops over levels)
    ("scripts/rev_eds_protocol_b_calibrated.py",
     """                c = f"{edir}__consensus__{t}__lowacc__L{lvl}"
                write_calibrated(SURF / c, PLATT / c, m)
""",
     """                c = f"{edir}__consensus__{t}__lowacc__L{lvl}"
                if not (SURF / c).exists():
                    continue                                          # R2: level not reachable
                write_calibrated(SURF / c, PLATT / c, m)
""", "skip a level the unit cannot reach"),
    ("scripts/rev_eds_protocol_b_calibrated.py",
     """            for lvl in levels:
                for method, root in (("uncalibrated", SURF), ("platt", PLATT)):
""",
     """            for lvl in levels:
                if not (SURF / f"{ENTITY_NAME_TO_DIR[e]}__consensus__{t}__lowacc__L{lvl}").exists():
                    continue                                          # R2: level not reachable
                for method, root in (("uncalibrated", SURF), ("platt", PLATT)):
""", "skip a level the unit cannot reach"),
    ("scripts/rev_eds_protocol_b_calibrated.py",
     """                kind = "benchmark" if lvl == 0 else "lowacc"
                oof = pd.read_parquet(WORK / f"{edir}__consensus__{t}__{kind}__L{lvl}" / "oof.parquet")
""",
     """                kind = "benchmark" if lvl == 0 else "lowacc"
                if not (WORK / f"{edir}__consensus__{t}__{kind}__L{lvl}" / "oof.parquet").exists():
                    continue                                          # R2: level not reachable
                oof = pd.read_parquet(WORK / f"{edir}__consensus__{t}__{kind}__L{lvl}" / "oof.parquet")
""", "skip a level the unit cannot reach"),
    ("scripts/rev_eds_protocol_b_calibrated.py",
     """                    c = f"{edir}__consensus__{t}__lowacc__L{lvl}"
                    C = members(croot, c).mean(axis=1)
""",
     """                    c = f"{edir}__consensus__{t}__lowacc__L{lvl}"
                    if not (croot / c).exists():
                        continue                                      # R2: level not reachable
                    C = members(croot, c).mean(axis=1)
""", "skip a level the unit cannot reach"),
    ("scripts/rev_eds_protocol_b_calibrated.py",
     """                for lvl in levels:
                    C = members(root, f"{edir}__consensus__{t}__lowacc__L{lvl}")
""",
     """                for lvl in levels:
                    if not (root / f"{edir}__consensus__{t}__lowacc__L{lvl}").exists():
                        continue                                      # R2: level not reachable
                    C = members(root, f"{edir}__consensus__{t}__lowacc__L{lvl}")
""", "skip a level the unit cannot reach"),
    ("scripts/rev_eds_protocol_b_calibrated.py",
     """    if len(g1) != 72 or len(g2) != 72 or err > 1e-9:
""",
     """    if len(g1) != len(u) or len(g2) != len(u) or err > 1e-9:          # R2: 72 conditions in R1
""", "the number of conditions follows those that exist"),
    # ---- composition (reads the L20 combined cross-validation of every unit)
    ("scripts/rev_eds_item4_composition.py",
     """        o20 = pd.read_parquet(WORK / f"{edir}__consensus__combined__lowacc__L20" / "oof.parquet")
        pr = o20[o20["y"] == 1]
        row["l20_oof_auc_contaminant_vs_kept"] = float(roc_auc_score(
            (pr["role"] == "contaminant").astype(int), pr[ALGOS].mean(axis=1)))
""",
     """        p20 = WORK / f"{edir}__consensus__combined__lowacc__L20" / "oof.parquet"
        if p20.exists():
            o20 = pd.read_parquet(p20)
            pr = o20[o20["y"] == 1]
            row["l20_oof_auc_contaminant_vs_kept"] = float(roc_auc_score(
                (pr["role"] == "contaminant").astype(int), pr[ALGOS].mean(axis=1)))
        else:                                                         # R2: level not reachable
            row["l20_oof_auc_contaminant_vs_kept"] = np.nan
""", "skip a level the unit cannot reach"),
    # ---- tables, null coverage, interval check
    ("scripts/rev_eds_item6_tables.py",
     """                for lvl in levels:
                    ens = members(root, f"{edir}__consensus__{t}__lowacc__L{lvl}")
""",
     """                for lvl in levels:
                    if not (root / f"{edir}__consensus__{t}__lowacc__L{lvl}").exists():
                        continue                                      # R2: level not reachable
                    ens = members(root, f"{edir}__consensus__{t}__lowacc__L{lvl}")
""", "skip a level the unit cannot reach"),
    ("scripts/rev_eds_item6_tables.py",
     """UPSTREAM_V1 = REPO.parent / "sdm-robustness-v1.0\"""",
     """UPSTREAM_V1 = Path(os.environ.get("TS_PAPERS", str(REPO.parent))) / "sdm-robustness-v1.0\"""",
     "path to the companion code from TS_PAPERS"),
    ("scripts/rev_eds_item6_tables.py",
     """            peak = int(bt.loc[bt["excess"].idxmax(), "bin"])
""",
     """            if bt.empty:
                continue                                              # R2: level not reachable
            peak = int(bt.loc[bt["excess"].idxmax(), "bin"])
""", "skip a level the unit cannot reach"),
    ("scripts/rev_eds_null_coverage_flips.py",
     """                    c = f"{edir}__consensus__{t}__lowacc__L{lvl}"
""",
     """                    c = f"{edir}__consensus__{t}__lowacc__L{lvl}"
                    if not (broot / c).exists():
                        continue                                      # R2: level not reachable
""", "skip a level the unit cannot reach"),
    ("scripts/rev_eds_check_interval.py",
     """                for lvl in rpb.LEVELS:
                    M = members(root, f"{edir}__consensus__{t}__lowacc__L{lvl}")
""",
     """                for lvl in rpb.LEVELS:
                    if not (root / f"{edir}__consensus__{t}__lowacc__L{lvl}").exists():
                        continue                                      # R2: level not reachable
                    M = members(root, f"{edir}__consensus__{t}__lowacc__L{lvl}")
""", "skip a level the unit cannot reach"),
    ("scripts/rev_eds_figures.py",
     """    assert len(nul) == 72, f"expected 72 null conditions, found {len(nul)}\"""",
     """    expected = int((pd.read_csv(R / "protocol_b_platt_panel.csv")["method"] == "platt").sum())  # R2: 72 in R1
    assert len(nul) == expected, f"expected {expected} null conditions, found {len(nul)}\"""",
     "the number of conditions follows those that exist"),
    ("scripts/rev_eds_figures.py",
     """          Line2D([], [], marker="x", ls="", color="0.5", ms=4, label="excluded (clean AUC < 0.70)"),
""",
     """          *([Line2D([], [], marker="x", ls="", color="0.5", ms=4, label="excluded (clean AUC < 0.70)")]
            if len(ex) else []),                                      # R2: no configuration is excluded
""", "figure S1: legend entry for excluded configurations only when there are any"),
    ("scripts/rev_eds_null_coverage_flips.py",
     """                f = ro.analyse_level(level, tau)[3]
""",
     """                res = ro.analyse_level(level, tau)
                f, dom_n = res[3], res[1]["n_cells"]                 # R2: domain size from the run
""", "worked-case flips: share of the domain from the domain of the run"),
    ("scripts/rev_eds_null_coverage_flips.py",
     """            rec["excess_net_pct"] = 100.0 * rec["excess_net"] / DOMAIN_N
""",
     """            rec["excess_net_pct"] = 100.0 * rec["excess_net"] / dom_n         # R1: DOMAIN_N = 37449 fixed
""", "worked-case flips: R1 divided by the R1 domain size (37,449) fixed in the code"),
    # ---- Protocol A
    ("scripts/rev_eds_item1_protocol_a_join.py",
     """    files = sorted(glob.glob(str(T5C / "*" / "benchmark_stability.parquet")))
""",
     """    files = sorted(glob.glob(str(T5C / "*" / "benchmark_stability.parquet")))
    if not files:                                                     # R2: stability fits not rerun
        print("benchmark-stability files not present; z_delta_auc is not computed")
        return pd.DataFrame(columns=CELL)
""", "benchmark-stability fits not rerun"),
    ("scripts/rev_eds_protocol_a_null_panel.py",
     """    g = pd.read_parquet(REPO / "data/results/grid_b_merged/grid_b_results_raw_merged.parquet",
                        columns=["entity", "algorithm", "track", "axis", "level", "replicate", "seed"])
    g = g[(g["axis"] == "lowacc") & g["level"].isin(LEVELS)].copy()
""",
     """    g = pd.read_parquet(REPO / "data/results/grid_b_merged/grid_b_results_raw_merged.parquet",
                        columns=["entity", "algorithm", "track", "axis", "level", "replicate", "seed", "status"])
    g = g[(g["axis"] == "lowacc") & g["level"].isin(LEVELS) & (g["status"] == "ok")].copy()  # R2: ok rows only
""", "read only replicates that ran"),
    ("scripts/rev_eds_protocol_a_null_panel.py",
     """    if len(cells) != 3 * len(comp):
""",
     """    if cells[["entity_dir", "algorithm_n", "track_n"]].drop_duplicates().shape[0] != len(comp):  # R2: unreachable levels
""", "a configuration may miss a level it cannot reach"),
    # ---- Figure 5 read a fixed path to the stored table; it must read the table of the run
    ("make_fig5.py",
     """MASTER = Path("/Users/kristianmiok/Desktop/Papers/sdm-robustness/data/raw/"
              "combined_data_true_master.csv")""",
     """MASTER = Path(__import__("os").environ["TS_MASTER_CSV"])   # R2: the table of the run (R1: fixed path)""",
     "Figure 5 reads the table of the run, not a fixed path to the stored table"),
    ("make_fig5_panelA.py",
     """MASTER = Path("/Users/kristianmiok/Desktop/Papers/sdm-robustness/data/raw/"
              "combined_data_true_master.csv")""",
     """MASTER = Path(__import__("os").environ["TS_MASTER_CSV"])   # R2: the table of the run (R1: fixed path)""",
     "Figure 5 reads the table of the run, not a fixed path to the stored table"),
    # ---- paths to neighbouring folders
    ("scripts/rev_eds_predictors_s3.py",
     """MAPPING = REPO.parent / "sdm-robustness-v1.0/data/variable_domain_mapping.csv\"""",
     """MAPPING = Path(os.environ.get("TS_PAPERS", str(REPO.parent))) / "sdm-robustness-v1.0/data/variable_domain_mapping.csv\"""",
     "path to the companion code from TS_PAPERS"),
    # ---- R2 rerun (a), nested selection: same skip
    ("scripts/rev2_eds_rerun_ab_cv.py",
     """                bench, acc = inp["benchmark"], inp["acc"]
                reduced, full = C.predictor_sets(rpb, bench, entity, track)
""",
     """                bench, acc = inp["benchmark"], inp["acc"]
                if level > 0 and int(round(len(bench) * level / 100.0)) > len(inp["pool"]):
                    continue                                          # level not reachable
                reduced, full = C.predictor_sets(rpb, bench, entity, track)
""", "skip a level the unit cannot reach"),
]

COPY_DIRS = ["scripts", "src", "notebooks", "configs"]
FROM_R1 = [("reports/rev_eds", "odonata_null_bands.csv"), ("reports/rev_eds", "odonata_null_reps.csv"),
           ("reports/rev2_eds", "rerun_d_odonata_replacement_bands.csv"),
           ("reports/rev2_eds", "rerun_d_odonata_replacement_reps.csv")]


def link(target, name):
    rel = os.path.relpath(target, name.parent)
    if name.is_symlink() or name.exists():
        if name.is_symlink() and os.readlink(name) == rel:
            return
        sys.exit(f"{name} exists and is not the expected link to {target}; remove it first")
    name.symlink_to(rel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--papers", required=True)
    ap.add_argument("--r2run", required=True)
    a = ap.parse_args()
    repo, ws, r2run = Path(a.repo).resolve(), Path(a.workspace), Path(a.r2run).resolve()
    ws.mkdir(parents=True, exist_ok=True)

    for d in COPY_DIRS:
        if (repo / d).is_dir():
            shutil.copytree(repo / d, ws / d, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))
    for f in repo.glob("*.py"):
        shutil.copy2(f, ws / f.name)

    lines = ["# Changes applied to the R1 code in this workspace", ""]
    for rel, old, new, why in PATCHES:
        p = ws / rel
        t = p.read_text()
        n = t.count(old)
        if n != 1:
            sys.exit(f"patch for {rel} ({why}) matches {n} places instead of one; nothing run")
        p.write_text(t.replace(old, new))
        lines.append(f"- {rel}: {why}")
    for rel in ("scripts/rev_eds_protocol_b_cv.py",):
        p = ws / rel
        t = p.read_text()
        if "\nSKIP = " not in t:
            anchor = "\nWORK = "
            assert t.count(anchor) == 1, f"cannot place SKIP in {rel}"
            p.write_text(t.replace(anchor, f"\nSKIP = {SKIP_NOTE!r}{anchor}", 1))
    (ws / "R2_CHANGES.md").write_text("\n".join(lines) + "\n")

    for d in ("data", "reports/rev_eds", "reports/rev2_eds", "figures", "logs", "markers"):
        (ws / d).mkdir(parents=True, exist_ok=True)
    link(r2run / "results_repaired_v1", ws / "data/results")
    link(r2run / "replicate_surfaces_repaired_v1", ws / "data/replicate_surfaces")
    for sub, name in FROM_R1:
        src, dst = repo / sub / name, ws / sub / name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
    print(f"workspace ready: {ws} ({len(PATCHES)} changes, see R2_CHANGES.md)")


if __name__ == "__main__":
    main()
