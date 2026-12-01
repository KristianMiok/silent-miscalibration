#!/usr/bin/env bash
# EDS-2026-0083.R2: every analysis of R2 on the repaired master table (v1), in one run.
#
#   cd ~/Desktop/Papers/trustworthy-sdm
#   caffeinate -i bash scripts/rev2_eds_chain.sh          start; run again after any interruption
#   bash scripts/rev2_eds_chain.sh status                  what is done
#
# Step 3 of scripts/reproduce_rev2_eds.sh, which sets MASTER, WS and R2RUN. MASTER is the repaired
# table v1 or the deposited table prepared by rev2_eds_deposit_table.py. The deposited table has no
# coordinates; on it the three steps that need them (COORD_STEPS) are skipped, and their committed
# outputs stand: Figure 2 with the regional counts of P. clarkii, the map of Figure 6a with its
# corridor, and the identifier audit of the stored export.
#
# Works in r2/ inside this repository (see scripts/rev2_eds_workspace.py): the R1 outputs in
# data/, reports/ and figures/ are not touched. Two phases:
#   B  Protocol B and everything that needs only the table: starts at once;
#   A  Protocol A, the worked case and the final tables and figures: waits until r2_local.sh
#      (the companion Grid B in sdm-robustness/data/interim/r2_run) has finished.
# Every step writes r2/logs/<step>.log and, when it succeeds, r2/markers/<step>.done; a step
# with a marker is skipped on the next start. A failed step does not stop the run; the list
# of failed steps is printed at the end and is in r2/chain.log.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PAPERS="${PAPERS:-$(dirname "$REPO")}"
WS="${WS:-$REPO/r2}"
R2RUN="${R2RUN:-$PAPERS/sdm-robustness/data/interim/r2_run}"
MASTER="${MASTER:-$PAPERS/sdm-robustness/data/interim/combined_data_true_master_repaired_v1.csv}"
PY="${PY:-$REPO/.venv/bin/python}"
MD5_REPAIRED=63999a8fd8cbfb5b70db94e29cf8997d   # repaired table v1, with coordinates
MD5_PREPARED=8e8f3edffec78d9316d643aa4cff37b4   # deposited table, prepared (coordinate columns empty)
COORD_STEPS=" b21_id_audit b22_fig_occurrences a15_fig5_worked_case "
NO_COORDS=0
GRIDB_TASKS=32

die() { echo "STOP: $*" >&2; exit 1; }
md5of() { if command -v md5 >/dev/null 2>&1; then md5 -q "$1"; else md5sum "$1" | cut -c1-32; fi; }
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$WS/chain.log"; }

B_STEPS=(
  "b01_freeze_predictor_sets|scripts/freeze_predictor_sets.py"
  "b02_run_protocol_b|scripts/run_protocol_b.py --master-csv $MASTER"
  "b03_evaluate_protocol_b|scripts/evaluate_protocol_b.py"
  "b04_asymmetry_L3|scripts/asymmetry_protocol_b.py --level 3"
  "b05_asymmetry_L10|scripts/asymmetry_protocol_b.py --level 10"
  "b06_asymmetry_L20|scripts/asymmetry_protocol_b.py --level 20"
  "b07_gate_protocol_b_repro|scripts/rev_eds_gate_protocol_b_repro.py"
  "b08_protocol_b_cv|scripts/rev_eds_protocol_b_cv.py"
  "b09_item1_protocol_b_join|scripts/rev_eds_item1_protocol_b_join.py"
  "b10_diag_upstream_missingness|scripts/rev_eds_diag_upstream_missingness.py"
  "b11_memorization_control_b|scripts/rev_eds_memorization_control_b.py"
  "b12_item3_null_directional|scripts/rev_eds_item3_null_directional.py"
  "b13_item2_calibration|scripts/rev_eds_item2_calibration.py"
  "b14_item2b_fixed_map_calibration|scripts/rev_eds_item2b_fixed_map_calibration.py"
  "b15_item4_composition|scripts/rev_eds_item4_composition.py"
  "b16_item4b_metadata|scripts/rev_eds_item4b_metadata.py"
  "b17_protocol_b_calibrated|scripts/rev_eds_protocol_b_calibrated.py"
  "b18_predictors_s3|scripts/rev_eds_predictors_s3.py"
  "b19_rerun_ab_nested_vif_max_tss|scripts/rev2_eds_rerun_ab_cv.py --budget 1e9"
  "b20_sens_clean_batches|scripts/rev2_eds_sens_clean_batches.py --budget 1e9"
  "b21_id_audit|scripts/rev2_eds_id_audit.py"
  "b22_fig_occurrences|scripts/rev2_eds_fig_occurrences.py"
)
A_STEPS=(
  "a01_panel_protocol_a|notebooks/02_full_panel.py|figures/panel_summary.csv"
  "a02_conformal_protocol_a|notebooks/03_conformal_calibration.py|figures/panel_conformal.csv"
  "a03_overprediction|run_overprediction.py|figures/overpred_pleniusculus_L20.csv"
  "a04_item1_protocol_a_oos|scripts/rev_eds_item1_protocol_a_oos.py"
  "a05_item1_protocol_a_join|scripts/rev_eds_item1_protocol_a_join.py"
  "a06_worked_case_null|scripts/rev_eds_worked_case_null.py"
  "a07_item6_tables|scripts/rev_eds_item6_tables.py"
  "a07b_fig_pipeline|scripts/rev2_eds_fig_pipeline.py"
  "a07c_m1_deployment|scripts/rev2_eds_m1_deployment.py --step all"
  "a08_null_coverage_flips|scripts/rev_eds_null_coverage_flips.py"
  "a09_check_interval|scripts/rev_eds_check_interval.py"
  "a10_worked_case_null_coverage|scripts/rev_eds_worked_case_null_coverage.py"
  "a11_protocol_a_null_panel|scripts/rev_eds_protocol_a_null_panel.py"
  "a12_four_unit_sensitivity|scripts/rev_eds_four_unit_sensitivity.py"
  "a13_letter_values|scripts/rev_eds_letter_values.py"
  "a14_figures_r1_layout|scripts/rev_eds_figures.py"
  "a15_fig5_worked_case|scripts/rev_eds_fig5_full.py"
  "a16_rerun_c_pool200|scripts/rev2_eds_rerun_c_pool200.py --budget 1e9"
  "a17_tables|scripts/rev2_eds_tables.py"
  "a18_figures|scripts/rev2_eds_figures.py"
)

status() {
  local s name n_ok=0 n_all=0
  for s in "${B_STEPS[@]}" "${A_STEPS[@]}"; do
    name="${s%%|*}"; n_all=$((n_all + 1))
    if [ -e "$WS/markers/$name.done" ]; then n_ok=$((n_ok + 1)); fi
  done
  echo "steps done: $n_ok of $n_all; skipped for want of coordinates: $(ls "$WS"/markers/*.skipped 2>/dev/null | wc -l | tr -d ' ')"
  echo "companion Grid B: $(ls "$R2RUN"/gridb_parts/*/results_raw.parquet 2>/dev/null | wc -l | tr -d ' ') of $GRIDB_TASKS tasks"
  grep -E "FAILED" "$WS/chain.log" 2>/dev/null | tail -5
  tail -3 "$WS/chain.log" 2>/dev/null
}

run_steps() {
  local s name rest cmd proof t0 ok
  for s in "$@"; do
    name="${s%%|*}"; rest="${s#*|}"; cmd="${rest%%|*}"; proof=""
    [ "$rest" != "$cmd" ] && proof="${rest#*|}"
    [ -e "$WS/markers/$name.done" ] && continue
    if [ "$NO_COORDS" = 1 ] && [[ "$COORD_STEPS" == *" $name "* ]]; then
      [ -e "$WS/markers/$name.skipped" ] || note "skipped $name: needs coordinates, which the deposited table does not hold"
      touch "$WS/markers/$name.skipped"; continue
    fi
    t0=$(date +%s)
    # shellcheck disable=SC2086
    (cd "$WS" && "$PY" -W ignore $cmd) >"$WS/logs/$name.log" 2>&1
    ok=$?
    if [ $ok -ne 0 ] && [ -n "$proof" ] && [ -e "$WS/$proof" ] \
       && [ "$("$PY" -c 'import os, sys; print(int(os.path.getmtime(sys.argv[1])))' "$WS/$proof")" -ge "$t0" ]; then
      ok=0   # the notebook wrote its table and failed later, in a figure the paper does not use
    fi
    if [ $ok -eq 0 ]; then
      touch "$WS/markers/$name.done"; note "ok      $name $(( $(date +%s) - t0 ))s"
    else
      note "FAILED  $name $(( $(date +%s) - t0 ))s   see r2/logs/$name.log"
    fi
  done
}

gridb_done() {
  [ -f "$R2RUN/results_repaired_v1/grid_b_merged/grid_b_results_raw_merged.parquet" ] || return 1
  [ "$(ls "$R2RUN"/gridb_parts/*/results_raw.parquet 2>/dev/null | wc -l | tr -d ' ')" -ge "$GRIDB_TASKS" ] || return 1
  ! pgrep -f "r2_local.sh|rev2_eds_gridb.sh" >/dev/null 2>&1
}

[ "${1:-}" = "status" ] && { status; exit 0; }
[ -x "$PY" ] || die "no Python at $PY; set PY=/path/to/.venv/bin/python"
[ -f "$MASTER" ] || die "analysis table not found: $MASTER"
mkdir -p "$WS"
if [ ! -f "$WS/markers/table_ok" ]; then
  case "$(md5of "$MASTER")" in "$MD5_REPAIRED"|"$MD5_PREPARED") ;;
    *) die "$MASTER is neither the repaired table v1 nor the prepared deposited table" ;; esac
fi
NO_COORDS="$("$PY" -c 'import sys, pandas as pd; d = pd.read_csv(sys.argv[1], usecols=["lat_or", "lat_snap"]); print(int(d.isna().all().all()))' "$MASTER")" \
  || die "cannot read $MASTER"
case "$WS" in "$REPO"/*) x="${WS#"$REPO"/}/"; grep -qxF "$x" "$REPO/.git/info/exclude" 2>/dev/null || echo "$x" >> "$REPO/.git/info/exclude" ;; esac
"$PY" "$REPO/scripts/rev2_eds_workspace.py" --repo "$REPO" --workspace "$WS" --papers "$PAPERS" --r2run "$R2RUN" \
  || die "workspace could not be built"
touch "$WS/markers/table_ok"
export TS_MASTER_CSV="$MASTER" TS_PAPERS="$PAPERS" MPLBACKEND=Agg PYTHONWARNINGS=ignore
note "start | python $PY | table $(basename "$MASTER") (coordinates: $([ "$NO_COORDS" = 1 ] && echo no || echo yes)) | workspace $WS | Grid B $R2RUN"

run_steps "${B_STEPS[@]}"
note "phase B finished"
if ! gridb_done; then
  note "waiting for the companion Grid B (r2_local.sh) to finish"
  while ! gridb_done; do
    if ! pgrep -f "r2_local.sh|rev2_eds_gridb.sh" >/dev/null 2>&1 && [ ! -f "$R2RUN/results_repaired_v1/grid_b_merged/grid_b_results_raw_merged.parquet" ] \
       && [ "$(ls "$R2RUN"/gridb_parts/*/results_raw.parquet 2>/dev/null | wc -l | tr -d ' ')" -lt "$GRIDB_TASKS" ]; then
      note "Grid B (rev2_eds_gridb.sh) is not running and is incomplete: start it again (it resumes), then this script"
      status; exit 1
    fi
    sleep 300
  done
fi
# rebuild the code of the workspace (not its data), so that fixes made in the repository since
# the start reach phase A
"$PY" "$REPO/scripts/rev2_eds_workspace.py" --repo "$REPO" --workspace "$WS" --papers "$PAPERS" --r2run "$R2RUN" \
  || die "workspace could not be rebuilt"
run_steps "${A_STEPS[@]}"
note "phase A finished"
status
missing=0
for s in "${B_STEPS[@]}" "${A_STEPS[@]}"; do
  name="${s%%|*}"
  [ -e "$WS/markers/$name.done" ] || [ -e "$WS/markers/$name.skipped" ] || missing=$((missing + 1))
done
[ "$missing" -eq 0 ] || { note "$missing steps not done"; exit 1; }
