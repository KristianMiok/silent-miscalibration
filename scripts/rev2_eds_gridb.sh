#!/usr/bin/env bash
# EDS-2026-0083.R2: the Protocol A inputs (companion Grid B) from the analysis table.
# Step 2 of scripts/reproduce_rev2_eds.sh, which sets MASTER and OUT; it can also run alone:
#
#   caffeinate -i bash scripts/rev2_eds_gridb.sh     run (about 5 h on a laptop; restart the same
#                                                    way after any interruption, finished tasks are skipped)
#   bash scripts/rev2_eds_gridb.sh status            what is done
#
# MASTER is the repaired table v1 or the deposited table prepared by rev2_eds_deposit_table.py
# (coordinate columns empty); the companion code does not read coordinates. The run on the
# Mac of 28 Nov 2026 (as r2_local.sh, in sdm-robustness/data/interim/r2_rerun) used table v1.
#
# What it runs: the companion Grid B (sdm-robustness v1.0, unchanged) for the eight units,
# Random Forest and XGBoost, local-only and combined tracks, clean + 3/10/20% low-accuracy,
# 30 replicates: 32 tasks, smallest unit first. rev2_eds_gridb_single_pass.py saves the surface
# of every replicate during this run, so the second fitting pass of R1 (trustworthy-sdm-regenerate)
# is not needed; checked: the surfaces of the two routes differ by at most 1e-16.
# Not run, because no reported number depends on them: the upstream-only track for Protocol A
# (R2 reports Protocol A on local-only and combined; in R1 all eight upstream-only Protocol A
# configurations failed the clean gate) and the benchmark-stability fits (used only for the
# z_delta_auc column of an intermediate table).
# The Protocol A null refits run later with the paper's own scripts (rev_eds_protocol_a_null_panel.py).
#
# Output: $OUT/results_repaired_v1/{grid_b_full,grid_b_merged}, $OUT/replicate_surfaces_repaired_v1,
#         logs in $OUT/logs, one line per task in $OUT/progress.log
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"            # scripts/ of the Paper 8 repository
REPO="$(dirname "$HERE")"
PAPERS="${PAPERS:-$(dirname "$REPO")}"
UPSTREAM="${UPSTREAM:-$PAPERS/sdm-robustness-v1.0}"
MASTER="${MASTER:-$REPO/data/eds_r2_analysis_table_prepared.csv}"
SEEDS_ROOT="${SEEDS_ROOT:-$PAPERS/sdm-robustness/results}"   # R1 results, only to compare the seeds (optional)
OUT="${OUT:-$REPO/data/r2_run}"
REPS="${REPS:-30}"
ALGOS="${ALGOS:-random_forest xgboost}"
TRACKS="${TRACKS:-local_only combined}"
UNIT_FILTER="${UNIT_FILTER:-}"           # for tests: only units whose name contains this
MD5_REPAIRED=63999a8fd8cbfb5b70db94e29cf8997d   # repaired table v1, with coordinates
MD5_PREPARED=8e8f3edffec78d9316d643aa4cff37b4   # deposited table, prepared (coordinate columns empty)
RESULTS="$OUT/results_repaired_v1"; SURF="$OUT/replicate_surfaces_repaired_v1"; LOGS="$OUT/logs"; MARK="$OUT/markers"
UNITS=("Austropotamobius fulcisianus (pooled)" "Austropotamobius torrentium (pooled)" "Pontastacus leptodactylus (pooled)"
       "Procambarus clarkii (native)" "Astacus astacus" "Faxonius limosus (alien)" "Pacifastacus leniusculus (alien)"
       "Procambarus clarkii (alien)")

die() { echo "STOP: $*" >&2; exit 1; }
safe() { echo "$1" | sed 's/ /_/g; s/[()]//g; s#/#_#g'; }
md5of() { if command -v md5 >/dev/null 2>&1; then md5 -q "$1"; else md5sum "$1" | cut -c1-32; fi; }
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$OUT/progress.log"; }

if [ -z "${PY:-}" ]; then
  for c in "$REPO" "$PAPERS/silent-miscalibration" "$PAPERS/trustworthy-sdm"; do
    [ -x "$c/.venv/bin/python" ] && PY="$c/.venv/bin/python" && break
  done
fi
[ -n "${PY:-}" ] && [ -x "$PY" ] || die "no Python found; set PY=/path/to/the/paper-8/repository/.venv/bin/python"

check() {
  [ -f "$MASTER" ] || die "analysis table not found: $MASTER"
  [ -f "$UPSTREAM/scripts/run_task5_entity.py" ] || die "companion code not found: $UPSTREAM"
  [ -f "$HERE/rev2_eds_gridb_single_pass.py" ] || die "rev2_eds_gridb_single_pass.py must be next to this script"
  mkdir -p "$RESULTS" "$SURF" "$LOGS" "$MARK"
  if [ ! -f "$MARK/table_ok" ]; then
    case "$(md5of "$MASTER")" in "$MD5_REPAIRED"|"$MD5_PREPARED") ;;
      *) die "$MASTER is neither the repaired table v1 nor the prepared deposited table" ;; esac
    touch "$MARK/table_ok"
  fi
  local where tag
  where="$("$PY" -c 'import sdm_robustness, trustworthy_sdm, os; print(os.path.realpath(sdm_robustness.__file__))' 2>/dev/null)" \
    || die "$PY cannot import sdm_robustness and trustworthy_sdm"
  case "$where" in "$(cd "$UPSTREAM" && pwd -P)"/*) ;; *)
    [ "${FORCE:-0}" = 1 ] || die "this Python imports sdm_robustness from $where, not from $UPSTREAM (v1.0). Set FORCE=1 only if that is intended." ;; esac
  tag="$(git -C "$UPSTREAM" describe --tags --always 2>/dev/null || echo unknown)"
  [ "$tag" = "v1.0" ] || [ "${FORCE:-0}" = 1 ] || die "companion code is at '$tag', the paper pins v1.0. Set FORCE=1 only if that is intended."
  note "python $PY | companion $tag | table ok | output $OUT"
}

run_task() {   # name, file that proves completion, command...
  local name="$1" proof="$2"; shift 2
  if [ -e "$proof" ]; then return 0; fi
  local t0; t0=$(date +%s)
  if "$@" >"$LOGS/$name.log" 2>&1 && [ -e "$proof" ]; then
    note "ok      $name $(( $(date +%s) - t0 ))s"
  else
    note "FAILED  $name $(( $(date +%s) - t0 ))s   see $LOGS/$name.log"
  fi
}

gridb() {
  local e s a t part
  for e in "${UNITS[@]}"; do
    case "$e" in *"$UNIT_FILTER"*) ;; *) continue ;; esac
    s="$(safe "$e")"
    for a in $ALGOS; do for t in $TRACKS; do
      part="$OUT/gridb_parts/${s}__${a}__${t}"
      run_task "gridb_${s}__${a}__${t}" "$part/results_raw.parquet" \
        "$PY" -W ignore "$HERE/rev2_eds_gridb_single_pass.py" --upstream "$UPSTREAM" --surfaces "$SURF" -- \
          --entity "$e" --grid B --data-path "$MASTER" --algorithms "$a" --tracks "$t" \
          --axes lowacc --levels 0 3 10 20 --n-replicates-default "$REPS" --output-dir "$part"
    done; done
  done
}
assemble() {
  local r1=()
  [ -f "$SEEDS_ROOT/grid_b_merged/grid_b_results_raw_merged.parquet" ] && r1=("$SEEDS_ROOT/grid_b_merged/grid_b_results_raw_merged.parquet")
  "$PY" -W ignore "$HERE/rev2_eds_merge_gridb.py" "$RESULTS" ${r1[@]+"${r1[@]}"} \
    --parts "$OUT/gridb_parts" --surfaces "$SURF" 2>&1 | tee -a "$OUT/progress.log"
  [ "${PIPESTATUS[0]}" -eq 0 ]
}
status() {
  local n; n=$(( ${#UNITS[@]} * $(echo $ALGOS | wc -w) * $(echo $TRACKS | wc -w) ))
  echo "grid B tasks done: $(ls "$OUT"/gridb_parts/*/results_raw.parquet 2>/dev/null | wc -l | tr -d ' ') of $n"
  echo "replicate surfaces written: $(find "$SURF" -name 'rep_*.parquet' 2>/dev/null | wc -l | tr -d ' ') of $(( n * 3 * REPS - 4 * REPS )) (A. fulcisianus cannot reach 20%: its pool is too small, the companion code records an error row)"
  echo "failed tasks: $(grep -c 'FAILED' "$OUT/progress.log" 2>/dev/null || true)"
  tail -3 "$OUT/progress.log" 2>/dev/null
}

stage="${1:-all}"
case "$stage" in
  status) mkdir -p "$MARK" "$OUT"; status ;;
  gridb) check; gridb ;;
  assemble) check; assemble ;;
  all) check; gridb; assemble; status ;;
  *) die "unknown stage '$stage' (all, gridb, assemble, status)" ;;
esac
