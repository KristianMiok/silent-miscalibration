#!/usr/bin/env bash
# EDS-2026-0083.R2: one command for every number and figure of the manuscript and the supplement.
#
#   caffeinate -i bash scripts/reproduce_rev2_eds.sh [TABLE]      (caffeinate keeps a Mac awake)
#
# TABLE  data/eds_r2_analysis_table.csv.gz (default): the deposited analysis table, keyed by WoCID,
#        without coordinates. The repaired table v1 with coordinates (made from the stored export by
#        scripts/rev2_eds_repair_master.py) can be given instead.
# Needs  the Python environment of this repository (.venv, or PY=/path/to/python) with the
#        companion code sdm-robustness at tag v1.0 installed from $PAPERS/sdm-robustness-v1.0,
#        where PAPERS is the folder that holds this repository (or PAPERS=/path).
#
# Steps  1  prepare the table: the deposited table in the column layout the code reads, with the
#           four coordinate columns present and empty (scripts/rev2_eds_deposit_table.py)
#        2  companion Grid B: Protocol A, 30 replicate surfaces per cell (scripts/rev2_eds_gridb.sh)
#        3  every analysis, table and figure, in the workspace r2/ (scripts/rev2_eds_chain.sh)
#        4  comparison of every table of the new run with the committed outputs of the reported run
#           (results_r2/; scripts/rev2_eds_compare_runs.py)
#
# Without coordinates three steps are skipped and their committed outputs stand: Figure 2 with the
# regional counts of P. clarkii, the map of Figure 6a with its corridor, and the identifier audit
# of the stored export. The Odonata check reads GBIF records, not this table; ODONATA=1 reruns it
# first (it needs the records in $PAPERS/filter_bias), otherwise its committed outputs are used.
#
# Time: about 5 h for step 2 and 2 h for step 3 on a laptop. Interrupted? Run the same command
# again: finished steps are skipped. Overrides: WS (workspace, default r2), R2RUN (Grid B output,
# default data/r2_run), REF (reference outputs, default results_r2).
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PAPERS="${PAPERS:-$(dirname "$REPO")}"
PY="${PY:-$REPO/.venv/bin/python}"
TABLE="${1:-$REPO/data/eds_r2_analysis_table.csv.gz}"
WS="${WS:-$REPO/r2}"
R2RUN="${R2RUN:-$REPO/data/r2_run}"
REF="${REF:-$REPO/results_r2}"
MD5_DEPOSIT=6f845104963697835301eed5cc1a8640    # data/eds_r2_analysis_table.csv.gz
MD5_PREPARED=8e8f3edffec78d9316d643aa4cff37b4   # its prepared form

die() { echo "STOP: $*" >&2; exit 1; }
md5of() { if command -v md5 >/dev/null 2>&1; then md5 -q "$1"; else md5sum "$1" | cut -c1-32; fi; }
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*"; }

[ -x "$PY" ] || die "no Python at $PY; set PY=/path/to/.venv/bin/python"
[ -f "$TABLE" ] || die "analysis table not found: $TABLE"

# 1  table
case "$TABLE" in
  *.csv.gz)
    [ "$(md5of "$TABLE")" = "$MD5_DEPOSIT" ] || die "$TABLE is not the deposited table (md5 $MD5_DEPOSIT)"
    MASTER="${TABLE%.csv.gz}_prepared.csv"
    if [ ! -f "$MASTER" ] || [ "$(md5of "$MASTER")" != "$MD5_PREPARED" ]; then
      "$PY" "$REPO/scripts/rev2_eds_deposit_table.py" prepare "$TABLE" "$MASTER" || die "could not prepare the table"
      [ "$(md5of "$MASTER")" = "$MD5_PREPARED" ] || die "prepared table differs from the expected one"
    fi ;;
  *) MASTER="$TABLE" ;;
esac
say "1 table: $MASTER"
export MASTER WS R2RUN PAPERS PY

# 2  companion Grid B
say "2 Grid B -> $R2RUN"
OUT="$R2RUN" bash "$REPO/scripts/rev2_eds_gridb.sh" all || die "Grid B failed; run this command again to resume"
n="$(ls "$R2RUN"/gridb_parts/*/results_raw.parquet 2>/dev/null | wc -l | tr -d ' ')"
[ "$n" -ge 32 ] || die "Grid B has $n of 32 tasks; see $R2RUN/progress.log, then run this command again"

if [ "${ODONATA:-0}" = 1 ]; then
  say "   Odonata check (GBIF records in $PAPERS/filter_bias)"
  (cd "$REPO" && "$PY" -W ignore scripts/rev2_eds_rerun_d_odonata_replacement.py) || die "Odonata check failed"
fi

# 3  every analysis, table and figure
say "3 analyses -> $WS"
bash "$REPO/scripts/rev2_eds_chain.sh" \
  || die "a step of the chain did not finish (see $WS/chain.log and $WS/logs); run this command again"

# 4  comparison with the reported run
if [ -d "$REF" ] && [ "$(cd "$REF" && pwd)" != "$(cd "$WS" && pwd)" ]; then
  say "4 comparison with $REF"
  "$PY" "$REPO/scripts/rev2_eds_compare_runs.py" "$REF" "$WS"
else
  say "4 no reference outputs at $REF; comparison skipped"
fi
