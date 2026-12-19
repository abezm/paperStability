#!/bin/bash
# Regenerates every number and figure of the paper from the stored fits, then runs the
# verification suite.  Numbers: stab2-latex/generated/.  Figures: stab2-latex/figs/.
# Output of each script: logs/ (or the folder given as first argument).
cd "$(dirname "$0")" || exit 1
LOGS=${1:-logs}; mkdir -p "$LOGS"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg
fail=0
stage() {                       # runs the scripts of one stage side by side
  local pids=() names=("$@")
  for s in "$@"; do ( SECONDS=0; python3 "$s" > "$LOGS/$(basename "$s" .py).log" 2>&1; r=$?
                      echo "exit $r, $SECONDS s  $s"; exit $r ) & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
}
S=stability
stage $S/survey.py
stage $S/compressed-fiber-check.py $S/fd-check.py $S/model-selection.py $S/global-unconstrained-fit.py \
      $S/constraint-cost.py $S/fd-survey.py $S/holz-fixed-structure.py $S/niestrawska-W.py \
      $S/profile-W-cases.py $S/secant-check.py $S/plot-cases.py
stage $S/bic-ladder.py          # reads model-selection
stage $S/plot-profile-W.py      # reads bic-ladder
stage $S/noise-check.py verify-paper.py    # read the generated values
[ $fail = 0 ] && echo "all scripts finished without errors" || echo "at least one script failed, see $LOGS"
exit $fail
