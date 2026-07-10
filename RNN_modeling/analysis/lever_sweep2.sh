#!/bin/zsh
# Lever round 2: place_field_gain is the winning lever (round 1: pf4.0 -> naive -0.164
# vs baseline -0.127; activity penalty backfired). Push pf higher to suppress the CD
# coupling bump further, watching that CD count / two-sidedness / accuracy hold up.
set -e
cd "$(dirname "$0")/../.."
LOG=RNN_modeling/report/logs
mkdir -p "$LOG"
run () {  # pf
  echo "=== lever pf=$1 la=0.0 (seed 1) ==="
  PYTHONUNBUFFERED=1 python RNN_modeling/analysis/run_enriched_seeds.py --seed 1 \
    --place_field_gain "$1" --lambda_act 0.0 \
    > "$LOG/lever_pf$1_la0.0.log" 2>&1
  grep -E "^enr_|NAIVE slope|BASE-model FDE|steady-state" "$LOG/lever_pf$1_la0.0.log" | tail -4
}
run 6.0
run 8.0
echo "=== lever sweep 2 done ==="
