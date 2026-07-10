#!/bin/zsh
# Lever exploration at seed 1 (fast naive slope; LOO confirmation done separately on
# the winner). Each config: train enriched net + export balanced battery + readout,
# appends one row to report/enriched_seed_metrics.csv. Goal: push slope(gain,|CPI|)
# more negative than the -0.127 baseline (toward data -0.27) without breaking behavior.
set -e
cd "$(dirname "$0")/../.."
LOG=RNN_modeling/report/logs
mkdir -p "$LOG"
run () {  # pf, la
  echo "=== lever pf=$1 la=$2 (seed 1) ==="
  python RNN_modeling/analysis/run_enriched_seeds.py --seed 1 \
    --place_field_gain "$1" --lambda_act "$2" \
    > "$LOG/lever_pf$1_la$2.log" 2>&1
  grep -E "^enr_|NAIVE slope|BASE-model FDE|steady-state" "$LOG/lever_pf$1_la$2.log" | tail -4
}
run 4.0 0.0
run 2.0 0.1
run 4.0 0.1
echo "=== lever sweep done ==="
