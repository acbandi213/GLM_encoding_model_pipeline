#!/bin/zsh
# Multi-seed statistics for one lever config. For each seed:
#   1. train + balanced-export + readout (naive slope row -> enriched_seed_metrics.csv)
#   2. leakage-corrected global LOO, SHARDED across 4 processes (~4x faster)
#   3. combine -> LOO slope row -> seed_loo.csv
# Usage:  zsh seeds_batch.sh <place_field_gain> <lambda_act> <seed1> <seed2> ...
# Resilient: a failed seed is logged and skipped, the rest continue.
cd "$(dirname "$0")/../.."
LOG=RNN_modeling/report/logs
mkdir -p "$LOG"
PF="$1"; LA="$2"; shift 2
NSH=4
for S in "$@"; do
  TAG="enr_g1.2_pf${PF}_la${LA}_s${S}"
  DATE="rd_${TAG}"
  echo "=== seed $S ($TAG): train + fit ==="
  PYTHONUNBUFFERED=1 python RNN_modeling/analysis/run_enriched_seeds.py --seed "$S" \
    --place_field_gain "$PF" --lambda_act "$LA" > "$LOG/seed_${TAG}_fit.log" 2>&1
  grep -E "NAIVE slope|steady-state|responsive=" "$LOG/seed_${TAG}_fit.log" | tail -3
  echo "=== seed $S: sharded LOO ($NSH shards) ==="
  pids=()
  for i in $(seq 0 $((NSH-1))); do
    OMP_NUM_THREADS=2 python RNN_modeling/analysis/loo_sharded.py "$DATE" --shard "$i" --nshards "$NSH" \
      > "$LOG/seed_${TAG}_loo_sh${i}.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  python RNN_modeling/analysis/loo_sharded.py "$DATE" --combine > "$LOG/seed_${TAG}_loo_combine.log" 2>&1
  grep -E "COMBINE|LOO slope" "$LOG/seed_${TAG}_loo_combine.log" | tail -2
done
echo "=== seeds_batch done for pf=$PF la=$LA seeds: $@ ==="
