#!/bin/zsh
# Step A gate batch — multi-seed metrics at an arbitrary N (generalises seeds_batch.sh).
# For each seed:
#   1. run_enriched_seeds.py --gate  -> train + balanced-export + readout + naive slope
#      + weak/strong-form CD split + PR/k90 dimensionality   (row -> enriched_seed_metrics.csv)
#   2. leakage-corrected global LOO, SHARDED across NSH processes
#   3. combine -> LOO slope row -> seed_loo.csv
#
# Usage:  zsh gate_batch.sh <N> <place_field_gain> <lambda_act> <recurrent 0|1> <seed1> <seed2> ...
#   e.g.  zsh gate_batch.sh 256 2.0 0.0 1  1 2 3 4 5 6        # 6 baseline seeds at N=256
#         zsh gate_batch.sh 256 2.0 0.0 0  1 2 3 4           # feedforward control at N=256
# Resilient: a failed seed is logged and skipped, the rest continue.
cd "$(dirname "$0")/../.."
LOG=RNN_modeling/report/logs
mkdir -p "$LOG"
N="$1"; PF="$2"; LA="$3"; REC="$4"; shift 4
# NSH was 4 with a comment claiming "~4x faster on 8 cores" — this box has 24, and
# measured shard efficiency is 93% at 8 shards (7.43x on 8). Each shard is capped at
# OMP_NUM_THREADS=2, so 8 shards = 16 of 24 threads. (2026-07-16)
NSH=${NSH:-8}
for S in "$@"; do
  # mirror make_model_tag(): _N suffix only when N != 128, _ff when recurrent=0
  TAG="enr_g1.2_pf${PF}_la${LA}"
  [ "$N" != "128" ] && TAG="${TAG}_N${N}"
  TAG="${TAG}_s${S}"
  [ "$REC" = "0" ] && TAG="${TAG}_ff"
  DATE="rd_${TAG}"
  echo "=== seed $S ($TAG): train + fit + gate metrics ==="
  PYTHONUNBUFFERED=1 python RNN_modeling/analysis/run_enriched_seeds.py --seed "$S" \
    --n_units "$N" --recurrent "$REC" --place_field_gain "$PF" --lambda_act "$LA" --gate \
    > "$LOG/seed_${TAG}_fit.log" 2>&1
  grep -E "NAIVE slope|steady-state|responsive=|weak/strong|dimensionality" "$LOG/seed_${TAG}_fit.log" | tail -6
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
echo "=== gate_batch done: N=$N pf=$PF la=$LA rec=$REC seeds: $@ ==="
