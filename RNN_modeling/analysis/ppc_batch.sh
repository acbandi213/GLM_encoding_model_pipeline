#!/bin/zsh
# Phase-4 M4.1 batch — PPC-native network, multi-seed at N=256.
# For each seed:
#   1. run_ppc_seeds.py <mode flags> --gate   -> train/build + balanced export + GLM
#      readout + naive slope + the earned/guard/saboteur diagnostics (row -> ppc_seed_metrics.csv)
#   2. leakage-corrected global LOO, SHARDED across NSH processes (~4x faster on 8 cores)
#   3. combine -> LOO slope row -> seed_loo.csv
# The DATE (readout dir) tag is derived from the driver itself (--print_tag) so it can
# never drift from make_tag(). Resilient: a failed seed is logged and skipped.
#
# Usage:  zsh ppc_batch.sh <mode> <N> <seed1> <seed2> ...
#   mode ∈ { rung1 | notrain | nocg | homog }
#     rung1   : prior + task only (the M4.1 gate)                      --coupling_mode inout
#     notrain : frozen random-init baseline (earned-vs-builtin ctrl)   --no_train
#     nocg    : context-gating OFF (input-geometry ctrl)               --context_gated 0
#     homog   : coupling-homogeneous control (h=1)                     --coupling_mode homogeneous
#   e.g.  zsh ppc_batch.sh rung1 256 1 2 3 4 5 6 7 8      # the >=8-seed M4.1 gate
#         zsh ppc_batch.sh notrain 256 1 2               # frozen baseline for the pilot
cd "$(dirname "$0")/../.."
LOG=RNN_modeling/report/logs
mkdir -p "$LOG"
MODE="$1"; N="$2"; shift 2
NSH=4
case "$MODE" in
  rung1)   FLAGS=(--coupling_mode inout) ;;
  rung2)   FLAGS=(--coupling_mode inout --route_context 1) ;;  # route context/belief inputs to low-h periphery
  notrain) FLAGS=(--coupling_mode inout --no_train) ;;
  nocg)    FLAGS=(--coupling_mode inout --context_gated 0) ;;
  homog)   FLAGS=(--coupling_mode homogeneous) ;;
  *) echo "unknown mode '$MODE' (rung1|rung2|notrain|nocg|homog)"; exit 1 ;;
esac

for S in "$@"; do
  DATE="rd_$(python RNN_modeling/analysis/run_ppc_seeds.py --seed "$S" --n_units "$N" "${FLAGS[@]}" --print_tag)"
  echo "=== [$MODE] seed $S ($DATE): train/build + fit + gate metrics ==="
  PYTHONUNBUFFERED=1 python RNN_modeling/analysis/run_ppc_seeds.py --seed "$S" \
    --n_units "$N" "${FLAGS[@]}" --gate \
    > "$LOG/${DATE}_fit.log" 2>&1
  grep -E "responsive=|EARNED|guards|sanity|NAIVE slope|steady-state" "$LOG/${DATE}_fit.log" | tail -7
  echo "=== [$MODE] seed $S: sharded LOO ($NSH shards) ==="
  pids=()
  for i in $(seq 0 $((NSH-1))); do
    OMP_NUM_THREADS=2 python RNN_modeling/analysis/loo_sharded.py "$DATE" --shard "$i" --nshards "$NSH" \
      > "$LOG/${DATE}_loo_sh${i}.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  python RNN_modeling/analysis/loo_sharded.py "$DATE" --combine > "$LOG/${DATE}_loo_combine.log" 2>&1
  grep -E "COMBINE|LOO slope" "$LOG/${DATE}_loo_combine.log" | tail -2
done
echo "=== ppc_batch done: mode=$MODE N=$N seeds: $@ ==="
