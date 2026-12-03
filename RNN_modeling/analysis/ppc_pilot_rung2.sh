#!/bin/zsh
# Phase-4 M4.1 RUNG-2 pilot: route reward-history/context inputs to the low-h periphery
# (--route_context 1) so context-dependence lives in the sparse periphery and the hub
# backbone carries the context-invariant decision. Tests whether this flips the wrong-sign
# rung-1 alignment (corr(h,|CPI|) +0.23/+0.32) NEGATIVE. Rung-1 controls (homog, nocg,
# baseline) already exist, so this only needs the 2 trained seeds + their frozen baselines.
#   1. seed 1 rung-2 TRAINED + sharded LOO   (corr(h,|CPI|) + LOO slope + guards)
#   2. seed 1 rung-2 --no_train baseline      (earned-vs-builtin: routing geometry at init)
#   3. seed 2 rung-2 TRAINED + sharded LOO
#   4. seed 2 rung-2 --no_train baseline
# GO for the full batch: trained corr(h,|CPI|) robustly NEGATIVE, beyond the frozen baseline,
# corr(belief,h) strongly negative (routing persisted), corr(h,fde)~0.
set -u
cd "$(dirname "$0")/../.."
LOG=RNN_modeling/report/logs
mkdir -p "$LOG"
echo "===== PPC M4.1 RUNG-2 PILOT start ====="

for S in 1 2; do
  echo "----- seed $S rung-2 trained + LOO -----"
  zsh RNN_modeling/analysis/ppc_batch.sh rung2 256 "$S"

  echo "----- seed $S rung-2 --no_train baseline -----"
  D=$(python RNN_modeling/analysis/run_ppc_seeds.py --seed "$S" --n_units 256 --route_context 1 --no_train --print_tag)
  PYTHONUNBUFFERED=1 python RNN_modeling/analysis/run_ppc_seeds.py --seed "$S" --n_units 256 \
    --route_context 1 --no_train --gate > "$LOG/rd_${D}_fit.log" 2>&1
  grep -E "responsive=|EARNED|guards|sanity" "$LOG/rd_${D}_fit.log" | tail -4
done

echo "===== PPC M4.1 RUNG-2 PILOT done ====="
