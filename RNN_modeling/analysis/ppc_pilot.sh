#!/bin/zsh
# Phase-4 M4.1 PILOT (go/no-go before the full >=8-seed batch). N=256.
# Ordered so the DECISIVE seed-1 trained-vs-frozen-baseline comparison lands first.
# Steps (rows -> ppc_seed_metrics.csv; LOO rows -> seed_loo.csv):
#   1. seed 1 rung-1 TRAINED  + sharded LOO   (headline slope + corr(h,|CPI|) + guards)
#   2. seed 1 --no_train baseline             (earned-vs-builtin: corr(h,|CPI|) at init)
#   3. seed 2 rung-1 TRAINED  + sharded LOO
#   4. seed 2 --no_train baseline
#   5. seed 1 --context_gated 0 (trained)     (input-geometry control)
#   6. seed 1 --coupling_mode homogeneous     (heterogeneity control; flat slope expected)
# Go/no-go (judged after steps 1-4): trained corr(h,|CPI|) robustly NEGATIVE, meaningfully
# beyond the frozen baseline, corr(h,fde)~0, belief-drive NOT concentrated at high h.
set -u
cd "$(dirname "$0")/../.."
LOG=RNN_modeling/report/logs
mkdir -p "$LOG"
echo "===== PPC M4.1 PILOT start ====="

echo "----- step 1/6: seed 1 rung-1 trained + LOO -----"
zsh RNN_modeling/analysis/ppc_batch.sh rung1 256 1

echo "----- step 2/6: seed 1 --no_train baseline -----"
D=$(python RNN_modeling/analysis/run_ppc_seeds.py --seed 1 --n_units 256 --no_train --print_tag)
PYTHONUNBUFFERED=1 python RNN_modeling/analysis/run_ppc_seeds.py --seed 1 --n_units 256 --no_train --gate \
  > "$LOG/rd_${D}_fit.log" 2>&1
grep -E "responsive=|EARNED|guards|sanity" "$LOG/rd_${D}_fit.log" | tail -4

echo "----- step 3/6: seed 2 rung-1 trained + LOO -----"
zsh RNN_modeling/analysis/ppc_batch.sh rung1 256 2

echo "----- step 4/6: seed 2 --no_train baseline -----"
D=$(python RNN_modeling/analysis/run_ppc_seeds.py --seed 2 --n_units 256 --no_train --print_tag)
PYTHONUNBUFFERED=1 python RNN_modeling/analysis/run_ppc_seeds.py --seed 2 --n_units 256 --no_train --gate \
  > "$LOG/rd_${D}_fit.log" 2>&1
grep -E "responsive=|EARNED|guards|sanity" "$LOG/rd_${D}_fit.log" | tail -4

echo "----- step 5/6: seed 1 --context_gated 0 (trained) -----"
D=$(python RNN_modeling/analysis/run_ppc_seeds.py --seed 1 --n_units 256 --context_gated 0 --print_tag)
PYTHONUNBUFFERED=1 python RNN_modeling/analysis/run_ppc_seeds.py --seed 1 --n_units 256 --context_gated 0 --gate \
  > "$LOG/rd_${D}_fit.log" 2>&1
grep -E "responsive=|EARNED|guards|sanity" "$LOG/rd_${D}_fit.log" | tail -4

echo "----- step 6/6: seed 1 homogeneous control (trained) -----"
D=$(python RNN_modeling/analysis/run_ppc_seeds.py --seed 1 --n_units 256 --coupling_mode homogeneous --print_tag)
PYTHONUNBUFFERED=1 python RNN_modeling/analysis/run_ppc_seeds.py --seed 1 --n_units 256 --coupling_mode homogeneous --gate \
  > "$LOG/rd_${D}_fit.log" 2>&1
grep -E "responsive=|EARNED|guards|sanity|NAIVE slope" "$LOG/rd_${D}_fit.log" | tail -5

echo "===== PPC M4.1 PILOT done ====="
