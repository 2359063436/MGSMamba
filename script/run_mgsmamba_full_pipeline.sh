#!/usr/bin/env bash
# ------------------------------------------------------------------
# MGSMamba: Full pipeline — 8192pts train + vote + multi-seed
#
# Runs:
#   1. Seed 0 training (8192 pts, from scratch)
#   2. Voting evaluation on best checkpoint
#   3. Seed 1,2 training for mean±std
# ------------------------------------------------------------------
set -e

CONFIG="cfgs/finetune_mgsmamba_modelnet_8k.yaml"
BASE_EXP="mgsmamba_modelnet40_8k"
RESULTS_FILE="experiments/${BASE_EXP}_results.txt"
> "${RESULTS_FILE}"

echo "=============================================="
echo "Step 1/3: Training seed 0 (8192 pts)"
echo "=============================================="
python main.py \
  --config "${CONFIG}" \
  --exp_name "${BASE_EXP}_seed0" \
  --seed 0 \
  --scratch_model

CKPT0="./experiments/${BASE_EXP}_seed0/cfgs/${BASE_EXP}_seed0/ckpt-best.pth"
ACC0=$(grep "\[BEST MODEL\]" "./experiments/${BASE_EXP}_seed0/cfgs/${BASE_EXP}_seed0"/*.log 2>/dev/null | tail -1 | grep -oP 'acc = \K[0-9.]+')
echo "seed0: ${ACC0}" >> "${RESULTS_FILE}"

echo ""
echo "=============================================="
echo "Step 2/3: Voting on seed 0"
echo "=============================================="
python main.py \
  --config "${CONFIG}" \
  --exp_name "${BASE_EXP}_vote" \
  --test --vote --vote_times 10 \
  --ckpts "${CKPT0}"

echo ""
echo "=============================================="
echo "Step 3/3: Training seeds 1,2"
echo "=============================================="
for SEED in 1 2; do
  echo "--- Training seed ${SEED} ---"
  python main.py \
    --config "${CONFIG}" \
    --exp_name "${BASE_EXP}_seed${SEED}" \
    --seed ${SEED} \
    --scratch_model

  LOG_DIR="./experiments/${BASE_EXP}_seed${SEED}/cfgs/${BASE_EXP}_seed${SEED}"
  LOG_FILE=$(ls -t "${LOG_DIR}"/*.log 2>/dev/null | head -1)
  if [ -n "${LOG_FILE}" ]; then
    ACC=$(grep "\[BEST MODEL\]" "${LOG_FILE}" | tail -1 | grep -oP 'acc = \K[0-9.]+')
    echo "seed${SEED}: ${ACC}" >> "${RESULTS_FILE}"
    echo "seed${SEED} acc = ${ACC}"
  fi
done

echo ""
echo "=============================================="
echo "Final results (mean±std):"
cat "${RESULTS_FILE}"
python -c "
import numpy as np
accs = [float(l.split(':')[1].strip()) for l in open('${RESULTS_FILE}') if 'seed' in l]
print(f'Accuracies: {accs}')
print(f'Mean ± Std: {np.mean(accs):.4f} ± {np.std(accs):.4f}')
"
echo "=============================================="
