#!/usr/bin/env bash
# ------------------------------------------------------------------
# MGSMamba: Multi-seed training (3 runs) for mean ± std reporting
#
# Usage:
#   bash script/run_mgsmamba_multiseed.sh modelnet       # ModelNet40
#   bash script/run_mgsmamba_multiseed.sh scan_hardest   # ScanObjectNN hardest
#   bash script/run_mgsmamba_multiseed.sh scan_objbg     # ScanObjectNN obj_bg
#   bash script/run_mgsmamba_multiseed.sh scan_objonly   # ScanObjectNN obj_only
# ------------------------------------------------------------------
set -e

DATASET="${1:-modelnet}"
SEEDS=(0 1 2)  # 3 independent runs

case "${DATASET}" in
  modelnet)
    CONFIG="cfgs/finetune_mgsmamba_modelnet.yaml"
    EXP_BASE="mgsmamba_modelnet40_seed"
    ;;
  scan_hardest)
    CONFIG="cfgs/finetune_mgsmamba_scan_hardest.yaml"
    EXP_BASE="mgsmamba_scan_hardest_seed"
    ;;
  scan_objbg)
    CONFIG="cfgs/finetune_mgsmamba_scan_objbg.yaml"
    EXP_BASE="mgsmamba_scan_objbg_seed"
    ;;
  scan_objonly)
    CONFIG="cfgs/finetune_mgsmamba_scan_objonly.yaml"
    EXP_BASE="mgsmamba_scan_objonly_seed"
    ;;
  *)
    echo "Unknown dataset: ${DATASET}"
    echo "Usage: $0 {modelnet|scan_hardest|scan_objbg|scan_objonly}"
    exit 1
    ;;
esac

echo "=========================================="
echo "Multi-seed training for ${DATASET}"
echo "Seeds: ${SEEDS[*]}"
echo "=========================================="

# Store accuracies for mean±std computation
ACC_FILE="./experiments/${EXP_BASE}_accuracies.txt"
> "${ACC_FILE}"

for SEED in "${SEEDS[@]}"; do
  EXP_NAME="${EXP_BASE}${SEED}"
  echo ""
  echo "--- Running seed=${SEED}, experiment=${EXP_NAME} ---"
  CUDA_VISIBLE_DEVICES=0 python main.py \
    --config "${CONFIG}" \
    --exp_name "${EXP_NAME}" \
    --seed "${SEED}" \
    --scratch_model \
    ${@:2}
  
  # Extract best accuracy from log
  LOG_DIR="./experiments/${EXP_NAME}/cfgs/${EXP_NAME}"
  LOG_FILE=$(ls -t "${LOG_DIR}"/*.log 2>/dev/null | head -1)
  if [ -n "${LOG_FILE}" ]; then
    BEST_ACC=$(grep "\[BEST MODEL\]" "${LOG_FILE}" | tail -1 | grep -oP 'acc = \K[0-9.]+')
    echo "Seed ${SEED}: Best acc = ${BEST_ACC}"
    echo "${BEST_ACC}" >> "${ACC_FILE}"
  fi
done

echo ""
echo "=========================================="
echo "Multi-seed results for ${DATASET}:"
if [ -s "${ACC_FILE}" ]; then
  python -c "
accs = [float(l.strip()) for l in open('${ACC_FILE}') if l.strip()]
if accs:
    import numpy as np
    mean = np.mean(accs)
    std = np.std(accs)
    print(f'Accuracies: {accs}')
    print(f'Mean ± Std: {mean:.4f} ± {std:.4f}')
    print(f'Mean (2dp): {mean:.2f} ± {std:.2f}')
"
fi
echo "=========================================="
