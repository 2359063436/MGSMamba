#!/usr/bin/env bash
# ------------------------------------------------------------------
# Batch ablation runner — 7 remaining ModelNet40 ablations (300 epochs each)
#
# Usage:
#   bash script/run_ablation_batch.sh
# ------------------------------------------------------------------
set -e

BASE_DIR="$HOME/Mamba3D-main (2)/Mamba3D-main"
cd "$BASE_DIR"

# 7 remaining ablations (k4 running, shifts done)
ABLATIONS=(
  "cfgs/ablation_k16.yaml:k16"
  "cfgs/ablation_geom_normal.yaml:geom_normal"
  "cfgs/ablation_geom_density.yaml:geom_density"
  "cfgs/ablation_geom_none.yaml:geom_none"
  "cfgs/ablation_norm_layernorm.yaml:norm_layernorm"
  "cfgs/ablation_pool_max.yaml:pool_max"
  "cfgs/ablation_no_postoken.yaml:no_postoken"
)

for ENTRY in "${ABLATIONS[@]}"; do
  CONFIG="${ENTRY%%:*}"
  SUFFIX="${ENTRY##*:}"
  EXP_NAME="ablation_${SUFFIX}"
  
  echo ""
  echo "=============================================="
  echo "[$(date)] Starting: ${SUFFIX}"
  echo "=============================================="

  CUDA_VISIBLE_DEVICES=0 python main.py \
    --config "${CONFIG}" \
    --exp_name "${EXP_NAME}" \
    --scratch_model --seed 0

  # Log result
  LOG_DIR="$BASE_DIR/experiments/${EXP_NAME}/cfgs/${EXP_NAME}"
  LOG_FILE=$(ls -t "${LOG_DIR}"/*.log 2>/dev/null | head -1)
  if [ -n "${LOG_FILE}" ]; then
    BEST=$(grep "BEST MODEL" "${LOG_FILE}" | tail -1 | grep -o "acc = [0-9.]*")
    echo "${SUFFIX}: ${BEST}" >> "$BASE_DIR/experiments/ablation_results.txt"
    echo "  → ${BEST}"
  fi
done

echo ""
echo "=============================================="
echo "All 7 ablations complete!"
cat "$BASE_DIR/experiments/ablation_results.txt"
echo "=============================================="
