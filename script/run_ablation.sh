#!/usr/bin/env bash
# ------------------------------------------------------------------
# MGSMamba: Ablation study runner
#
# Runs all ablation configs sequentially and records results.
#
# Usage:
#   bash script/run_ablation.sh                     # run all ablations
#   bash script/run_ablation.sh modelnet k4         # run a specific ablation
# ------------------------------------------------------------------
set -e

# Configuration list: (config_path, exp_name_suffix)
declare -a ABLATIONS=(
  "cfgs/ablation_k4.yaml:k4"
  "cfgs/ablation_k16.yaml:k16"
  "cfgs/ablation_shift2.yaml:shift2"
  "cfgs/ablation_shift4.yaml:shift4"
  "cfgs/ablation_group16.yaml:group16"
  "cfgs/ablation_group64.yaml:group64"
  "cfgs/ablation_numgroup64.yaml:numgroup64"
  "cfgs/ablation_norm_layernorm.yaml:norm_layernorm"
  "cfgs/ablation_geom_normal.yaml:geom_normal"
  "cfgs/ablation_geom_density.yaml:geom_density"
  "cfgs/ablation_geom_none.yaml:geom_none"
  "cfgs/ablation_no_postoken.yaml:no_postoken"
  "cfgs/ablation_pool_max.yaml:pool_max"
  "cfgs/ablation_pool_maxmean.yaml:pool_maxmean"
  "cfgs/ablation_density_fixed.yaml:density_fixed"
)

# Results file
RESULTS_FILE="experiments/ablation_results.txt"
> "${RESULTS_FILE}"

# Filter if specific ablation requested
RUN_SINGLE="${1:-all}"
RUN_FILTER="${2:-}"

run_ablation() {
  local CONFIG="$1"
  local SUFFIX="$2"
  local EXP_NAME="mgsmamba_ablation_${SUFFIX}"

  echo ""
  echo "=============================================="
  echo "Running ablation: ${SUFFIX}  (config: ${CONFIG})"
  echo "=============================================="

  CUDA_VISIBLE_DEVICES=0 python main.py \
    --config "${CONFIG}" \
    --exp_name "${EXP_NAME}" \
    --scratch_model

  # Extract best accuracy
  LOG_DIR="./experiments/${EXP_NAME}/cfgs/${EXP_NAME}"
  LOG_FILE=$(ls -t "${LOG_DIR}"/*.log 2>/dev/null | head -1)
  if [ -n "${LOG_FILE}" ]; then
    BEST_ACC=$(grep "\[BEST MODEL\]" "${LOG_FILE}" | tail -1 | grep -oP 'acc = \K[0-9.]+')
    echo "${SUFFIX}: ${BEST_ACC}" >> "${RESULTS_FILE}"
    echo "  → Best acc = ${BEST_ACC}"
  else
    echo "${SUFFIX}: FAILED (no log)" >> "${RESULTS_FILE}"
    echo "  → FAILED"
  fi
}

if [ "${RUN_SINGLE}" = "all" ]; then
  for ENTRY in "${ABLATIONS[@]}"; do
    CONFIG="${ENTRY%%:*}"
    SUFFIX="${ENTRY##*:}"
    run_ablation "${CONFIG}" "${SUFFIX}"
  done
else
  # Run specific ablation(s)
  for ENTRY in "${ABLATIONS[@]}"; do
    CONFIG="${ENTRY%%:*}"
    SUFFIX="${ENTRY##*:}"
    if [ "${SUFFIX}" = "${RUN_SINGLE}" ] || [ "${RUN_SINGLE}" = "${CONFIG}" ]; then
      run_ablation "${CONFIG}" "${SUFFIX}"
    fi
  done
fi

echo ""
echo "=============================================="
echo "All ablation results:"
cat "${RESULTS_FILE}"
echo "=============================================="
