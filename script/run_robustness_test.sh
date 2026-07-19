#!/usr/bin/env bash
# ------------------------------------------------------------------
# MGSMamba: Robustness evaluation on trained checkpoints
# ------------------------------------------------------------------
set -e

CKPT_PATH="${1:-./experiments/mgsmamba_modelnet40_scratch/cfgs/mgsmamba_modelnet40_scratch/ckpt-best.pth}"
DATASET="${2:-modelnet}"  # modelnet | scan_hardest | scan_objbg | scan_objonly

case "${DATASET}" in
  modelnet)
    CONFIG="cfgs/finetune_mgsmamba_modelnet.yaml"
    RESULTS_DIR="robustness_results/modelnet"
    ;;
  scan_hardest)
    CONFIG="cfgs/finetune_mgsmamba_scan_hardest.yaml"
    RESULTS_DIR="robustness_results/scan_hardest"
    ;;
  scan_objbg)
    CONFIG="cfgs/finetune_mgsmamba_scan_objbg.yaml"
    RESULTS_DIR="robustness_results/scan_objbg"
    ;;
  scan_objonly)
    CONFIG="cfgs/finetune_mgsmamba_scan_objonly.yaml"
    RESULTS_DIR="robustness_results/scan_objonly"
    ;;
  *)
    echo "Usage: $0 <ckpt_path> <dataset>"
    exit 1
    ;;
esac

echo "Running robustness evaluation..."
echo "  Config: ${CONFIG}"
echo "  Checkpoint: ${CKPT_PATH}"
echo "  Results: ${RESULTS_DIR}"

CUDA_VISIBLE_DEVICES=0 python tools/robustness_eval.py \
  --config "${CONFIG}" \
  --ckpt "${CKPT_PATH}" \
  --results_dir "${RESULTS_DIR}" \
  --num_workers 4
