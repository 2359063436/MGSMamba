#!/usr/bin/env bash
# ------------------------------------------------------------------
# MGSMamba: Voting evaluation on a trained checkpoint
#
# Usage:
#   bash script/run_vote.sh <config> <ckpt_path> [vote_times=10]
#
# Examples:
#   bash script/run_vote.sh cfgs/finetune_mgsmamba_modelnet.yaml \
#     ./experiments/mgsmamba_modelnet40_scratch/cfgs/mgsmamba_modelnet40_scratch/ckpt-best.pth 10
# ------------------------------------------------------------------
set -e

CONFIG="${1:-cfgs/finetune_mgsmamba_modelnet.yaml}"
CKPT="${2:-./experiments/mgsmamba_modelnet40_scratch/cfgs/mgsmamba_modelnet40_scratch/ckpt-best.pth}"
VOTE_TIMES="${3:-10}"
GPU_ID="${4:-0}"

EXP_NAME=$(basename "${CONFIG}" .yaml)_vote

echo "=========================================="
echo "Voting evaluation"
echo "  Config:      ${CONFIG}"
echo "  Checkpoint:  ${CKPT}"
echo "  Vote times:  ${VOTE_TIMES}"
echo "  Experiment:  ${EXP_NAME}"
echo "=========================================="

CUDA_VISIBLE_DEVICES=${GPU_ID} python main.py \
  --config "${CONFIG}" \
  --exp_name "${EXP_NAME}" \
  --test \
  --vote \
  --vote_times "${VOTE_TIMES}" \
  --ckpts "${CKPT}" \
  --num_workers 4
