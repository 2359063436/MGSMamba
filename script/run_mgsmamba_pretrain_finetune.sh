#!/usr/bin/env bash
# ------------------------------------------------------------------
# MGSMamba: Pretrain + Finetune pipeline
#
# Step 1: PointMAE-style pretraining on ShapeNet-55
# Step 2: Finetune on target dataset with pretrained weights
#
# Usage:
#   bash script/run_mgsmamba_pretrain_finetune.sh modelnet    # ModelNet40
#   bash script/run_mgsmamba_pretrain_finetune.sh scan_hardest
# ------------------------------------------------------------------
set -e

DATASET="${1:-modelnet}"
PRETRAIN_EXP="mgsmamba_pretrain"

# === Step 1: Pretrain on ShapeNet-55 ===
echo ""
echo "=============================================="
echo "Step 1/2: Pretraining on ShapeNet-55"
echo "=============================================="
bash script/run_mgsmamba_pretrain.sh

# Find best pretrained checkpoint
PRETRAIN_CKPT="./experiments/${PRETRAIN_EXP}/cfgs/${PRETRAIN_EXP}/ckpt-best.pth"
if [ ! -f "${PRETRAIN_CKPT}" ]; then
  # Try last checkpoint
  PRETRAIN_CKPT="./experiments/${PRETRAIN_EXP}/cfgs/${PRETRAIN_EXP}/ckpt-last.pth"
fi
echo "Using pretrained checkpoint: ${PRETRAIN_CKPT}"

if [ ! -f "${PRETRAIN_CKPT}" ]; then
  echo "ERROR: No pretrained checkpoint found!"
  exit 1
fi

# === Step 2: Finetune on target dataset ===
case "${DATASET}" in
  modelnet)
    CONFIG="cfgs/finetune_mgsmamba_modelnet.yaml"
    EXP_NAME="mgsmamba_modelnet40_finetune"
    ;;
  scan_hardest)
    CONFIG="cfgs/finetune_mgsmamba_scan_hardest.yaml"
    EXP_NAME="mgsmamba_scan_hardest_finetune"
    ;;
  scan_objbg)
    CONFIG="cfgs/finetune_mgsmamba_scan_objbg.yaml"
    EXP_NAME="mgsmamba_scan_objbg_finetune"
    ;;
  scan_objonly)
    CONFIG="cfgs/finetune_mgsmamba_scan_objonly.yaml"
    EXP_NAME="mgsmamba_scan_objonly_finetune"
    ;;
  *)
    echo "Unknown dataset: ${DATASET}"
    exit 1
    ;;
esac

echo ""
echo "=============================================="
echo "Step 2/2: Finetuning on ${DATASET}"
echo "  Config: ${CONFIG}"
echo "  Pretrain: ${PRETRAIN_CKPT}"
echo "=============================================="

CUDA_VISIBLE_DEVICES=0 python main.py \
  --config "${CONFIG}" \
  --exp_name "${EXP_NAME}" \
  --finetune_model \
  --ckpts "${PRETRAIN_CKPT}" \
  ${@:2}

echo ""
echo "=============================================="
echo "Pipeline complete!"
echo "  Pretrain: ${PRETRAIN_CKPT}"
echo "  Finetune: ./experiments/${EXP_NAME}"
echo "=============================================="
