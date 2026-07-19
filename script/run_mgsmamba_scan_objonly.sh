#!/usr/bin/env bash
# --------------------------------------------------------
# MGSMamba: Training from scratch on ScanObjectNN (OBJ_ONLY)
# --------------------------------------------------------
set -e

EXP_NAME="mgsmamba_scan_objonly_scratch"
CUDA_VISIBLE_DEVICES=0 python main.py \
  --config cfgs/finetune_mgsmamba_scan_objonly.yaml \
  --exp_name ${EXP_NAME} \
  --scratch_model \
  ${@:1}
