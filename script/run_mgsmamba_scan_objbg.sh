#!/usr/bin/env bash
# --------------------------------------------------------
# MGSMamba: Training from scratch on ScanObjectNN (OBJ_BG)
# --------------------------------------------------------
set -e

EXP_NAME="mgsmamba_scan_objbg_scratch"
CUDA_VISIBLE_DEVICES=0 python main.py \
  --config cfgs/finetune_mgsmamba_scan_objbg.yaml \
  --exp_name ${EXP_NAME} \
  --scratch_model \
  ${@:1}
