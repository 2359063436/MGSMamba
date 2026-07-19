#!/usr/bin/env bash
# --------------------------------------------------------
# MGSMamba: Training script for ModelNet40 (from scratch)
# --------------------------------------------------------
set -e

EXP_NAME="mgsmamba_modelnet40_scratch"
CUDA_VISIBLE_DEVICES=0 python main.py \
  --config cfgs/finetune_mgsmamba_modelnet.yaml \
  --exp_name ${EXP_NAME} \
  --scratch_model \
  ${@:1}
