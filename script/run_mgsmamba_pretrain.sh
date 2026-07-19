#!/usr/bin/env bash
# --------------------------------------------------------
# MGSMamba: PointMAE-style pretraining on ShapeNet-55
# --------------------------------------------------------
set -e

EXP_NAME="mgsmamba_pretrain"
CUDA_VISIBLE_DEVICES=0 python main.py \
  --config cfgs/pretrain_mgsmamba.yaml \
  --exp_name ${EXP_NAME} \
  ${@:1}
