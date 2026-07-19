#!/usr/bin/env bash
# --------------------------------------------------------
# MGSMamba: Semantic segmentation on ShapeNetPart
# --------------------------------------------------------
set -e

EXP_NAME="mgsmamba_shapenetpart_seg"
CUDA_VISIBLE_DEVICES=0 python main.py \
  --config cfgs/seg_mgsmamba_shapenetpart.yaml \
  --exp_name ${EXP_NAME} \
  --seg_model \
  ${@:1}
