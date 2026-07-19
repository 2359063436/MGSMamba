# MGSMamba

MGSMamba is a point-cloud learning framework for 3D object classification and
part segmentation. It extends the Mamba3D-style local-to-global pipeline with
geometry-aware grouped embedding, cross-group feature learning, and shifted
bidirectional state-space modeling.

## Main Features

- MGSMamba classification on ModelNet40 and ScanObjectNN.
- MGSMamba part segmentation on ShapeNetPart.
- PointMAE-style pretraining on ShapeNet-55.
- Voting evaluation for classification benchmarks.
- Multi-seed training scripts for mean and standard-deviation reporting.
- Robustness evaluation under point dropout, partial occlusion, jittering,
  scaling, and sparse-density sampling.
- Ablation configurations for geometric descriptors, GANorm, RFEP, positional
  token, group settings, and shift-offset sensitivity.
- Mamba3D baseline configurations for controlled comparison.

## Repository Layout

```text
MGSMamba-master/
  cfgs/                         Configuration files
  cfgs/dataset_configs/          Dataset-specific paths and split settings
  datasets/                      ModelNet40, ScanObjectNN, ShapeNet-55, ShapeNetPart loaders
  extensions/                    Chamfer distance and EMD CUDA extensions
  models/
    MGSMamba.py                  MGSMamba model implementation
    Mamba3D.py                   Mamba3D baseline model
    bimamba_ssm/                 Bidirectional Mamba/SSM operators
  script/                        Training, evaluation, ablation, and robustness scripts
  tools/                         Runners and evaluation utilities
  utils/                         Config, logging, checkpoint, and distributed helpers
  main.py                        Entry point
  DATASET.md                     Dataset preparation guide
  requirements.txt               Python dependencies
  mamba3d.yaml                   Conda environment reference
```

## Environment

The code was developed for Linux with CUDA GPUs. The recommended environment is:

- Python 3.8
- PyTorch 1.13.1 or 2.0.0
- CUDA 11.7 or 11.8
- NVIDIA RTX 4090 or another CUDA-capable GPU

Create the environment:

```bash
conda create -n mgsmamba python=3.8 -y
conda activate mgsmamba
pip install -r requirements.txt
```

Install CUDA extensions used by pretraining:

```bash
cd extensions/chamfer_dist
python setup.py install --user
cd ../..

cd extensions/emd
python setup.py install --user
cd ../..
```

Install PointNet++ operators:

```bash
pip install "git+https://github.com/erikwijmans/Pointnet2_PyTorch.git#egg=pointnet2_ops&subdirectory=pointnet2_ops_lib"
```

Install Mamba dependencies:

```bash
pip install causal-conv1d==1.1.1
pip install mamba-ssm==1.1.1
```

Optional GPU KNN acceleration:

```bash
pip install --upgrade https://github.com/unlimblue/KNN_CUDA/releases/download/0.2/KNN_CUDA-0.2-py3-none-any.whl
```

MGSMamba includes a pure-PyTorch KNN fallback, so the model can still run when
`knn_cuda` or `torch_cluster` is not installed, although training may be slower.

## Datasets

Prepare datasets under `data/` as described in `DATASET.md`.

Expected structure:

```text
data/
  ModelNet/
    modelnet40_normal_resampled/
      modelnet40_train_8192pts_fps.dat
      modelnet40_test_8192pts_fps.dat
  ScanObjectNN/
    main_split/
      training_objectdataset_augmentedrot_scale75.h5
      test_objectdataset_augmentedrot_scale75.h5
  ShapeNet55-34/
    ShapeNet-55/
  shapenetcore_partanno_segmentation_benchmark_v0_normal/
```

Datasets used by the experiments:

| Dataset | Task | Config |
|---|---|---|
| ModelNet40 | Object classification | `cfgs/dataset_configs/ModelNet40.yaml` |
| ScanObjectNN OBJ_BG | Object classification | `cfgs/dataset_configs/ScanObjectNN_objectbg.yaml` |
| ScanObjectNN OBJ_ONLY | Object classification | `cfgs/dataset_configs/ScanObjectNN_objectonly.yaml` |
| ScanObjectNN PB_T50_RS | Object classification | `cfgs/dataset_configs/ScanObjectNN_hardest.yaml` |
| ShapeNet-55 | Self-supervised pretraining | `cfgs/dataset_configs/ShapeNet-55.yaml` |
| ShapeNetPart | Part segmentation | `cfgs/seg_mgsmamba_shapenetpart.yaml` |

## Quick Sanity Check

Run a model import and construction check:

```bash
python - <<'PY'
from easydict import EasyDict as edict
from models.MGSMamba import MGSMamba

cfg = edict({
    "NAME": "MGSMamba",
    "trans_dim": 384,
    "depth": 12,
    "drop_path_rate": 0.2,
    "cls_dim": 40,
    "num_group": 128,
    "group_size": 32,
    "encoder_dims": 384,
})
model = MGSMamba(cfg)
print("MGSMamba parameters:", sum(p.numel() for p in model.parameters()))
PY
```

Run a short overfit/debug check:

```bash
python tools/debug_overfit_batch.py \
  --config cfgs/debug_mgsmamba_modelnet_stable.yaml \
  --steps 300 \
  --lr 0.001 \
  --no_aug
```

## Training and Evaluation

All commands are run from the repository root.

### ModelNet40 Classification

Train MGSMamba from scratch:

```bash
bash script/run_mgsmamba_modelnet.sh
```

Equivalent direct command:

```bash
python main.py \
  --config cfgs/finetune_mgsmamba_modelnet.yaml \
  --exp_name mgsmamba_modelnet \
  --scratch_model \
  --seed 0
```

Evaluate a checkpoint:

```bash
python main.py \
  --config cfgs/finetune_mgsmamba_modelnet.yaml \
  --exp_name mgsmamba_modelnet_eval \
  --test \
  --ckpts experiments/mgsmamba_modelnet/cfgs/finetune_mgsmamba_modelnet/ckpt-best.pth
```

Voting evaluation:

```bash
bash script/run_vote.sh \
  cfgs/finetune_mgsmamba_modelnet.yaml \
  experiments/mgsmamba_modelnet/cfgs/finetune_mgsmamba_modelnet/ckpt-best.pth \
  10
```

### ScanObjectNN Classification

```bash
bash script/run_mgsmamba_scan_objbg.sh
bash script/run_mgsmamba_scan_objonly.sh
bash script/run_mgsmamba_scan_hardest.sh
```

### Multi-Seed Training

Run three independent seeds for mean and standard deviation:

```bash
bash script/run_mgsmamba_multiseed.sh modelnet
bash script/run_mgsmamba_multiseed.sh scan_objbg
bash script/run_mgsmamba_multiseed.sh scan_objonly
bash script/run_mgsmamba_multiseed.sh scan_hardest
```

### Ablation Studies

Run the ablation batch script:

```bash
bash script/run_ablation.sh
```

Important ablation configs include:

```text
cfgs/ablation_geom_normal.yaml
cfgs/ablation_geom_density.yaml
cfgs/ablation_geom_none.yaml
cfgs/ablation_norm_layernorm.yaml
cfgs/ablation_pool_max.yaml
cfgs/ablation_pool_maxmean.yaml
cfgs/ablation_no_postoken.yaml
cfgs/ablation_shift0.yaml
cfgs/ablation_shift2.yaml
cfgs/ablation_shift4.yaml
cfgs/ablation_group16.yaml
cfgs/ablation_group64.yaml
cfgs/ablation_k4.yaml
cfgs/ablation_k16.yaml
```

### Robustness Evaluation

```bash
python tools/robustness_eval.py \
  --config cfgs/finetune_mgsmamba_modelnet.yaml \
  --ckpt experiments/mgsmamba_modelnet/cfgs/finetune_mgsmamba_modelnet/ckpt-best.pth \
  --results_dir robustness_results
```

The robustness script evaluates selected perturbations, including point
dropout, partial occlusion, coordinate jittering, random scaling, and
sparse-density sampling.

### Pretraining on ShapeNet-55

```bash
bash script/run_mgsmamba_pretrain.sh
```

Finetune from a pretrained checkpoint:

```bash
bash script/run_mgsmamba_pretrain_finetune.sh
```

### ShapeNetPart Part Segmentation

```bash
bash script/run_mgsmamba_seg.sh
```

### Mamba3D Baseline

Train and evaluate the Mamba3D baseline with matching data settings:

```bash
python main.py \
  --config cfgs/finetune_modelnet.yaml \
  --exp_name mamba3d_modelnet \
  --scratch_model \
  --seed 0
```

## Reported Results

### ModelNet40

| Method | Setting | Accuracy (%) |
|---|---|---:|
| MGSMamba | no voting | 93.96 +/- 0.19 |
| MGSMamba | voting | 94.23 +/- 0.16 |
| MGSMamba | pretraining + voting | 95.25 +/- 0.17 |

### ScanObjectNN

| Method | OBJ_BG (%) | OBJ_ONLY (%) | PB_T50_RS (%) |
|---|---:|---:|---:|
| MGSMamba, no voting | 93.89 +/- 0.15 | 91.76 +/- 0.25 | 91.80 +/- 0.21 |
| MGSMamba, voting | 94.39 +/- 0.18 | 92.12 +/- 0.31 | 92.68 +/- 0.25 |
| MGSMamba, pretraining + voting | 95.31 +/- 0.13 | 92.89 +/- 0.29 | 93.42 +/- 0.29 |

### ShapeNetPart

| Method | mIoU_C (%) | mIoU_I (%) |
|---|---:|---:|
| MGSMamba | 83.9 | 85.8 |
| MGSMamba, pretraining + voting | 84.3 | 86.2 |

### Efficiency on ModelNet40

Both models use 1024 input points, batch size 32, training from scratch for
300 epochs, and non-voting evaluation.

| Model | Accuracy (%) | Params | Latency | GPU Memory | Throughput | Training cost |
|---|---:|---:|---:|---:|---:|---:|
| Mamba3D | 93.40 | 16.93M | 1.10 ms | 0.97 GB | 909 samples/s | ~3.3 h |
| MGSMamba | 93.96 +/- 0.19 | 17.0M | 1.96 ms | 1.02 GB | 511 samples/s | ~4.1 h |

### Shift-Offset Sensitivity on ScanObjectNN OBJ_BG

| Shift offset s | Accuracy (%) |
|---:|---:|
| 0 | 93.23 |
| 1, default | 93.96 |
| 2 | 93.76 |
| 4 | 93.48 |

## Output Structure

Training outputs are written under:

```text
experiments/<exp_name>/cfgs/<config_name>/
  ckpt-best.pth
  ckpt-last.pth
  log.txt
```

Evaluation and robustness outputs are written to the directory specified by the
corresponding command arguments.

## Citation

If you use this repository, please cite:

```bibtex
@article{mgsmamba2025,
  title   = {MGSMamba: Hierarchical Grouped Learning with Shifted Bidirectional State-Space Models for Point Cloud Classification and Segmentation},
  author  = {Yu, Yang and Zhang, Zengyi and Zeng, Qiang and Hu, Qijun and Zhang, Xingpeng and He, Leping and Cai, Qijie and Bai, Yu},
  journal = {The Visual Computer},
  year    = {2025}
}
```

## License

This repository is released under the MIT License. See `LICENSE` for details.

## Acknowledgements

This implementation builds on ideas and infrastructure from Mamba, Mamba3D,
Point-MAE, Point-BERT, and related point-cloud learning repositories.
