# Release Notes

## v1.0.0

Initial MGSMamba release for point-cloud classification and part segmentation.

### Included components

- MGSMamba model implementation:
  - Group-wise Embedding Module (GEM)
  - Cross-Group Feature Learning Module (CGLM)
  - Grouped Affine Normalization (GANorm)
  - Rotation-Field-Enhanced Pooling (RFEP)
  - Shifted Bidirectional State-Space Module (Shifted Bi-SSM)
- Mamba3D baseline implementation for controlled comparison.
- Dataset loaders for ModelNet40, ScanObjectNN, ShapeNet-55, and ShapeNetPart.
- Training and evaluation runners.
- Voting evaluation.
- Multi-seed training scripts.
- Robustness evaluation script.
- Ablation configurations for geometry descriptors, feature operations,
  group settings, and shift offsets.
- PointMAE-style pretraining pipeline.
- ShapeNetPart part-segmentation pipeline.

### Main reported results

ModelNet40:

| Setting | Accuracy (%) |
|---|---:|
| MGSMamba, no voting | 93.96 +/- 0.19 |
| MGSMamba, voting | 94.23 +/- 0.16 |
| MGSMamba, pretraining + voting | 95.25 +/- 0.17 |

ScanObjectNN:

| Setting | OBJ_BG (%) | OBJ_ONLY (%) | PB_T50_RS (%) |
|---|---:|---:|---:|
| MGSMamba, no voting | 93.89 +/- 0.15 | 91.76 +/- 0.25 | 91.80 +/- 0.21 |
| MGSMamba, voting | 94.39 +/- 0.18 | 92.12 +/- 0.31 | 92.68 +/- 0.25 |
| MGSMamba, pretraining + voting | 95.31 +/- 0.13 | 92.89 +/- 0.29 | 93.42 +/- 0.29 |

ShapeNetPart:

| Setting | mIoU_C (%) | mIoU_I (%) |
|---|---:|---:|
| MGSMamba | 83.9 | 85.8 |
| MGSMamba, pretraining + voting | 84.3 | 86.2 |

Efficiency on ModelNet40, 1024 points, batch size 32:

| Model | Params | Latency | GPU memory | Throughput | Training cost |
|---|---:|---:|---:|---:|---:|
| Mamba3D | 16.93M | 1.10 ms | 0.97 GB | 909 samples/s | ~3.3 h |
| MGSMamba | 17.0M | 1.96 ms | 1.02 GB | 511 samples/s | ~4.1 h |

### License

MIT License.
