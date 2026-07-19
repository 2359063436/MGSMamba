#!/usr/bin/env python3
"""
MGSMamba: Systematic Robustness Evaluation

Evaluates a trained MGSMamba checkpoint under various corruptions:
  - Random rotation (z-axis and full 3D)
  - Jittering (Gaussian noise)
  - Scaling
  - Point dropout
  - Density variation
  - Partial occlusion
  - Random point permutation

Usage:
  python tools/robustness_eval.py \
      --config cfgs/finetune_mgsmamba_modelnet.yaml \
      --ckpt experiments/mgsmamba_modelnet40_scratch/cfgs/mgsmamba_modelnet40_scratch/ckpt-best.pth \
      --results_dir robustness_results
"""
import argparse
import os
import sys
import time
import json
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from easydict import EasyDict

# Add project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Must import model modules to register them
import models.MGSMamba
import models.Mamba3D

from utils import misc, config as cfg_utils
from utils.logger import get_logger, print_log
from datasets import data_transforms
from datasets.build import build_dataset_from_cfg
from models.build_fn import build_model_from_cfg
from pointnet2_ops import pointnet2_utils


def parse_args():
    parser = argparse.ArgumentParser('MGSMamba Robustness Evaluation')
    parser.add_argument('--config', required=True, help='config file path')
    parser.add_argument('--ckpt', required=True, help='checkpoint path')
    parser.add_argument('--results_dir', default='robustness_results', help='output directory')
    parser.add_argument('--device', default='cuda:0', help='device')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--batch_size', type=int, default=32)
    return parser.parse_args()


class RobustnessTester:
    """Systematic robustness evaluation under various corruptions."""

    def __init__(self, model, test_loader, device, results_dir, config):
        self.model = model
        self.test_loader = test_loader
        self.device = device
        self.results_dir = results_dir
        self.config = config
        os.makedirs(results_dir, exist_ok=True)

    @torch.no_grad()
    def evaluate(self, transform_fn=None, desc=''):
        """Evaluate under an optional input transformation."""
        self.model.eval()
        preds, labels = [], []
        npoints = self.config.npoints

        for _, (_, _, data) in enumerate(self.test_loader):
            points = data[0].to(self.device)
            label = data[1].to(self.device)

            # FPS to target number of points
            if points.size(1) > npoints:
                points = misc.fps(points, npoints)
            
            # Apply corruption transform
            if transform_fn is not None:
                points = transform_fn(points)

            logits = self.model(points)
            pred = logits.argmax(-1).view(-1)
            preds.append(pred.cpu())
            labels.append(label.cpu())

        preds = torch.cat(preds)
        labels = torch.cat(labels)
        acc = (preds == labels).sum().item() / labels.size(0) * 100.0
        return acc

    # ---- Corruption transforms ----

    def rotate_z(self, points, angle_deg=45):
        """Rotate around Z-axis by given angle (degrees)."""
        angle = np.radians(angle_deg)
        cosval, sinval = np.cos(angle), np.sin(angle)
        R = torch.tensor([[cosval, -sinval, 0],
                          [sinval, cosval, 0],
                          [0, 0, 1]], dtype=torch.float32, device=points.device)
        return points @ R.T

    def rotate_3d(self, points):
        """Random 3D rotation."""
        B, N, _ = points.shape
        # Random rotation matrix
        angles = torch.rand(B, 3, device=points.device) * 2 * np.pi
        cos_a, sin_a = torch.cos(angles), torch.sin(angles)
        
        Rx = torch.eye(3, device=points.device).unsqueeze(0).repeat(B, 1, 1)
        Rx[:, 1, 1] = cos_a[:, 0]
        Rx[:, 1, 2] = -sin_a[:, 0]
        Rx[:, 2, 1] = sin_a[:, 0]
        Rx[:, 2, 2] = cos_a[:, 0]
        
        Ry = torch.eye(3, device=points.device).unsqueeze(0).repeat(B, 1, 1)
        Ry[:, 0, 0] = cos_a[:, 1]
        Ry[:, 0, 2] = sin_a[:, 1]
        Ry[:, 2, 0] = -sin_a[:, 1]
        Ry[:, 2, 2] = cos_a[:, 1]
        
        Rz = torch.eye(3, device=points.device).unsqueeze(0).repeat(B, 1, 1)
        Rz[:, 0, 0] = cos_a[:, 2]
        Rz[:, 0, 1] = -sin_a[:, 2]
        Rz[:, 1, 0] = sin_a[:, 2]
        Rz[:, 1, 1] = cos_a[:, 2]
        
        R = Rz @ Ry @ Rx
        return torch.bmm(points, R.transpose(1, 2))

    def jitter(self, points, std=0.01, clip=0.05):
        """Add Gaussian jitter to points."""
        noise = torch.randn_like(points[:, :, :3]) * std
        noise = noise.clamp(-clip, clip)
        points[:, :, :3] = points[:, :, :3] + noise
        return points

    def scale(self, points, scale_range=(0.8, 1.2)):
        """Random scaling."""
        B = points.shape[0]
        scales = torch.rand(B, 1, 1, device=points.device) * (scale_range[1] - scale_range[0]) + scale_range[0]
        return points * scales

    def point_dropout(self, points, dropout_ratio=0.25):
        """Random point dropout (replace first point)."""
        B, N, C = points.shape
        mask = torch.rand(B, N, device=points.device) > dropout_ratio
        # Ensure at least 1 point per sample
        mask[:, 0] = True
        out = points.clone()
        first_point = points[:, 0:1, :]
        for b in range(B):
            drop_idx = (~mask[b]).nonzero(as_tuple=True)[0]
            if len(drop_idx) > 0:
                out[b, drop_idx] = first_point[b]
        return out

    def density_variation(self, points, keep_ratio=0.5):
        """Simulate density variation by FPS subsampling."""
        B, N, C = points.shape
        n_keep = max(int(N * keep_ratio), 64)
        out = []
        for b in range(B):
            sampled = misc.fps(points[b:b+1], n_keep)
            # Pad or interpolate back to original size
            if n_keep < N:
                # Nearest-neighbor upsampling
                idx = torch.arange(N, device=points.device) % n_keep
                sampled = sampled[0, idx]
            out.append(sampled.unsqueeze(0))
        return torch.cat(out, dim=0)

    def partial_occlusion(self, points, occlude_ratio=0.3):
        """Remove a contiguous block of points (simulates occlusion)."""
        B, N, C = points.shape
        occlude_n = int(N * occlude_ratio)
        out = points.clone()
        for b in range(B):
            start = np.random.randint(0, N - occlude_n)
            out[b, start:start+occlude_n] = points[b, 0:1]  # replace with first point
        return out

    def permutation(self, points):
        """Random point permutation (should not affect MGSMamba)."""
        B, N, C = points.shape
        idx = torch.rand(B, N, device=points.device).argsort(dim=1)
        return torch.gather(points, 1, idx.unsqueeze(-1).expand(-1, -1, C))

    def run_all(self):
        """Run all robustness tests."""
        results = {}

        print("=" * 60)
        print("MGSMamba Robustness Evaluation")
        print("=" * 60)

        # 1. Clean (baseline)
        acc = self.evaluate(desc='Clean')
        results['clean'] = acc
        print(f"  Clean accuracy: {acc:.4f}%")

        # 2. Random point permutation
        acc = self.evaluate(transform_fn=self.permutation, desc='Permutation')
        results['permutation'] = acc
        print(f"  Permutation:    {acc:.4f}%")

        # 3. Rotation Z-axis
        for angle in [15, 30, 45, 60, 90]:
            fn = lambda p, a=angle: self.rotate_z(p, a)
            acc = self.evaluate(transform_fn=fn, desc=f'RotZ({angle}°)')
            results[f'rot_z_{angle}'] = acc
            print(f"  RotZ({angle}°):   {acc:.4f}%")

        # 4. Random 3D rotation
        acc = self.evaluate(transform_fn=self.rotate_3d, desc='Rot3D')
        results['rot_3d'] = acc
        print(f"  Rot3D:           {acc:.4f}%")

        # 5. Jittering
        for std in [0.001, 0.005, 0.01, 0.02]:
            fn = lambda p, s=std, c=5*std: self.jitter(p, s, c)
            acc = self.evaluate(transform_fn=fn, desc=f'Jitter(std={std})')
            results[f'jitter_{std}'] = acc
            print(f"  Jitter(std={std}): {acc:.4f}%")

        # 6. Scaling
        for low, high in [(0.8, 1.2), (0.7, 1.3), (0.5, 1.5)]:
            fn = lambda p, r=(low, high): self.scale(p, r)
            acc = self.evaluate(transform_fn=fn, desc=f'Scale([{low},{high}])')
            results[f'scale_{low}_{high}'] = acc
            print(f"  Scale([{low},{high}]): {acc:.4f}%")

        # 7. Point dropout
        for ratio in [0.125, 0.25, 0.375, 0.5]:
            fn = lambda p, r=ratio: self.point_dropout(p, r)
            acc = self.evaluate(transform_fn=fn, desc=f'Dropout({ratio})')
            results[f'dropout_{ratio}'] = acc
            print(f"  Dropout({ratio}):   {acc:.4f}%")

        # 8. Density variation
        for ratio in [0.75, 0.5, 0.25]:
            fn = lambda p, r=ratio: self.density_variation(p, r)
            acc = self.evaluate(transform_fn=fn, desc=f'Density({ratio})')
            results[f'density_{ratio}'] = acc
            print(f"  Density({ratio}):   {acc:.4f}%")

        # 9. Partial occlusion
        for ratio in [0.1, 0.2, 0.3, 0.4]:
            fn = lambda p, r=ratio: self.partial_occlusion(p, r)
            acc = self.evaluate(transform_fn=fn, desc=f'Occlusion({ratio})')
            results[f'occlusion_{ratio}'] = acc
            print(f"  Occlusion({ratio}): {acc:.4f}%")

        # Save results
        results_path = os.path.join(self.results_dir, 'robustness_results.json')
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {results_path}")
        print("=" * 60)

        return results


def main():
    args = parse_args()

    # Load config
    config = cfg_utils.cfg_from_yaml_file(args.config)
    
    # Override batch size
    config.total_bs = args.batch_size
    config.dataset.test.others.bs = args.batch_size

    # Build test dataset directly
    dataset = build_dataset_from_cfg(config.dataset.test._base_, config.dataset.test.others)
    test_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.dataset.test.others.bs,
        shuffle=False,
        num_workers=int(args.num_workers),
        drop_last=False,
        worker_init_fn=misc.worker_init_fn,
    )

    # Build model from config
    model = build_model_from_cfg(config.model)
    
    # Load checkpoint
    ckpt = torch.load(args.ckpt, map_location='cpu')
    state_dict = ckpt.get('base_model', ckpt.get('model', ckpt))
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=False)
    model.to(args.device)
    model.eval()

    # Run robustness tests
    tester = RobustnessTester(model, test_loader, args.device, args.results_dir, config)
    results = tester.run_all()


if __name__ == '__main__':
    main()
