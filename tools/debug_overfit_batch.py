import argparse
import os
import sys

import numpy as np
import torch
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import data_transforms
from pointnet2_ops import pointnet2_utils
from tools import builder
from utils.config import cfg_from_yaml_file
from utils import misc


def parse_args():
    parser = argparse.ArgumentParser("single-batch overfit debug")
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no_aug", action="store_true")
    return parser.parse_args()


def sample_points(points, npoints):
    if npoints == 1024:
        point_all = 1200
    elif npoints == 2048:
        point_all = 2400
    elif npoints == 4096:
        point_all = 4800
    elif npoints == 8192:
        point_all = 8192
    else:
        raise NotImplementedError(f"Unsupported npoints={npoints}")

    if points.size(1) < point_all:
        point_all = points.size(1)
    fps_idx = pointnet2_utils.furthest_point_sample(points, point_all)
    fps_idx = fps_idx[:, np.random.choice(point_all, npoints, False)]
    return pointnet2_utils.gather_operation(
        points.transpose(1, 2).contiguous(), fps_idx
    ).transpose(1, 2).contiguous()


def main():
    args = parse_args()
    misc.set_random_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    config = cfg_from_yaml_file(args.config)
    config.dataset.train.others.bs = config.total_bs

    class DummyArgs:
        distributed = False
        num_workers = 0

    _, loader = builder.dataset_builder(DummyArgs(), config.dataset.train)
    _, _, data = next(iter(loader))
    points = data[0].to(args.device)
    labels = data[1].to(args.device)
    points = sample_points(points, config.npoints)
    fixed_points = points.clone()
    fixed_labels = labels.clone()

    model = builder.model_builder(config.model).to(args.device)
    if hasattr(model, "_init_weights"):
        model.apply(model._init_weights)
        print("Initialized model weights")
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    aug = transforms.Compose([data_transforms.PointcloudScaleAndTranslate()])

    print(f"Config: {args.config}")
    print(f"Batch: points={tuple(fixed_points.shape)}, labels={tuple(fixed_labels.shape)}")
    print(f"Unique labels in batch: {sorted(fixed_labels.unique().detach().cpu().tolist())}")

    for step in range(args.steps + 1):
        points_step = fixed_points.clone()
        if not args.no_aug:
            points_step = aug(points_step)

        optimizer.zero_grad(set_to_none=True)
        logits = model(points_step)
        loss, acc = model.get_loss_acc(logits, fixed_labels)

        if not torch.isfinite(loss) or not torch.isfinite(logits).all():
            print(f"step={step} non-finite detected: loss={loss.item()}")
            print(
                f"logits finite={torch.isfinite(logits).all().item()} "
                f"min={torch.nan_to_num(logits).min().item():.4f} "
                f"max={torch.nan_to_num(logits).max().item():.4f}"
            )
            break

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()

        if step % 10 == 0 or acc.item() >= 99.0:
            print(
                f"step={step:04d} loss={loss.item():.4f} "
                f"acc={acc.item():.2f}% grad_norm={float(grad_norm):.4f}"
            )
        if acc.item() >= 99.0:
            print("Single batch overfit succeeded.")
            break


if __name__ == "__main__":
    main()
