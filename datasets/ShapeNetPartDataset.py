import os
import torch
import numpy as np
import torch.utils.data as data
from .build import DATASETS
from utils.logger import *

@DATASETS.register_module()
class ShapeNetPart(data.Dataset):
    """ShapeNetPart dataset for semantic segmentation.

    Each .txt file contains per-point data: x y z nx ny nz part_label
    The dataset has 16 categories and 50 part labels.
    """
    def __init__(self, config):
        self.root = config.DATA_PATH
        self.subset = config.subset  # 'train' or 'val' or 'test'
        self.npoints = config.N_POINTS

        # Load category mapping
        self.catfile = os.path.join(self.root, 'synsetoffset2category.txt')
        self.cat = {}
        self.cat_labels = {}

        with open(self.catfile, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                name, offset = line.split()
                self.cat[name] = offset
                self.cat_labels[name] = len(self.cat_labels)  # 0-15

        # Map offset to category label
        self.offset2cat = {v: k for k, v in self.cat.items()}

        # Load file list from train/test split
        split_dir = os.path.join(self.root, 'train_test_split')
        if self.subset == 'train':
            split_file = os.path.join(split_dir, 'shuffled_train_file_list.json')
        elif self.subset == 'val':
            split_file = os.path.join(split_dir, 'shuffled_val_file_list.json')
        elif self.subset == 'test':
            split_file = os.path.join(split_dir, 'shuffled_test_file_list.json')
        else:
            raise ValueError(f'Unknown subset: {self.subset}')

        import json
        with open(split_file, 'r') as f:
            file_list = json.load(f)

        self.file_list = []
        for file_path in file_list:
            # file_path format: 'shapenetcore_partanno_segmentation_benchmark_v0_normal/02691156/1a04e3eab45ca15dd86060f189eb133'
            parts = file_path.split('/')
            offset = parts[-2]
            model_id = parts[-1]
            full_path = os.path.join(self.root, offset, model_id + '.txt')
            if os.path.exists(full_path):
                self.file_list.append({
                    'offset': offset,
                    'model_id': model_id,
                    'file_path': full_path,
                    'category_label': self.cat_labels.get(self.offset2cat.get(offset, ''), 0),
                })

        print_log(f'[DATASET] ShapeNetPart {self.subset}: {len(self.file_list)} instances loaded', logger='ShapeNetPart')

    def pc_norm(self, pc):
        """Normalize point cloud to unit sphere."""
        centroid = np.mean(pc, axis=0)
        pc = pc - centroid
        m = np.max(np.sqrt(np.sum(pc ** 2, axis=1)))
        pc = pc / m
        return pc

    def __getitem__(self, idx):
        sample = self.file_list[idx]

        # Load .txt file: x y z nx ny nz part_label
        data = np.loadtxt(sample['file_path']).astype(np.float32)
        points = data[:, :3]       # (N, 3)
        normals = data[:, 3:6]     # (N, 3)
        labels = data[:, 6].astype(np.int64)  # (N,)

        if self.subset == 'train':
            choice = np.random.choice(points.shape[0], self.npoints, replace=True)
        else:
            # Use furthest point sampling for deterministic evaluation
            choice = self._fps_choice(points, self.npoints)

        points = points[choice]
        normals = normals[choice]
        labels = labels[choice]

        # Normalize
        points = self.pc_norm(points)

        points = torch.from_numpy(points).float()
        normals = torch.from_numpy(normals).float()
        labels = torch.from_numpy(labels).long()

        # Return format: (category_label, model_id, (points, labels, normals))
        return str(sample['category_label']), sample['model_id'], (points, labels, normals)

    def _fps_choice(self, points, npoints):
        """Furthest point sampling for deterministic point selection."""
        N = points.shape[0]
        if N <= npoints:
            # If fewer points than needed, pad with random repeats
            choice = np.random.choice(N, npoints, replace=True)
            return choice

        # Simple FPS
        import torch
        pts_tensor = torch.from_numpy(points).float().unsqueeze(0)  # (1, N, 3)
        fps_idx = misc.fps(pts_tensor, npoints)  # uses pointnet2_ops
        return fps_idx[0].numpy()

    def __len__(self):
        return len(self.file_list)
