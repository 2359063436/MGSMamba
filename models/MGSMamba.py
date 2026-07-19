"""
MGSMamba: Hierarchical Grouped Learning and Shifted Bidirectional State Space Modeling
for Robust 3D Point Cloud Classification

Implements three core modules from the paper:
  1. GEM  - Group-wise Embedding Module (Sec 3.2)
  2. CGLM - Cross-Group Feature Learning Module with GANorm + RFEP (Sec 3.3)
  3. Shifted Bi-SSM (Sec 3.4)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional

from .build_fn import MODELS
from utils import misc

# ---- KNN backends: torch_cluster > knn_cuda > pure-torch fallback ----
try:
    from torch_cluster import knn as tc_knn
    TORCH_CLUSTER_AVAILABLE = True
except ImportError:
    TORCH_CLUSTER_AVAILABLE = False

try:
    from knn_cuda import KNN as KNN_CUDA
    KNN_CUDA_AVAILABLE = True
except ImportError:
    KNN_CUDA_AVAILABLE = False


class _KNN_TorchCluster(nn.Module):
    """KNN via torch_cluster.knn (efficient CPU/GPU)."""
    def __init__(self, k, transpose_mode=True):
        super().__init__()
        self.k = k
        self.transpose_mode = transpose_mode

    def forward(self, x, y):
        # x: (B, N, C); y: (B, M, C) — torch_cluster expects (N, C) format
        # Ignore transpose_mode: always work with (B, N, C) layout,
        # which is what Group.forward passes.
        if self.transpose_mode:
            # If input is (B, C, N), revert to (B, N, C)
            if x.size(1) != x.size(2) and x.size(1) < x.size(2):
                # x is likely (B, C, N) with C << N, transpose
                x = x.transpose(1, 2).contiguous()
                y = y.transpose(1, 2).contiguous()
        B, N, C = x.shape
        _, M, _ = y.shape

        idx_list = []
        for b in range(B):
            # torch_cluster.knn(x_src, y_query, k) returns (row, col) tuple
            # row: query indices (M*k), col: neighbor indices into x_src (M*k)
            row, col = tc_knn(x[b], y[b], k=self.k)
            inds = col.view(M, self.k)  # (M, K)
            idx_list.append(inds)
        idx = torch.stack(idx_list, dim=0)  # (B, M, K)
        return None, idx


class _KNN_CUDA_Wrapper(nn.Module):
    """KNN via knn_cuda."""
    def __init__(self, k, transpose_mode=True):
        super().__init__()
        self.knn = KNN_CUDA(k=k, transpose_mode=transpose_mode)

    def forward(self, x, y):
        return self.knn(x, y)


class _KNN_PureTorch(nn.Module):
    """Pure-PyTorch KNN (no extra deps)."""
    def __init__(self, k, transpose_mode=True):
        super().__init__()
        self.k = k
        self.transpose_mode = transpose_mode

    def forward(self, x, y):
        # Always work in (B, N, C) layout
        if self.transpose_mode:
            if x.size(1) != x.size(2) and x.size(1) < x.size(2):
                x = x.transpose(1, 2).contiguous()
                y = y.transpose(1, 2).contiguous()
        B, N, _ = x.shape
        _, M, _ = y.shape
        x_sq = (x ** 2).sum(-1, keepdim=True)
        y_sq = (y ** 2).sum(-1, keepdim=True).transpose(1, 2)
        dist = x_sq + y_sq - 2.0 * torch.bmm(x, y.transpose(1, 2))
        # dist: (B, N, M). Top-k along N (source points) for each query point
        _, idx = dist.topk(self.k, dim=1, largest=False)  # (B, K, M)
        idx = idx.permute(0, 2, 1).contiguous()  # (B, M, K)
        return None, idx


def KNN(k, transpose_mode=True):
    """Factory: returns best available KNN implementation.
    Priority: torch_cluster > knn_cuda > pure-torch.
    """
    if TORCH_CLUSTER_AVAILABLE:
        return _KNN_TorchCluster(k=k, transpose_mode=transpose_mode)
    if KNN_CUDA_AVAILABLE:
        return _KNN_CUDA_Wrapper(k=k, transpose_mode=transpose_mode)
    return _KNN_PureTorch(k=k, transpose_mode=transpose_mode)

from .bimamba_ssm.modules.mamba_simple import Mamba
from .bimamba_ssm.ops.selective_scan_interface import mamba_inner_fn_no_out_proj

from timm.models.layers import DropPath, trunc_normal_
from einops import rearrange
import math

# ============================================================
# 1. GEM — Group-wise Embedding Module (Section 3.2)
# ============================================================

class NormalEstimator(nn.Module):
    """Estimate normal vectors via PCA (smallest eigenvector of covariance matrix).
    
    For each group, computes: C = (1/K) * Σ(p_i - p̄)(p_i - p̄)^T
    normal = argmin(v^T C v) = eigenvector of smallest eigenvalue.
    """
    def __init__(self):
        super().__init__()

    def forward(self, point_groups):
        """
        Args:
            point_groups: (B, G, K, 3)
        Returns:
            normals: (B, G, 3)
        """
        B, G, K, _ = point_groups.shape
        pts = point_groups.reshape(B * G, K, 3)           # (BG, K, 3)
        center = pts.mean(dim=1, keepdim=True)             # (BG, 1, 3)
        centered = pts - center                            # (BG, K, 3)
        # Covariance matrix: (BG, 3, 3)
        cov = (centered.transpose(1, 2) @ centered) / (K - 1 + 1e-8)
        # Eigen-decomposition (symmetric, so use eigh)
        eigvals, eigvecs = torch.linalg.eigh(cov)          # (BG, 3), (BG, 3, 3)
        # Smallest eigenvalue → first column (eigh returns ascending)
        normals = eigvecs[..., 0]                          # (BG, 3)
        # Normalize
        normals = F.normalize(normals, dim=-1)
        return normals.reshape(B, G, 3)


class DensityEstimator(nn.Module):
    """Compute point density as ρ = K / V, where V is the bounding-box volume."""
    def __init__(self):
        super().__init__()

    def forward(self, point_groups):
        """
        Args:
            point_groups: (B, G, K, 3)
        Returns:
            density: (B, G, 1)
        """
        mins = point_groups.min(dim=2)[0]                  # (B, G, 3)
        maxs = point_groups.max(dim=2)[0]                  # (B, G, 3)
        extents = (maxs - mins).clamp(min=1e-8)            # (B, G, 3)
        volume = extents.prod(dim=-1, keepdim=True)        # (B, G, 1)
        K = point_groups.size(2)
        density = K / volume
        return density


class GEM(nn.Module):
    """Group-wise Embedding Module.

    Takes grouped point clouds (B, G, K, 3), applies two conv+norm+pool stages,
    computes normal vectors and point density as geometric priors, and fuses
    everything with a learnable positional token.

    Supports ablation via:
        geom_descriptor: 'normal+density' (default), 'normal_only', 'density_only', 'none'
        use_pos_token: True (default), False
        density_encoding: 'log' (default, log-normalized scalar), 'fixed' (raw scalar)
    """
    def __init__(self, trans_dim: int, group_size: int,
                 geom_descriptor: str = 'normal+density',
                 use_pos_token: bool = True,
                 density_encoding: str = 'log'):
        super().__init__()
        self.geom_descriptor = geom_descriptor
        self.use_pos_token = use_pos_token
        self.density_encoding = density_encoding

        # Determine geometric descriptor dimension
        if geom_descriptor == 'normal+density':
            geom_dim = 4  # 3 (normal) + 1 (density)
        elif geom_descriptor == 'normal_only':
            geom_dim = 3
        elif geom_descriptor == 'density_only':
            geom_dim = 1
        elif geom_descriptor == 'none':
            geom_dim = 0
        else:
            raise ValueError(f"Unknown geom_descriptor: {geom_descriptor}")

        init_dim = trans_dim - geom_dim  # channels for f_init

        # Stage 1: Conv + BN + ReLU + Conv
        self.first_conv = nn.Sequential(
            nn.Conv1d(3, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1),
        )
        # Stage 2: Conv + BN + ReLU + Conv → output init_dim channels
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, init_dim, 1),
        )

        # Geometric estimators
        if geom_descriptor in ('normal+density', 'normal_only'):
            self.normal_estimator = NormalEstimator()
        if geom_descriptor in ('normal+density', 'density_only'):
            if density_encoding not in ('log', 'fixed'):
                raise ValueError(f"Unknown density_encoding: {density_encoding}")
            self.density_estimator = DensityEstimator()

        # Learnable positional token per group (t_pos)
        if use_pos_token:
            self.pos_token = nn.Parameter(torch.zeros(1, 1, trans_dim))
            nn.init.trunc_normal_(self.pos_token, std=0.02)

    def forward(self, point_groups):
        """
        Args:
            point_groups: (B, G, K, 3)
        Returns:
            fc: (B, G, trans_dim) — final group representation
        """
        B, G, K, _ = point_groups.shape

        # ---- f_init: two conv stages ----
        pts = point_groups.reshape(B * G, K, 3)            # (BG, K, 3)
        f = self.first_conv(pts.transpose(2, 1))           # (BG, 256, K)
        f_global = torch.max(f, dim=2, keepdim=True)[0]    # (BG, 256, 1)
        f = torch.cat([f_global.expand(-1, -1, K), f], dim=1)  # (BG, 512, K)
        f = self.second_conv(f)                            # (BG, init_dim, K)
        f_init = torch.max(f, dim=2, keepdim=False)[0]     # (BG, init_dim)
        f_init = f_init.reshape(B, G, -1)                  # (B, G, init_dim)

        # ---- f_g: geometric descriptor ----
        geom_parts = []
        if self.geom_descriptor in ('normal+density', 'normal_only'):
            geom_parts.append(self.normal_estimator(point_groups))  # (B, G, 3)
        if self.geom_descriptor in ('normal+density', 'density_only'):
            density = self.density_estimator(point_groups)  # (B, G, 1)
            if self.density_encoding == 'log':
                density = torch.log1p(density)
                density = (density - density.mean(dim=1, keepdim=True)) / (
                    density.std(dim=1, keepdim=True) + 1e-5
                )
            geom_parts.append(density)
        
        if geom_parts:
            f_g = torch.cat(geom_parts, dim=-1)            # (B, G, geom_dim)
            fc = torch.cat([f_init, f_g], dim=-1)          # (B, G, trans_dim)
        else:
            fc = f_init                                    # (B, G, trans_dim)

        # ---- Add learnable positional token ----
        if self.use_pos_token:
            t_pos = self.pos_token.expand(B, G, -1)        # (B, G, trans_dim)
            fc = fc + t_pos

        return fc


# ============================================================
# 2. CGLM — Cross-Group Feature Learning Module (Section 3.3)
# ============================================================

class GroupFeature(nn.Module):
    """FPS + KNN grouping for features (reused from Mamba3D with minor adaption)."""
    def __init__(self, group_size):
        super().__init__()
        self.group_size = group_size
        self.knn = KNN(k=self.group_size, transpose_mode=True)

    def forward(self, xyz, feat):
        """
        Args:
            xyz: (B, N, 3)
            feat: (B, N, C)
        Returns:
            neighborhood: (B, N, K, 3) — relative coordinates
            neighborhood_feat: (B, N, K, C)
        """
        B, N, _ = xyz.shape
        C = feat.shape[-1]
        center = xyz
        _, idx = self.knn(xyz, xyz)                       # (B, N, K)
        idx_base = torch.arange(0, B, device=xyz.device).view(-1, 1, 1) * N
        idx = idx + idx_base
        idx = idx.view(-1)
        neighborhood = xyz.reshape(B * N, -1)[idx, :].reshape(B, N, self.group_size, 3).contiguous()
        neighborhood_feat = feat.reshape(-1, C)[idx, :].reshape(B, N, self.group_size, C).contiguous()
        # Relative coordinates
        neighborhood = neighborhood - center.unsqueeze(2)
        return neighborhood, neighborhood_feat


class GANorm(nn.Module):
    """Grouped Affine Normalization (Section 3.3.1).

    Applies group-adaptive affine transformation after KNN-based normalization.
    α_group and β_group are per-group learnable parameters.
    """
    def __init__(self, out_dim: int, k_group_size: int, num_group: int):
        super().__init__()
        self.num_group = num_group
        self.group_feat = GroupFeature(k_group_size)
        # Group-adaptive affine parameters (per-group, per-channel)
        # Shape: (1, num_group, 1, out_dim) so they broadcast over batch and K
        self.alpha_group = nn.Parameter(torch.ones(1, num_group, 1, out_dim))
        self.beta_group = nn.Parameter(torch.zeros(1, num_group, 1, out_dim))

    def forward(self, lc_xyz, lc_x):
        """
        Args:
            lc_xyz: (B, G, 3) — center coordinates
            lc_x:   (B, G, C) — center features
        Returns:
            knn_x_w: (B, 2*C, G, K) — propagated features (pre-pooling)
                     where 2*C comes from [normalized_K_features || center_features]
        """
        # KNN grouping
        knn_xyz, knn_x = self.group_feat(lc_xyz, lc_x)    # (B, G, K, 3), (B, G, K, C)

        B, G, K, C = knn_x.shape

        # Normalize coordinates
        mean_xyz = lc_xyz.unsqueeze(-2)                    # (B, G, 1, 3)
        std_xyz = torch.std(knn_xyz - mean_xyz, dim=-2, keepdim=True)  # (B, G, 1, 3)
        knn_xyz_norm = (knn_xyz - mean_xyz) / (std_xyz + 1e-5)        # (B, G, K, 3)

        # Normalize features
        mean_x = lc_x.unsqueeze(-2)                        # (B, G, 1, C)
        std_x = torch.std(knn_x - mean_x, dim=-2, keepdim=True)       # (B, G, 1, C)
        knn_x_norm = (knn_x - mean_x) / (std_x + 1e-5)                # (B, G, K, C)

        # Concatenate normalized neighbor features with center features
        # F̃_K = [F̃_K || F_C]  via concatenation along channel dim
        center_expanded = lc_x.reshape(B, G, 1, -1).expand(-1, -1, K, -1)
        knn_x_cat = torch.cat([knn_x_norm, center_expanded], dim=-1)  # (B, G, K, 2*C)

        # Group-adaptive affine transformation
        # F_ck = F̃_K × α_group + β_group
        knn_x_affine = self.alpha_group * knn_x_cat + self.beta_group  # (B, G, K, 2*C)

        # Permute for pooling: (B, 2*C, G, K)
        knn_x_w = knn_x_affine.permute(0, 3, 1, 2)

        return knn_x_w


class RFEP(nn.Module):
    """Rotation Feature Enhanced Pooling (Section 3.3.2).

    Computes rotation field features via cross product of relative coordinate differences,
    then applies group-adaptive weighted exponential pooling.
    """
    def __init__(self, num_group: int):
        super().__init__()
        # Group-adaptive weight γ_group: (1, 1, num_group, 1) → broadcasts over (B, 2C, G, K)
        self.gamma_group = nn.Parameter(torch.ones(1, 1, num_group, 1))

    def forward(self, knn_x_w, knn_xyz):
        """
        Args:
            knn_x_w: (B, 2*C, G, K) — propagated features from GANorm
            knn_xyz: (B, G, K, 3)   — relative KNN coordinates
        Returns:
            lc_x: (B, 2*C, G) — aggregated features
        """
        B, C2, G, K = knn_x_w.shape

        # ---- Rotation field (Equation 5-6) ----
        # d_xyz = K_xyz - C_xyz  (already relative coordinates from GroupFeature)
        d_xyz = knn_xyz                                          # (B, G, K, 3)

        # Cross product: F_rot = d_xyz(i) × d_xyz(i+1)
        # Circular: pair each neighbor with its next neighbor
        d_curr = d_xyz                                            # (B, G, K, 3)
        d_next = torch.cat([d_xyz[..., 1:, :], d_xyz[..., :1, :]], dim=-2)  # (B, G, K, 3)
        F_rot = torch.cross(d_curr, d_next, dim=-1)              # (B, G, K, 3)
        # Sum rotation field across spatial dimensions → per-neighbor scalar
        F_rot = F_rot.norm(dim=-1, keepdim=True)                 # (B, G, K, 1)

        # ---- Group-adaptive weighting (Equation 7) ----
        # F_weighted = F_ck · exp(γ_group · F_rot)
        # Expand F_rot to (B, 1, G, K) for broadcasting over 2*C
        F_rot_exp = F_rot.permute(0, 3, 1, 2)                    # (B, 1, G, K)
        weight = torch.exp(torch.clamp(self.gamma_group * F_rot_exp, max=20))  # (B, 1, G, K)
        F_weighted = knn_x_w * weight                             # (B, 2*C, G, K)

        # ---- Weighted exponential pooling (Equation 8) ----
        # F̃_C = Σ(F_weighted · exp(F_weighted)) / Σ(exp(F_weighted))
        # Clamp to prevent exp overflow → NaN
        F_weighted_clamped = torch.clamp(F_weighted, min=-20, max=20)
        numerator = (F_weighted * torch.exp(F_weighted_clamped)).sum(dim=-1)   # (B, 2*C, G)
        denominator = torch.exp(F_weighted_clamped).sum(dim=-1) + 1e-8        # (B, 2*C, G)
        lc_x = numerator / denominator                                 # (B, 2*C, G)

        return lc_x


class CGLM(nn.Module):
    """Cross-Group Feature Learning Module (Section 3.3).

    Combines GANorm (propagation) + RFEP (aggregation) + shared MLP.
    
    Supports norm_type ablation:
      - 'ganorm': Group-Adaptive Affine Normalization (default, ours)
      - 'layernorm': Standard LayerNorm (replaces GANorm's affine)
      - 'batchnorm': Standard BatchNorm1d
      - 'none': No normalization in propagation branch
    """
    def __init__(self,
                 lga_out_dim: int,
                 k_group_size: int,
                 mlp_in_dim: int,
                 mlp_out_dim: int,
                 num_group: int,
                 act_layer=nn.SiLU,
                 norm_type: str = 'ganorm',
                 pool_type: str = 'rfep'):
        super().__init__()
        self.num_group = num_group
        self.lga_out_dim = lga_out_dim
        self.norm_type = norm_type
        self.pool_type = pool_type

        if norm_type == 'ganorm':
            # GANorm: feature propagation with group-adaptive affine
            self.ganorm = GANorm(lga_out_dim, k_group_size, num_group)
        else:
            # For alternative norms, use standard GroupFeature + norm
            self.group_feat = GroupFeature(k_group_size)
            if norm_type == 'layernorm':
                self.alt_norm = nn.LayerNorm(lga_out_dim)
            elif norm_type == 'batchnorm':
                self.alt_norm = nn.BatchNorm1d(lga_out_dim)
            elif norm_type == 'groupnorm':
                self.alt_norm = nn.GroupNorm(num_groups=8, num_channels=lga_out_dim)
            elif norm_type == 'none':
                self.alt_norm = nn.Identity()
            else:
                raise ValueError(f"Unknown norm_type: {norm_type}")
            # Standard (non-adaptive) affine still used
            self.alpha_alt = nn.Parameter(torch.ones(1, 1, 1, lga_out_dim))
            self.beta_alt = nn.Parameter(torch.zeros(1, 1, 1, lga_out_dim))

        # Pooling: RFEP (ours) / max / mean / max+mean / attention
        if pool_type == 'rfep':
            self.pool_fn = RFEP(num_group)
        elif pool_type == 'max':
            self.pool_fn = lambda x, _: x.max(-1)[0]
        elif pool_type == 'mean':
            self.pool_fn = lambda x, _: x.mean(-1)[0]
        elif pool_type == 'max_mean':
            self.pool_fn = lambda x, _: x.max(-1)[0] + x.mean(-1)[0]
        elif pool_type == 'attention':
            # Lightweight attention-based aggregation
            self.attn_proj = nn.Conv1d(mlp_in_dim, mlp_in_dim, 1)
            self.pool_fn = self._attention_pool
        else:
            raise ValueError(f"Unknown pool_type: {pool_type}")

        # Shared MLP (1×1 Conv) for dimension reduction
        self.share_mlp = nn.Conv1d(mlp_in_dim, mlp_out_dim, 1)

        # Pre-norm
        self.pre_norm = nn.LayerNorm(lga_out_dim)

        self.act = act_layer()

        # Internal GroupFeature for extracting KNN xyz (used in forward)
        self._gf_xyz = GroupFeature(k_group_size)

    def _attention_pool(self, knn_x_w, knn_xyz):
        """Lightweight attention-based pooling as RFEP alternative.
        
        Args:
            knn_x_w: (B, C2, G, K) — features
            knn_xyz: (B, G, K, 3) — coordinates (unused here)
        Returns:
            pooled: (B, C2, G)
        """
        C2 = knn_x_w.shape[1]
        # Apply attention projection
        attn_scores = self.attn_proj(knn_x_w.mean(dim=1, keepdim=True))  # (B, 1, G, K)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        pooled = (knn_x_w * attn_weights).sum(dim=-1)
        return pooled

    def forward(self, center, feat):
        """
        Args:
            center: (B, G, 3) — group center coordinates
            feat:   (B, G+1, C) — features with cls_token at position 0
        Returns:
            lc_x: (B, G+1, C) — updated features
        """
        B, G_plus_1, C = feat.shape
        G = G_plus_1 - 1
        cls_token = feat[:, 0:1, :]                             # (B, 1, C)
        feat_no_cls = feat[:, 1:, :]                            # (B, G, C)

        if self.norm_type == 'ganorm':
            # ---- GANorm: propagate ----
            knn_x_w = self.ganorm(center, feat_no_cls)              # (B, 2*C, G, K)
        else:
            # ---- Alternative norm: GroupFeature + norm + standard affine ----
            knn_xyz, knn_x = self.group_feat(center, feat_no_cls)   # (B, G, K, 3), (B, G, K, C)
            B_, G_, K_, C_ = knn_x.shape
            
            mean_x_all = feat_no_cls.reshape(B_, G_, 1, -1)
            std_x_all = torch.std(knn_x - mean_x_all, dim=-2, keepdim=True)
            knn_x_norm = (knn_x - mean_x_all) / (std_x_all + 1e-5)
            
            center_expanded = feat_no_cls.reshape(B_, G_, 1, -1).expand(-1, -1, K_, -1)
            knn_x_cat = torch.cat([knn_x_norm, center_expanded], dim=-1)  # (B, G, K, 2*C)
            
            # Standard affine (not group-adaptive)
            knn_x_affine = self.alpha_alt * knn_x_cat + self.beta_alt
            knn_x_w = knn_x_affine.permute(0, 3, 1, 2)  # (B, 2*C, G, K)
            # Use the same group_feat to get KNN xyz (reused below)

        # ---- Pool/Aggregate ----
        if self.norm_type == 'ganorm':
            knn_xyz, _ = self._gf_xyz(center, feat_no_cls)          # (B, G, K, 3)
        lc_x = self.pool_fn(knn_x_w, knn_xyz)                     # (B, 2*C, G)

        # ---- Pre-norm ----
        lc_x = self.pre_norm(lc_x.permute(0, 2, 1))            # (B, G, 2*C)
        lc_x = lc_x.permute(0, 2, 1)                            # (B, 2*C, G)

        # ---- Shared MLP ----
        lc_x = self.share_mlp(lc_x)                              # (B, C, G)
        lc_x = lc_x.permute(0, 2, 1)                             # (B, G, C)

        lc_x = self.act(lc_x)

        # Re-attach cls token
        lc_x = torch.cat((cls_token, lc_x), dim=1)              # (B, G+1, C)
        return lc_x


# ============================================================
# 3. Shifted Bi-SSM (Section 3.4)
# ============================================================

class ShiftedBiSSM(nn.Module):
    """Shifted Bidirectional State Space Module.

    Enhances the standard Bi-SSM by applying a channel-wise cyclic shift
    to the backward branch's input/output, breaking forward-backward symmetry.
    """
    def __init__(self,
                 d_model: int,
                 d_state: int = 16,
                 d_conv: int = 4,
                 expand: int = 2,
                 shift_offset: int = 1,
                 dt_rank: str = "auto",
                 **kwargs):
        super().__init__()

        self.d_model = d_model
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.shift_offset = shift_offset

        # Shared input projection
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # --- Forward branch (L+SSM) ---
        self.conv1d_f = nn.Conv1d(self.d_inner, self.d_inner,
                                   bias=True, kernel_size=d_conv,
                                   groups=self.d_inner, padding=d_conv - 1)
        self.x_proj_f = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj_f = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # --- Backward branch (C-SSM) with shifted input ---
        self.conv1d_b = nn.Conv1d(self.d_inner, self.d_inner,
                                   bias=True, kernel_size=d_conv,
                                   groups=self.d_inner, padding=d_conv - 1)
        self.x_proj_b = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj_b = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # A matrices
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        A_b = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).repeat(self.d_inner, 1)
        self.A_b_log = nn.Parameter(torch.log(A_b))

        # D parameters
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.D_b = nn.Parameter(torch.ones(self.d_inner))

        # Output projection
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        # Init dt bias
        self._init_dt_bias(self.dt_proj_f)
        self._init_dt_bias(self.dt_proj_b)

    def _init_dt_bias(self, dt_proj):
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        ).clamp(min=1e-4)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)

    def forward(self, hidden_states):
        """
        Args:
            hidden_states: (B, L, D)
        Returns:
            out: (B, L, D)
        """
        B, L, D = hidden_states.shape

        # Input projection → (B, D_inner*2, L)
        xz = self.in_proj(hidden_states).permute(0, 2, 1).contiguous()  # (B, 2*D_inner, L)

        # Split into x and z (no bias to add — in_proj is bias=False)

        A = -torch.exp(self.A_log.float())      # (D_inner, d_state)
        A_b = -torch.exp(self.A_b_log.float())

        # ---- Forward branch ----
        out_f = mamba_inner_fn_no_out_proj(
            xz, self.conv1d_f.weight, self.conv1d_f.bias,
            self.x_proj_f.weight, self.dt_proj_f.weight, A,
            None, None, self.D.float(),
            delta_bias=self.dt_proj_f.bias.float(), delta_softplus=True,
        )  # (B, D_inner, L)

        # ---- Backward branch with channel-wise shift (Shifted Bi-SSM) ----
        # Step 1: Flip sequence → F̃_CC⁻
        xz_b = xz.flip([-1])  # (B, D_inner*2, L) flipped along sequence dim

        # Step 2: Channel-wise cyclic shift → F̃_CC⁻'
        # Shift along channel dimension (dim=1 of xz_b)
        xz_b = torch.roll(xz_b, shifts=self.shift_offset, dims=1)

        # Step 3: Process through C-SSM
        out_b = mamba_inner_fn_no_out_proj(
            xz_b, self.conv1d_b.weight, self.conv1d_b.bias,
            self.x_proj_b.weight, self.dt_proj_b.weight, A_b,
            None, None, self.D_b.float(),
            delta_bias=self.dt_proj_b.bias.float(), delta_softplus=True,
        )  # (B, D_inner, L)

        # Step 4: Inverse channel-wise shift
        out_b = torch.roll(out_b, shifts=-self.shift_offset, dims=1)

        # Step 5: Flip back → F̂_C⁻
        out_b = out_b.flip([-1])

        # ---- Fusion ----
        # F_fusion = L+SSM(F̃_CL⁺) + F̂_C⁻
        out = out_f + out_b                                  # (B, D_inner, L)

        # Bi-SSM(F̃_C) = F̃_C + Linear(F_fusion)
        out = rearrange(out, "b d l -> b l d")
        out = self.out_proj(out)                              # (B, L, D)

        # Residual connection
        out = hidden_states + out

        return out


# ============================================================
# 4. MGSMamba Block — combines CGLM + Shifted Bi-SSM
# ============================================================

class MGSMambaBlock(nn.Module):
    """Single MGSMamba block: CGLM (local) → Shifted Bi-SSM (global)."""
    def __init__(self,
                 dim: int,
                 mlp_ratio: float = 4.,
                 drop_path: float = 0.,
                 act_layer=nn.SiLU,
                 norm_layer=nn.LayerNorm,
                 k_group_size: int = 8,
                 num_group: int = 128,
                 shift_offset: int = 1,
                 cglm_norm: str = 'ganorm',
                 pool_type: str = 'rfep'):
        super().__init__()

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        # CGLM: local cross-group feature learning
        self.norm1 = norm_layer(dim)
        self.cglm = CGLM(
            lga_out_dim=dim * 2,
            k_group_size=k_group_size,
            mlp_in_dim=dim * 2,
            mlp_out_dim=dim,
            num_group=num_group,
            act_layer=act_layer,
            norm_type=cglm_norm,
            pool_type=pool_type,
        )

        # Shifted Bi-SSM: global contextual modeling
        self.norm2 = norm_layer(dim)
        self.shifted_bissm = ShiftedBiSSM(d_model=dim, shift_offset=shift_offset)

    def forward(self, center, x):
        """
        Args:
            center: (B, G, 3)
            x:      (B, G+1, C)
        Returns:
            x:      (B, G+1, C)
        """
        # CGLM path: x + DropPath(CGLM(norm1(x)))
        x = x + self.drop_path(self.cglm(center, self.norm1(x)))

        # Shifted Bi-SSM path: x + DropPath(ShiftedBiSSM(norm2(x)))
        x = x + self.drop_path(self.shifted_bissm(self.norm2(x)))

        return x


# ============================================================
# 4a. BiSSMBlock — lightweight decoder block (no CGLM)
# ============================================================

class BiSSMBlock(nn.Module):
    """Lightweight block with only Shifted Bi-SSM (no CGLM).
    
    Used in the decoder for pretraining, as described in paper §4.2:
    'the decoder is simplified to consist solely of Mamba blocks
    without the cross-group feature learning module'.
    """
    def __init__(self,
                 dim: int,
                 drop_path: float = 0.,
                 norm_layer=nn.LayerNorm,
                 shift_offset: int = 1):
        super().__init__()
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm = norm_layer(dim)
        self.shifted_bissm = ShiftedBiSSM(d_model=dim, shift_offset=shift_offset)

    def forward(self, x):
        """
        Args:
            x: (B, L, C) — token sequence
        Returns:
            x: (B, L, C)
        """
        # x + DropPath(ShiftedBiSSM(norm(x)))
        # Note: center=None is unused here; ShiftedBiSSM only operates on tokens
        x = x + self.drop_path(self.shifted_bissm(self.norm(x)))
        return x


# ============================================================
# 5. MGSMamba Encoder — stack of MGSMambaBlocks
# ============================================================

class MGSMambaEncoder(nn.Module):
    def __init__(self,
                 embed_dim: int = 384,
                 depth: int = 12,
                 drop_path_rate: float = 0.,
                 num_group: int = 128,
                 k_group_size: int = 8,
                 shift_offset: int = 1,
                 cglm_norm: str = 'ganorm',
                 pool_type: str = 'rfep'):
        super().__init__()
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            MGSMambaBlock(
                dim=embed_dim,
                drop_path=dpr[i],
                num_group=num_group,
                k_group_size=k_group_size,
                shift_offset=shift_offset,
                cglm_norm=cglm_norm,
                pool_type=pool_type,
            )
            for i in range(depth)
        ])

    def forward(self, center, x, pos, return_intermediate=False):
        """
        Args:
            center: (B, G, 3)
            x:      (B, G+1, C)
            pos:    (B, G+1, C)
            return_intermediate: if True, return features at specified layer depths
        Returns:
            x: (B, G+1, C) — final features
            if return_intermediate: also returns dict of intermediate features
        """
        if return_intermediate:
            intermediates = {}
            for i, block in enumerate(self.blocks):
                x = block(center, x + pos)
                # Store features after blocks 4, 8, 12 (1-indexed)
                if (i + 1) in [4, 8, 12]:
                    intermediates[f'block_{i+1}'] = x
            return x, intermediates
        else:
            for block in self.blocks:
                x = block(center, x + pos)
            return x


# ============================================================
# 6. Full MGSMamba Model
# ============================================================

class Group(nn.Module):  # FPS + KNN (from Mamba3D)
    def __init__(self, num_group, group_size):
        super().__init__()
        self.num_group = num_group
        self.group_size = group_size
        self.knn = KNN(k=self.group_size, transpose_mode=True)

    def forward(self, xyz):
        # DEBUG
        if xyz.dim() == 3 and xyz.shape[2] != 3:
            print(f"[DEBUG Group] xyz shape={xyz.shape}, CHANNELS={xyz.shape[2]} != 3!")
        batch_size, num_points, _ = xyz.shape
        center = misc.fps(xyz, self.num_group)
        _, idx = self.knn(xyz, center)
        idx_base = torch.arange(0, batch_size, device=xyz.device).view(-1, 1, 1) * num_points
        idx = idx + idx_base
        idx = idx.view(-1)
        neighborhood = xyz.view(batch_size * num_points, -1)[idx, :]
        neighborhood = neighborhood.view(batch_size, self.num_group, self.group_size, 3).contiguous()
        neighborhood = neighborhood - center.unsqueeze(2)
        return neighborhood, center


@MODELS.register_module()
class MGSMamba(nn.Module):
    """MGSMamba: multi-stage framework for point cloud classification.

    Architecture:
        Point Cloud → Group (FPS+KNN) → GEM → [MGSMambaBlock × 12] → Norm → cls_head

    When config.transformer_config exists, operates in pretrain (PointMAE) mode:
        ... → [MGSMambaBlock × 12] → Mask → Decoder → Reconstruction → Loss
    """
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

        # Detect pretrain mode: when 'transformer_config' is nested inside config
        tc = getattr(config, 'transformer_config', None)
        self.pretrain = tc is not None
        cfg = tc if self.pretrain else config

        self.trans_dim = cfg.trans_dim
        self.depth = cfg.depth
        self.drop_path_rate = cfg.drop_path_rate
        self.cls_dim = getattr(config, 'cls_dim', 40)
        self.num_heads = cfg.num_heads
        self.group_size = getattr(config, 'group_size', 32)
        self.num_group = getattr(config, 'num_group', 64 if self.pretrain else 128)
        self.k_group_size = getattr(config, 'center_local_k', 8)
        self.shift_offset = getattr(config, 'shift_offset', 1)
        self.cglm_norm = getattr(config, 'cglm_norm', 'ganorm')
        
        # Ablation flags
        self.geom_descriptor = getattr(config, 'geom_descriptor', 'normal+density')
        self.use_pos_token = getattr(config, 'use_pos_token', True)
        self.pool_type = getattr(config, 'pool_type', 'rfep')
        self.density_encoding = getattr(config, 'density_encoding', 'log')

        # Grouping (FPS + KNN)
        self.group_divider = Group(num_group=self.num_group, group_size=self.group_size)

        # Stage 1: GEM
        self.gem = GEM(
            trans_dim=self.trans_dim,
            group_size=self.group_size,
            geom_descriptor=self.geom_descriptor,
            use_pos_token=self.use_pos_token,
            density_encoding=self.density_encoding,
        )

        # cls token & position
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.trans_dim))
        self.cls_pos = nn.Parameter(torch.randn(1, 1, self.trans_dim))
        trunc_normal_(self.cls_token, std=0.02)
        trunc_normal_(self.cls_pos, std=0.02)

        # Position embedding for group centers
        self.pos_embed = nn.Sequential(
            nn.Linear(3, 128),
            nn.SiLU(),
            nn.Linear(128, self.trans_dim),
        )

        # Stage 2 & 3: Stacked MGSMamba blocks (CGLM + Shifted Bi-SSM)
        from timm.models.layers import DropPath
        dpr = [x.item() for x in torch.linspace(0, self.drop_path_rate, self.depth)]
        self.blocks = nn.ModuleList([
            MGSMambaBlock(
                dim=self.trans_dim,
                drop_path=dpr[i],
                num_group=self.num_group,
                k_group_size=self.k_group_size,
                shift_offset=self.shift_offset,
                cglm_norm=self.cglm_norm,
                pool_type=self.pool_type,
            )
            for i in range(self.depth)
        ])

        # Final norm
        self.norm = nn.LayerNorm(self.trans_dim)

        if self.pretrain:
            self._init_pretrain(cfg, config)
        else:
            self._init_classifier(config)

    def _init_pretrain(self, cfg, config):
        """Initialize pretraining (PointMAE-style) components."""
        self.mask_ratio = getattr(cfg, 'mask_ratio', 0.6)
        self.mask_type = getattr(cfg, 'mask_type', 'rand')
        self.decoder_depth = getattr(cfg, 'decoder_depth', 4)
        self.decoder_embed_dim = getattr(cfg, 'decoder_embed_dim', self.trans_dim)

        # Mask token (learnable, shared across all masked positions)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.trans_dim))
        trunc_normal_(self.mask_token, std=0.02)

        # Lightweight decoder: plain Bi-SSM blocks (no CGLM, just Shifted Bi-SSM)
        # as described in the paper §4.2
        self.decoder_blocks = nn.ModuleList([
            BiSSMBlock(
                dim=self.decoder_embed_dim,
                drop_path=0.0,
                shift_offset=self.shift_offset,
            )
            for _ in range(self.decoder_depth)
        ])
        self.decoder_norm = nn.LayerNorm(self.decoder_embed_dim)

        # Reconstruction head: predict (group_size, 3) coordinates for each group
        self.reconstruction_head = nn.Sequential(
            nn.Linear(self.decoder_embed_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, self.group_size * 3),
        )

        # Chamfer Distance loss (pretrain uses this, not CrossEntropy)
        try:
            from extensions.chamfer_dist import ChamferDistanceL2
            self.criterion = ChamferDistanceL2()
        except (ImportError, NotImplementedError):
            # Fallback: simple MSE loss
            self.criterion = nn.MSELoss()

    def _init_classifier(self, config):
        """Initialize classification head."""
        # Classification head
        self.cls_head_finetune = nn.Sequential(
            nn.Linear(self.trans_dim * 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, self.cls_dim),
        )

        self.label_smooth = getattr(config, 'label_smooth', 0.0)
        self.build_loss_func()

    def build_loss_func(self):
        self.loss_ce = nn.CrossEntropyLoss(
            label_smoothing=getattr(self.config, 'label_smooth', 0.0)
        )

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv1d):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def get_loss_acc(self, ret, gt):
        loss = self.loss_ce(ret, gt.long())
        pred = ret.argmax(-1)
        acc = (pred == gt).sum() / float(gt.size(0))
        return loss, acc * 100

    def load_model_from_ckpt(self, ckpt_path):
        """Load pretrained weights (supports pretrain→finetune transfer)."""
        if ckpt_path is None:
            print_log('Training from scratch!!!', logger='Transformer')
            return
        from utils.checkpoint import get_unexpected_parameters_message
        from utils.logger import print_log
        ckpt = torch.load(ckpt_path, map_location='cpu')
        base_ckpt = ckpt.get('base_model', ckpt.get('model', ckpt))
        base_ckpt = {k.replace("module.", ""): v for k, v in base_ckpt.items()}
        # Remove decoder-only keys not in finetune model
        for k in list(base_ckpt.keys()):
            if k.startswith(('decoder_blocks', 'decoder_norm', 'reconstruction_head', 'mask_token')):
                del base_ckpt[k]
            elif k.startswith('MAE_encoder.'):
                base_ckpt[k[len('MAE_encoder.'):]] = base_ckpt[k]
                del base_ckpt[k]
        incompatible = self.load_state_dict(base_ckpt, strict=False)
        if incompatible.unexpected_keys:
            print_log(get_unexpected_parameters_message(incompatible.unexpected_keys), logger='Transformer')
        print_log(f'[MGSMamba] Loaded pretrained weights from {ckpt_path}', logger='Transformer')

    def _mask_groups(self, group_tokens, center):
        """Randomly mask group tokens for PointMAE-style pretraining.

        Args:
            group_tokens: (B, G, C) — group features from GEM
            center: (B, G, 3) — group center coordinates
        Returns:
            masked_tokens: (B, G, C) — tokens with mask_token at masked positions
            mask: (B, G) — bool mask (True = masked)
            center_masked: (B, G_masked, 3) — center coordinates of masked groups
        """
        B, G, C = group_tokens.shape
        num_masked = max(1, int(G * self.mask_ratio))

        # Random masking: different mask per sample in batch
        noise = torch.rand(B, G, device=group_tokens.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_keep = ids_shuffle[:, :-num_masked]
        ids_mask = ids_shuffle[:, -num_masked:]

        # Create masked tokens: replace masked positions with mask_token
        masked_tokens = group_tokens.clone()
        mask_token = self.mask_token.expand(B, num_masked, C)
        batch_indices = torch.arange(B, device=group_tokens.device).unsqueeze(1)
        masked_tokens[batch_indices, ids_mask] = mask_token

        # Center coordinates of masked groups (for reconstruction target)
        center_masked = center[batch_indices, ids_mask]

        # Full mask indicator (True = masked)
        mask = torch.zeros(B, G, dtype=torch.bool, device=group_tokens.device)
        mask[batch_indices, ids_mask] = True

        # Store keep/mask indices for decoder ordering
        self._ids_keep = ids_keep
        self._ids_mask = ids_mask

        return masked_tokens, mask, center_masked, ids_keep, ids_mask

    def forward(self, pts, noaug=False):
        """
        Args:
            pts: (B, N, 3)
            noaug: if True, return features (before cls_head) instead of logits
        Returns:
            if pretrain mode: scalar loss (Chamfer Distance)
            if cls mode: (B, cls_dim) if noaug=False, else (B, trans_dim*2)
        """
        # Grouping
        neighborhood, center = self.group_divider(pts)       # (B, G, K, 3), (B, G, 3)

        # Store original neighborhood for reconstruction target
        if self.pretrain:
            neighborhood_orig = neighborhood.detach()        # (B, G, K, 3)

        # Stage 1: GEM
        group_tokens = self.gem(neighborhood)                # (B, G, trans_dim)

        # ---- Pretrain path ----
        if self.pretrain:
            return self._pretrain_forward(group_tokens, center, neighborhood_orig)

        # ---- Classification path ----
        # cls token + position
        cls_tokens = self.cls_token.expand(group_tokens.size(0), -1, -1)
        cls_pos = self.cls_pos.expand(group_tokens.size(0), -1, -1)
        pos = self.pos_embed(center)                         # (B, G, trans_dim)

        x = torch.cat((cls_tokens, group_tokens), dim=1)     # (B, G+1, trans_dim)
        pos = torch.cat((cls_pos, pos), dim=1)               # (B, G+1, trans_dim)

        # Stages 2 & 3: Stacked CGLM + Shifted Bi-SSM blocks
        for block in self.blocks:
            x = block(center, x + pos)

        x = self.norm(x)

        # Feature: cls_token + pooled features
        concat_f = torch.cat([
            x[:, 0],
            x[:, 1:].max(1)[0] + x[:, 1:].mean(1)[0]
        ], dim=-1)

        if noaug:
            return concat_f

        # Classification
        ret = self.cls_head_finetune(concat_f)
        return ret

    def _pretrain_forward(self, group_tokens, center, neighborhood_orig):
        """Forward pass for PointMAE-style pretraining.

        Args:
            group_tokens: (B, G, C) — group features from GEM
            center: (B, G, 3) — group center coordinates
            neighborhood_orig: (B, G, K, 3) — original grouped points
        Returns:
            loss: scalar Chamfer Distance loss
        """
        B, G, C = group_tokens.shape

        # ---- Masking ----
        masked_tokens, mask, center_masked, ids_keep, ids_mask = self._mask_groups(group_tokens, center)

        # ---- Encoder (with mask tokens replacing masked positions) ----
        cls_tokens = self.cls_token.expand(B, -1, -1)
        cls_pos = self.cls_pos.expand(B, -1, -1)
        pos = self.pos_embed(center)                         # (B, G, trans_dim)

        x = torch.cat((cls_tokens, masked_tokens), dim=1)    # (B, G+1, trans_dim)
        pos_full = torch.cat((cls_pos, pos), dim=1)           # (B, G+1, trans_dim)

        # Through MGSMamba blocks
        for block in self.blocks:
            x = block(center, x + pos_full)

        x = self.norm(x)                                      # (B, G+1, trans_dim)

        # Extract features for masked groups only (skip cls token at index 0)
        x_no_cls = x[:, 1:, :]                                # (B, G, trans_dim)
        batch_indices = torch.arange(B, device=x.device).unsqueeze(1)  # (B, 1)
        x_masked = x_no_cls[batch_indices, ids_mask]          # (B, M, C)

        # ---- Decoder: lightweight Bi-SSM blocks (no CGLM) ----
        # Re-order: visible tokens first, then masked tokens
        ids_visible = ids_keep
        x_decoder = torch.cat([
            x_no_cls[batch_indices, ids_visible],
            x_masked,
        ], dim=1)                                             # (B, G, C)

        # Through decoder blocks (BiSSMBlock doesn't need center)
        for block in self.decoder_blocks:
            x_decoder = block(x_decoder)                       # (B, G, C)
        x_decoder = self.decoder_norm(x_decoder)               # (B, G, C)

        # Extract only the masked positions from decoder output (latter half)
        num_visible = ids_visible.shape[1]
        decoder_masked = x_decoder[:, num_visible:, :]        # (B, M, C)

        # ---- Reconstruction head ----
        B_m, M, _ = decoder_masked.shape
        recon = self.reconstruction_head(
            decoder_masked.reshape(B_m * M, -1)
        ).reshape(B_m, M, self.group_size, 3)                 # (B, M, K, 3)

        # ---- Target: original grouped points for masked groups ----
        target = neighborhood_orig[batch_indices, ids_mask]   # (B, M, K, 3)

        # ---- Chamfer Distance loss ----
        # reshape to (B*M*K, 3) for ChamferDistance
        recon_flat = recon.reshape(-1, 3).unsqueeze(0)        # (1, N, 3)
        target_flat = target.reshape(-1, 3).unsqueeze(0)      # (1, N, 3)

        try:
            loss = self.criterion(recon_flat, target_flat)     # ChamferDistance
        except Exception:
            # Fallback: MSE loss
            loss = nn.functional.mse_loss(recon_flat, target_flat)

        return loss


# ============================================================
# 7. MGSMamba Segmentation Model
# ============================================================

class FeaturePropagator(nn.Module):
    """Propagate group-level features to per-point predictions via nearest-neighbor interpolation."""
    def __init__(self):
        super().__init__()

    def forward(self, group_features, group_centers, query_points):
        """
        Args:
            group_features: list of (B, G, C_i) — features at different scales
            group_centers: (B, G, 3) — group center coordinates
            query_points: (B, N, 3) — original point coordinates
        Returns:
            point_features: (B, N, sum(C_i)) — per-point concatenated features
        """
        B, G, _ = group_centers.shape
        N = query_points.shape[1]

        # Nearest neighbor: for each query point, find nearest group center
        # dist: (B, N, G)
        dist = torch.cdist(query_points, group_centers, p=2)
        idx = dist.argmin(dim=-1)                             # (B, N)

        # Gather features for each point from its nearest group
        gathered = []
        for feat in group_features:
            C = feat.shape[-1]
            # feat: (B, G, C), idx: (B, N) → (B, N, C)
            feat_gathered = feat.gather(
                1, idx.unsqueeze(-1).expand(-1, -1, C)
            )
            gathered.append(feat_gathered)

        return torch.cat(gathered, dim=-1)


@MODELS.register_module()
class MGSMamba_Seg(nn.Module):
    """MGSMamba for semantic segmentation (ShapeNetPart).

    Uses multi-scale features from layers 4, 8, 12 + GEM output,
    propagates to per-point predictions.
    """
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

        self.trans_dim = config.trans_dim
        self.depth = config.depth
        self.drop_path_rate = config.drop_path_rate
        self.num_heads = config.num_heads
        self.group_size = config.group_size
        self.num_group = config.num_group
        self.k_group_size = getattr(config, 'center_local_k', 8)
        self.shift_offset = getattr(config, 'shift_offset', 1)

        # Number of segmentation classes
        self.seg_classes = getattr(config, 'seg_classes', 50)

        # Grouping (FPS + KNN)
        self.group_divider = Group(num_group=self.num_group, group_size=self.group_size)

        # Stage 1: GEM
        self.gem = GEM(trans_dim=self.trans_dim, group_size=self.group_size)

        # cls token & position
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.trans_dim))
        self.cls_pos = nn.Parameter(torch.randn(1, 1, self.trans_dim))
        trunc_normal_(self.cls_token, std=0.02)
        trunc_normal_(self.cls_pos, std=0.02)

        # Position embedding
        self.pos_embed = nn.Sequential(
            nn.Linear(3, 128),
            nn.SiLU(),
            nn.Linear(128, self.trans_dim),
        )

        # MGSMamba blocks
        from timm.models.layers import DropPath
        dpr = [x.item() for x in torch.linspace(0, self.drop_path_rate, self.depth)]
        self.blocks = nn.ModuleList([
            MGSMambaBlock(
                dim=self.trans_dim,
                drop_path=dpr[i],
                num_group=self.num_group,
                k_group_size=self.k_group_size,
                shift_offset=self.shift_offset,
            )
            for i in range(self.depth)
        ])

        self.norm = nn.LayerNorm(self.trans_dim)

        # Feature propagator (group -> per-point)
        self.propagator = FeaturePropagator()

        # Segmentation head (multi-scale: gem + blocks 4, 8, 12 -> 4 scales)
        # trans_dim * 4 (gem + block_4 + block_8 + block_12)
        seg_input_dim = self.trans_dim * 4
        self.seg_head = nn.Sequential(
            nn.Conv1d(seg_input_dim, 256, 1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Conv1d(256, 256, 1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Conv1d(256, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, self.seg_classes, 1),
        )

        self.build_loss_func()

    def build_loss_func(self):
        self.loss_ce = nn.CrossEntropyLoss(
            label_smoothing=getattr(self.config, 'label_smooth', 0.0)
        )

    def get_loss_acc(self, ret, gt):
        """Compute segmentation loss and accuracy."""
        # ret: (B, C, N), gt: (B, N) - per-point labels
        loss = self.loss_ce(ret, gt)
        pred = ret.argmax(1)  # (B, N)
        acc = (pred == gt).sum() / float(gt.numel())
        return loss, acc * 100

    def forward(self, pts, noaug=False):
        """
        Args:
            pts: (B, N, 3) - input point cloud
            noaug: unused, kept for API compatibility
        Returns:
            seg_logits: (B, seg_classes, N) - per-point class logits
        """
        B, N, _ = pts.shape

        # Store original point coordinates for feature propagation
        pts_orig = pts

        # Grouping
        neighborhood, center = self.group_divider(pts)       # (B, G, K, 3), (B, G, 3)

        # Stage 1: GEM - extract initial group features
        group_tokens = self.gem(neighborhood)                # (B, G, trans_dim)
        multi_scale = [group_tokens]                         # scale 0: GEM output

        # cls token + position
        cls_tokens = self.cls_token.expand(B, -1, -1)
        cls_pos = self.cls_pos.expand(B, -1, -1)
        pos = self.pos_embed(center)                         # (B, G, trans_dim)

        x = torch.cat((cls_tokens, group_tokens), dim=1)     # (B, G+1, trans_dim)
        pos_full = torch.cat((cls_pos, pos), dim=1)           # (B, G+1, trans_dim)

        # Through MGSMamba blocks - save intermediates at layers depth//3, depth*2//3, depth
        save_indices = {
            max(1, self.depth // 3),
            max(1, self.depth * 2 // 3),
            self.depth,
        }
        for i, block in enumerate(self.blocks):
            x = block(center, x + pos_full)
            if (i + 1) in save_indices:
                # Remove cls token — use x directly (before final norm)
                # to preserve intermediate distribution statistics
                feat_no_cls = x[:, 1:, :]                        # (B, G, trans_dim)
                multi_scale.append(feat_no_cls)

        # Propagate multi-scale features from groups to original points
        # multi_scale: [gem, block_4, block_8, block_12] - each (B, G, trans_dim)
        point_feat = self.propagator(multi_scale, center, pts_orig)  # (B, N, trans_dim*4)

        # Segmentation head (Conv1d expects (B, C, N))
        point_feat = point_feat.permute(0, 2, 1)              # (B, C, N)
        seg_logits = self.seg_head(point_feat)                 # (B, seg_classes, N)

        return seg_logits
