"""
Selective scan and Mamba inner functions for the state space model.

Contains:
  - SelectiveScanFn: selective scan CUDA kernel wrapper
  - MambaInnerFn: standard Mamba block
  - MambaInnerFnNoOutProj: Mamba block without output projection
  - BiMambaInnerFn: bidirectional Mamba block

Full implementation is available upon request or from the official repository.
"""
import torch
import torch.nn.functional as F
from torch.cuda.amp import custom_bwd, custom_fwd
from einops import rearrange, repeat
from causal_conv1d import causal_conv1d_fn
import causal_conv1d_cuda
import selective_scan_cuda
