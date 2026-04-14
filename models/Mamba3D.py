import torch.nn as nn
from .build_fn import MODELS


@MODELS.register_module()
class Mamba3D(nn.Module):
    """Public placeholder: core model implementation is removed."""

    def __init__(self, config, **kwargs):
        super().__init__()
        raise NotImplementedError(
            "Core model implementation has been removed in release-public. "
            "Please contact the author for collaboration or licensing."
        )
