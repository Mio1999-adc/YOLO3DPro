"""Learnable encoding of Phase 1's aggregated voxel features."""
from dataclasses import dataclass
import math

import torch
from torch import nn


@dataclass(frozen=True)
class FeatureContract:
    names: tuple[str, ...]
    scales: tuple[float, ...]

    def __post_init__(self):
        if not self.names or len(self.names) != len(set(self.names)):
            raise ValueError("feature names must be nonempty and unique")
        if len(self.scales) != len(self.names) or any(not math.isfinite(s) or s <= 0 for s in self.scales):
            raise ValueError("feature scales must be positive and match feature names")

    @classmethod
    def from_names(cls, names):
        names = tuple(names)
        scales = tuple(255.0 if name in ("red", "green", "blue") else 1.0 for name in names)
        return cls(names, scales)


class VoxelFeatureEncoder(nn.Module):
    def __init__(self, contract, hidden_channels=32, output_channels=32, layers=2,
                 normalization="layer", activation="relu", dropout=0.0):
        super().__init__()
        if min(hidden_channels, output_channels, layers) < 1:
            raise ValueError("encoder dimensions and layers must be positive")
        if normalization not in ("layer", "none") or activation not in ("relu", "silu"):
            raise ValueError("unsupported encoder normalization or activation")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.contract = contract
        self.register_buffer("scales", torch.tensor(contract.scales, dtype=torch.float32))
        modules = []
        channels = len(contract.names)
        for index in range(layers):
            out = output_channels if index == layers - 1 else hidden_channels
            modules.append(nn.Linear(channels, out))
            if index != layers - 1:
                if normalization == "layer":
                    modules.append(nn.LayerNorm(out))
                modules.append(nn.ReLU() if activation == "relu" else nn.SiLU())
                if dropout:
                    modules.append(nn.Dropout(dropout))
            channels = out
        self.network = nn.Sequential(*modules)

    def forward(self, features, feature_names=None):
        if features.ndim != 2 or features.shape[1] != len(self.contract.names) or not len(features):
            raise ValueError("features must be a nonempty N × input-feature-dimension tensor")
        if feature_names is not None and tuple(feature_names) != self.contract.names:
            raise ValueError("input feature names or ordering do not match encoder contract")
        if not torch.is_floating_point(features) or not torch.isfinite(features).all():
            raise ValueError("features must be finite floating-point values")
        return self.network(features / self.scales.to(dtype=features.dtype))
