"""Experimental paired regressor using the official, separately installed PTv3 backbone.

The caller supplies the official PointTransformerV3 class. This module does not
vendor or replace the upstream attention implementation.
"""
import torch
from torch import nn


class PairedProgressRegressor(nn.Module):
    def __init__(self, backbone_class, *, grid_size=0.05, pooling='mean'):
        super().__init__()
        if grid_size <= 0 or pooling not in ('mean', 'max', 'mean_max'):
            raise ValueError('grid_size must be positive and pooling must be mean, max, or mean_max')
        self.grid_size = grid_size
        self.pooling = pooling
        self.backbone = backbone_class(
            in_channels=3, order=('z',), stride=(2,), enc_depths=(1, 1),
            enc_channels=(16, 32), enc_num_head=(1, 2), enc_patch_size=(32, 32),
            cls_mode=True, enable_flash=False,
        )
        channels = 64 if pooling == 'mean_max' else 32
        self.head = nn.Sequential(nn.Linear(4 * channels, 128), nn.ReLU(),
                                  nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1), nn.Sigmoid())

    def _encode(self, points, origin):
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0 or not torch.isfinite(points).all():
            raise ValueError('each cloud must be a nonempty finite [N, 3] tensor')
        grid = torch.floor((points - origin) / self.grid_size).to(torch.int32)
        # spconv requires one point per input voxel. Select deterministically.
        _, inverse = torch.unique(grid, dim=0, return_inverse=True)
        first = torch.full((int(inverse.max()) + 1,), len(points), device=points.device, dtype=torch.long)
        first.scatter_reduce_(0, inverse, torch.arange(len(points), device=points.device), reduce='amin')
        points, grid = points[first], grid[first]
        batch = torch.zeros(len(points), dtype=torch.long, device=points.device)
        output = self.backbone({'coord': points, 'grid_coord': grid, 'feat': points, 'batch': batch})
        features = output.feat
        if self.pooling == 'mean':
            return features.mean(dim=0)
        if self.pooling == 'max':
            return features.max(dim=0).values
        return torch.cat((features.mean(dim=0), features.max(dim=0).values))

    def forward(self, observation, reference):
        if observation.device != reference.device:
            raise ValueError('observation and reference must be on the same device')
        if len(observation) == 0 or len(reference) == 0:
            raise ValueError('empty clouds cannot produce a progress prediction')
        origin = torch.minimum(observation.min(dim=0).values, reference.min(dim=0).values)
        observed = self._encode(observation, origin)
        planned = self._encode(reference, origin)
        pair = torch.cat((observed, planned, torch.abs(observed - planned), observed * planned))
        return self.head(pair).squeeze(-1)
