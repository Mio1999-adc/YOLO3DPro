"""Sparse hierarchy with coordinate-aware feature fusion for spconv 2.x."""
from contextlib import nullcontext

import torch
from torch import nn
import spconv.pytorch as spconv

from .coordinates import fuse_on_target, match_features, validate_coordinates
from .feature_interface import FeatureLevel, FeatureOutput
from .voxel_encoder import FeatureContract, VoxelFeatureEncoder


def replace(tensor, features):
    return tensor.replace_feature(features)


class SubMConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, key, *, activate=True):
        super().__init__()
        self.conv = spconv.SubMConv3d(in_channels, out_channels, 3, padding=1,
                                     bias=False, indice_key=key)
        self.norm = nn.LayerNorm(out_channels)
        self.activation = nn.ReLU() if activate else nn.Identity()

    def forward(self, value):
        output = self.conv(value)
        if not torch.equal(value.indices, output.indices):
            raise RuntimeError("submanifold convolution changed coordinate ordering")
        return replace(output, self.activation(self.norm(output.features)))


class SparseResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, key):
        super().__init__()
        self.first = SubMConvBlock(in_channels, out_channels, key)
        self.second = SubMConvBlock(out_channels, out_channels, key, activate=False)
        self.projection = nn.Linear(in_channels, out_channels, bias=False) if in_channels != out_channels else nn.Identity()

    def forward(self, value):
        output = self.second(self.first(value))
        shortcut = match_features(value.indices, self.projection(value.features), output.indices)
        return replace(output, torch.relu(output.features + shortcut))


class SparseCSPBlock(nn.Module):
    def __init__(self, channels, key, depth=1):
        super().__init__()
        width = max(channels // 2, 1)
        self.branch = nn.Linear(channels, width)
        self.bypass = nn.Linear(channels, width)
        self.blocks = nn.ModuleList([SparseResidualBlock(width, width, key) for _ in range(depth)])
        self.out = nn.Linear(width * 2, channels)

    def forward(self, value):
        branch = replace(value, self.branch(value.features))
        for block in self.blocks:
            branch = block(branch)
        bypass = match_features(value.indices, self.bypass(value.features), branch.indices)
        return replace(branch, torch.relu(self.out(torch.cat((branch.features, bypass), dim=1))))


class SparseDownsampleBlock(nn.Module):
    def __init__(self, in_channels, out_channels, key):
        super().__init__()
        self.conv = spconv.SparseConv3d(in_channels, out_channels, 3, stride=2, padding=1,
                                       bias=False, indice_key=key)
        self.norm = nn.LayerNorm(out_channels)

    def forward(self, value):
        result = self.conv(value)
        return replace(result, torch.relu(self.norm(result.features)))


class YOLOPro3DFeatureExtractor(nn.Module):
    def __init__(self, feature_names, *, channels=(32, 64, 128, 256), depths=(2, 2, 2),
                 block_type="residual", neck_mode="fpn_pan", neck_channels=128):
        super().__init__()
        if len(channels) != 4 or len(depths) != 3 or any(c < 1 for c in channels) or any(d < 1 for d in depths):
            raise ValueError("backbone requires four positive channels and three positive depths")
        if block_type not in ("residual", "csp") or neck_mode not in ("none", "fpn", "fpn_pan"):
            raise ValueError("invalid backbone block type or neck mode")
        if neck_channels < 1:
            raise ValueError("neck channels must be positive")
        self.contract = FeatureContract.from_names(feature_names)
        self.vfe = VoxelFeatureEncoder(self.contract, output_channels=channels[0])
        self.stem = SubMConvBlock(channels[0], channels[0], "stem")
        self.down = nn.ModuleList()
        self.stages = nn.ModuleList()
        for i, depth in enumerate(depths):
            self.down.append(SparseDownsampleBlock(channels[i], channels[i + 1], f"down{i}"))
            blocks = []
            for j in range(depth):
                key = f"stage{i}_{j}"
                blocks.append(SparseResidualBlock(channels[i + 1], channels[i + 1], key)
                              if block_type == "residual" else SparseCSPBlock(channels[i + 1], key))
            self.stages.append(nn.ModuleList(blocks))
        self.neck_mode = neck_mode
        if neck_mode != "none":
            self.lateral = nn.ModuleList([nn.Linear(c, neck_channels) for c in channels[1:]])
            self.fpn = nn.ModuleList([nn.Linear(neck_channels * 2, neck_channels) for _ in range(2)])
            if neck_mode == "fpn_pan":
                self.pan_down = nn.ModuleList([
                    SparseDownsampleBlock(neck_channels, neck_channels, "pan0"),
                    SparseDownsampleBlock(neck_channels, neck_channels, "pan1"),
                ])
                self.pan = nn.ModuleList([nn.Linear(neck_channels * 2, neck_channels) for _ in range(2)])

    def forward(self, batch, *, cad_context=None, cloud_context=None, cad_geometry=None, sample_ids=None):
        from .dataset import InferenceBatch
        if isinstance(batch, InferenceBatch):
            if any(value is not None for value in (cad_context, cloud_context, cad_geometry, sample_ids)):
                raise ValueError("InferenceBatch already contains geometry context")
            cad_context, cloud_context, cad_geometry = batch.cad_context, batch.cloud_context, batch.cad_geometry
            sample_ids = batch.sample_ids
            batch = batch.voxels
        device = next(self.parameters()).device
        context = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
        with context:
            return self._forward(batch, device, cad_context, cloud_context, cad_geometry, sample_ids)

    def _forward(self, batch, device, cad_context, cloud_context, cad_geometry, sample_ids):
        from yolo_pro3d.voxelization import validate_sparse
        validate_sparse(batch)
        features = torch.as_tensor(batch.features, device=device)
        coordinates = torch.as_tensor(batch.coordinates, dtype=torch.int32, device=device)
        validate_coordinates(coordinates, batch.spatial_shape, batch.batch_size)
        features = self.vfe(features, batch.feature_names)
        tensor = spconv.SparseConvTensor(features, coordinates, list(batch.spatial_shape), batch.batch_size)
        tensor = self.stem(tensor)
        tensors = [tensor]
        for down, blocks in zip(self.down, self.stages):
            tensor = down(tensor)
            for block in blocks:
                tensor = block(tensor)
            tensors.append(tensor)
        grids = tuple(sample.grid for sample in batch.samples)
        backbone = {f"F{i}": FeatureLevel(f"F{i}", value, 2**i, tuple(value.spatial_shape), grids)
                    for i, value in enumerate(tensors)}
        neck = {}
        if self.neck_mode != "none":
            pyramid = [replace(t, layer(t.features)) for t, layer in zip(tensors[1:], self.lateral)]
            for coarse in (2, 1):
                target = pyramid[coarse - 1]
                parent = target.indices.clone()
                parent[:, 1:] = torch.div(parent[:, 1:], 2, rounding_mode="floor")
                fused = fuse_on_target(parent, target.features, pyramid[coarse].indices,
                                       pyramid[coarse].features, mode="concat")
                pyramid[coarse - 1] = replace(target, torch.relu(self.fpn[coarse - 1](fused)))
            if self.neck_mode == "fpn_pan":
                for level in range(2):
                    target = pyramid[level + 1]
                    lower = self.pan_down[level](pyramid[level])
                    fused = fuse_on_target(target.indices, target.features, lower.indices,
                                           lower.features, mode="concat")
                    pyramid[level + 1] = replace(target, torch.relu(self.pan[level](fused)))
            neck = {f"P{i+1}": FeatureLevel(f"P{i+1}", value, 2**(i+1), tuple(value.spatial_shape), grids)
                    for i, value in enumerate(pyramid)}
        return FeatureOutput(backbone, neck, batch, cad_context, cloud_context, cad_geometry, sample_ids)
