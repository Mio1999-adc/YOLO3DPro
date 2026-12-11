"""CPU-compatible point-set progress model with explicit observation masks."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class PointEncoder(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()
        self.points = nn.Sequential(nn.Linear(3, 32), nn.LayerNorm(32), nn.ReLU(),
                                    nn.Linear(32, 64), nn.LayerNorm(64), nn.ReLU(),
                                    nn.Linear(64, embedding_dim), nn.LayerNorm(embedding_dim), nn.ReLU())

    def forward(self, points, mask):
        if points.ndim != 3 or points.shape[-1] != 3 or mask.shape != points.shape[:2]:
            raise ValueError('point arrays must be [batch, points, 3] with matching masks')
        features = self.points(points)
        pooled = features.masked_fill(~mask.unsqueeze(-1), torch.finfo(features.dtype).min).max(dim=1).values
        return torch.where(mask.any(dim=1, keepdim=True), pooled, torch.zeros_like(pooled))


class ProgressModel(nn.Module):
    def __init__(self, embedding_dim=128, object_feature_dim=0):
        super().__init__()
        if embedding_dim < 1 or object_feature_dim < 0:
            raise ValueError('invalid feature dimensions')
        self.embedding_dim = embedding_dim
        self.object_feature_dim = object_feature_dim
        self.observation_encoder = PointEncoder(embedding_dim)
        self.reference_encoder = PointEncoder(embedding_dim)
        self.fusion = nn.Sequential(nn.Linear(embedding_dim * 4 + 13 + object_feature_dim, 256),
                                    nn.LayerNorm(256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, batch):
        obs = self.observation_encoder(batch['observation'], batch['observation_mask'])
        ref = self.reference_encoder(batch['reference'], batch['reference_mask'])
        features = [obs, ref, torch.abs(obs - ref), obs * ref, batch['descriptors']]
        if self.object_feature_dim:
            features.append(batch['object_features'])
        logits = self.head(self.fusion(torch.cat(features, dim=1))).squeeze(-1)
        valid = (batch['observation_mask'].sum(dim=1) >= 3) & batch['reference_mask'].any(dim=1) & batch['alignment_valid']
        return {'logit': logits, 'prediction': torch.sigmoid(logits), 'valid': valid}


def progress_loss(prediction, labels, label_mask, valid, kind='smooth_l1'):
    mask = label_mask & valid
    if not mask.any():
        return None
    if not torch.isfinite(labels[mask]).all() or ((labels[mask] < 0) | (labels[mask] > 1)).any():
        raise ValueError('valid progress labels must be finite values in [0, 1]')
    if kind == 'smooth_l1':
        return F.smooth_l1_loss(prediction[mask], labels[mask])
    if kind == 'mae':
        return F.l1_loss(prediction[mask], labels[mask])
    if kind == 'mse':
        return F.mse_loss(prediction[mask], labels[mask])
    raise ValueError('loss must be smooth_l1, mae or mse')
