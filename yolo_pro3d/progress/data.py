"""Read Phase 4 aligned geometry without exposing supervision to inference."""
from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree

from yolo_pro3d.aligned_scene import aligned_scene_fingerprint, read_aligned_scene


def components_from_aligned(path):
    report, arrays = read_aligned_scene(path)
    input_fingerprint = aligned_scene_fingerprint(path)
    if report['unit'] != 'm':
        raise ValueError('progress estimation requires metre units')
    refs = {item['id']: item for item in report['references']}
    observations = {item['id']: item for item in report['observations']}
    pairs = {item['cad_component_id']: item for item in report['matches']}
    result = []
    for identifier, ref in refs.items():
        key = ref['array_prefix']
        aligned_prism = ref.get('aligned_prism')
        aligned_key = key + '_aligned_surface_points'
        match = pairs.get(identifier)
        obs = None if match is None else observations[match['observation_id']]
        observation = np.empty((0, 3)) if obs is None else arrays[obs['array_prefix'] + '_points']
        reference = arrays.get(aligned_key, arrays[key + '_surface_points'])
        if aligned_prism is None:
            # A missing pose cannot establish a common frame.
            aligned_prism = ref['prism']
        elif aligned_prism['frame'] != report['observation_frame'] or aligned_prism['unit'] != 'm':
            raise ValueError(f'{identifier}: aligned prism frame does not match observation frame')
        center = np.asarray(aligned_prism['center'], dtype=np.float64)
        rotation = np.asarray(aligned_prism['rotation'], dtype=np.float64)
        dimensions = np.asarray(aligned_prism['dimensions'], dtype=np.float64)
        if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6)):
            raise ValueError(f'{identifier}: reference prism rotation must be proper')
        if dimensions.shape != (3,) or not np.isfinite(dimensions).all() or np.any(dimensions <= 0):
            raise ValueError(f'{identifier}: reference dimensions must be positive and finite')
        if not np.isfinite(reference).all() or not np.isfinite(observation).all():
            raise ValueError(f'{identifier}: coordinates must be finite')
        # Divide by a single common scale, preserving relative dimensions and extent.
        scale = float(np.max(dimensions))
        local_reference = (reference - center) @ rotation / scale
        local_observation = (observation - center) @ rotation / scale
        extent = np.ptp(local_observation, axis=0) if len(observation) else np.zeros(3)
        centroid = np.mean(local_observation, axis=0) if len(observation) else np.zeros(3)
        distances = cKDTree(reference).query(observation)[0] if len(observation) else np.array([])
        residual = float(np.median(distances) / scale) if len(distances) else 0.0
        object_features = None
        if obs is not None:
            object_features = arrays.get(obs['array_prefix'] + '_features')
        descriptor = np.concatenate((dimensions, extent, centroid,
                                     [residual, float(len(observation) > 0),
                                      float(object_features is not None),
                                      float(report['status'] in ('CONTROLLED_ALIGNMENT', 'SUCCESS'))]))
        result.append({'sample_id': report['sample_id'], 'scene_id': report.get('scene_id'), 'input_fingerprint': input_fingerprint,
                       'component_id': identifier, 'component_class': ref.get('semantic_class'),
                       'observed_component_id': None if obs is None else obs['id'],
                       'reference': local_reference.astype(np.float32),
                       'observation': local_observation.astype(np.float32),
                       'descriptors': descriptor.astype(np.float32),
                       'object_features': object_features,
                       'alignment_valid': report['status'] in ('CONTROLLED_ALIGNMENT', 'SUCCESS'),
                       'alignment_status': report['status'], 'alignment_provenance': report['provenance'],
                       'alignment_confidence': report.get('confidence'), 'observation_frame': report['observation_frame'],
                       'unit': report['unit']})
    return result


def collate(samples, object_feature_dim=0):
    if not samples:
        raise ValueError('cannot collate an empty batch')
    batch = {}
    for name in ('reference', 'observation'):
        count = max(1, max(len(sample[name]) for sample in samples))
        points = torch.zeros((len(samples), count, 3), dtype=torch.float32)
        mask = torch.zeros((len(samples), count), dtype=torch.bool)
        for i, sample in enumerate(samples):
            value = np.asarray(sample[name], dtype=np.float32)
            if value.ndim != 2 or value.shape[1] != 3 or not np.isfinite(value).all():
                raise ValueError(f'{name} must contain finite [N, 3] coordinates')
            points[i, :len(value)] = torch.from_numpy(value)
            mask[i, :len(value)] = True
        batch[name], batch[name + '_mask'] = points, mask
    batch['descriptors'] = torch.as_tensor(np.stack([item['descriptors'] for item in samples]), dtype=torch.float32)
    batch['alignment_valid'] = torch.tensor([item['alignment_valid'] for item in samples], dtype=torch.bool)
    features = torch.zeros((len(samples), object_feature_dim), dtype=torch.float32)
    for i, item in enumerate(samples):
        value = item.get('object_features')
        if value is not None and object_feature_dim:
            value = np.asarray(value, dtype=np.float32).reshape(-1)
            if len(value) != object_feature_dim or not np.isfinite(value).all():
                raise ValueError('object feature dimension or values are invalid')
            features[i] = torch.from_numpy(value)
    batch['object_features'] = features
    return batch
