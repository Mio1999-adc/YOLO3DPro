"""Controlled and autonomous aligned-scene interchange for downstream stages."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .registration import AlignmentInput
from .schema import RigidTransform


def controlled_alignment(data: AlignmentInput, transform: RigidTransform, correspondences, threshold=0.15):
    """Construct an explicitly oracle-assisted scene from evaluator-provided information."""
    if data.mode != 'controlled_geometry':
        raise ValueError('controlled alignment requires controlled geometry input')
    if transform.source != data.references[0].prism.frame or transform.target != data.observation_frame:
        raise ValueError('controlled transform must map CAD to observation frame')
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('distance threshold must be positive')
    refs = {item.component_id: item for item in data.references}
    observations = {item.component_id: item for item in data.observations}
    if not isinstance(correspondences, dict):
        raise ValueError('correspondences must map observation IDs to CAD IDs')
    if len(set(correspondences.values())) != len(correspondences):
        raise ValueError('controlled correspondences must be one-to-one')
    records = []
    for observation_id, reference_id in correspondences.items():
        if observation_id not in observations or reference_id not in refs:
            raise ValueError('controlled correspondence refers to an unknown component')
        obs, ref = observations[observation_id], refs[reference_id]
        points = transform.apply(ref.surface_points)
        distances = cKDTree(points).query(obs.points)[0]
        reverse = cKDTree(obs.points).query(points)[0]
        records.append({'observation_id': observation_id, 'cad_component_id': reference_id,
                        'cost': None, 'median': float(np.median(distances)),
                        'rmse': float(np.sqrt(np.mean(distances ** 2))), 'p95': float(np.percentile(distances, 95)),
                        'observation_inlier_ratio': float(np.mean(distances <= threshold)),
                        'reference_coverage': float(np.mean(reverse <= threshold)),
                        'aligned_prism': ref.prism.transformed(transform), 'aligned_vertices': transform.apply(ref.vertices),
                        'reference': ref, 'observation': obs})
    return {'status': 'CONTROLLED_ALIGNMENT', 'reason': 'evaluator-provided transform and correspondences',
            'transform': transform, 'inverse': transform.inverse(), 'matches': records,
            'confidence': None, 'hypothesis_count': 0,
            'unmatched_references': [key for key in refs if key not in correspondences.values()],
            'unmatched_observations': [key for key in observations if key not in correspondences],
            'provenance': 'oracle_assisted_controlled_alignment'}


def _prism(prism):
    return {'center': prism.center.tolist(), 'dimensions': prism.dimensions.tolist(),
            'rotation': prism.rotation.tolist(), 'valid': prism.valid,
            'orientation_ambiguous': prism.orientation_ambiguous, 'frame': prism.frame.name,
            'unit': prism.frame.unit.value}


def write_aligned_scene(path, data: AlignmentInput, result, *, scene_id=None):
    """Write all references and observations, including unmatched geometry, to JSON and NPZ."""
    path = Path(path)
    transform = result['transform']
    if transform is not None and (transform.source != data.references[0].prism.frame or transform.target != data.observation_frame):
        raise ValueError('alignment transform has incompatible frames')
    arrays, references, observations = {}, [], []
    for index, ref in enumerate(data.references):
        key = f'reference_{index}'
        arrays[key + '_vertices'] = ref.vertices
        arrays[key + '_faces'] = ref.faces
        arrays[key + '_surface_points'] = ref.surface_points
        if transform is not None:
            arrays[key + '_aligned_vertices'] = transform.apply(ref.vertices)
            arrays[key + '_aligned_surface_points'] = transform.apply(ref.surface_points)
        references.append({'id': ref.component_id, 'array_prefix': key, 'semantic_class': ref.semantic_class,
                           'prism': _prism(ref.prism),
                           'aligned_prism': None if transform is None else _prism(ref.prism.transformed(transform)),
                           'surface_sample_count': len(ref.surface_points)})
    for index, obs in enumerate(data.observations):
        key = f'observation_{index}'
        arrays[key + '_points'] = obs.points
        if obs.point_indices is not None:
            arrays[key + '_indices'] = obs.point_indices
        if obs.pooled_features is not None:
            arrays[key + '_features'] = obs.pooled_features
        observations.append({'id': obs.component_id, 'array_prefix': key, 'semantic_class': obs.semantic_class,
                             'confidence': obs.confidence, 'prism': _prism(obs.prism),
                             'geometry_rank': int(np.linalg.matrix_rank(obs.points - obs.points.mean(axis=0),
                                                                      tol=max(np.ptp(obs.points, axis=0).max() * 1e-6, 1e-12))),
                             'predicted_box': obs.detection_box})
    matches = [{key: match[key] for key in ('observation_id', 'cad_component_id', 'cost', 'median', 'rmse', 'p95',
                                             'observation_inlier_ratio', 'reference_coverage')}
               for match in result['matches']]
    report = {'version': 1, 'sample_id': data.sample_id, 'scene_id': scene_id,
              'input_mode': data.mode, 'provenance': result.get('provenance', 'autonomous_alignment'),
              'status': result['status'], 'reason': result.get('reason'), 'confidence': result.get('confidence'),
              'cad_frame': data.references[0].prism.frame.name, 'observation_frame': data.observation_frame.name,
              'unit': data.observation_frame.unit.value, 'initial_provenance': data.initial_provenance,
              'cad_to_observation': None if transform is None else transform.matrix.tolist(),
              'observation_to_cad': None if transform is None else transform.inverse().matrix.tolist(),
              'matches': matches, 'unmatched_references': result['unmatched_references'],
              'unmatched_observations': result['unmatched_observations'],
              'candidate_count': result.get('candidate_count'),
              'candidate_rejections': result.get('candidate_rejections'),
              'best_coarse_match_count': result.get('best_coarse_match_count'),
              'center_rank': result.get('center_rank'),
              'hypothesis_count': result.get('hypothesis_count', 0),
              'structural_hypothesis_count': result.get('structural_hypothesis_count', 0),
              'references': references, 'observations': observations}
    np.savez_compressed(path.with_suffix('.npz'), **arrays)
    path.with_suffix('.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


def read_aligned_scene(path):
    """Read interchange data without allowing pickled objects."""
    path = Path(path)
    report = json.loads(path.with_suffix('.json').read_text())
    if report.get('version') != 1:
        raise ValueError('unsupported aligned scene format')
    with np.load(path.with_suffix('.npz'), allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    return report, arrays


def aligned_scene_fingerprint(path):
    """Identify the exact JSON and NPZ payload used by a downstream branch."""
    path = Path(path)
    digest = hashlib.sha256()
    for extension in ('.json', '.npz'):
        with path.with_suffix(extension).open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
    return digest.hexdigest()
