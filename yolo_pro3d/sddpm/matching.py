"""Aligned point-to-design matching with explicit ambiguity and unmatched states."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from yolo_pro3d.aligned_scene import aligned_scene_fingerprint, read_aligned_scene
from yolo_pro3d.schema import CoordinateFrame, CoordinateUnit, RigidTransform
from .descriptors import DescriptorConfig, local_descriptors
from .completion import linear_completion
from .decomposition import decompose_box, surface_evidence


@dataclass(frozen=True)
class MatchingConfig:
    distance_threshold: float = .15
    coverage_radius: float = .15
    ambiguity_margin: float = .02
    descriptor: DescriptorConfig = DescriptorConfig()
    density_weight: float = .03
    spacing_weight: float = .03
    shape_weight: float = .05
    normal_weight: float = .05

    def __post_init__(self):
        if not np.isfinite([self.distance_threshold, self.coverage_radius, self.ambiguity_margin]).all():
            raise ValueError('matching thresholds must be finite')
        if (self.distance_threshold <= 0 or self.coverage_radius <= 0 or self.ambiguity_margin < 0
                or not np.isfinite([self.density_weight, self.spacing_weight, self.shape_weight, self.normal_weight]).all()
                or min(self.density_weight, self.spacing_weight, self.shape_weight, self.normal_weight) < 0):
            raise ValueError('invalid matching thresholds')



class ReferenceCache:
    """Cache sampled-reference indices and descriptors by content and conventions."""

    def __init__(self):
        self._entries = {}

    def get(self, points, config, frame, unit):
        contiguous = np.ascontiguousarray(points)
        digest = hashlib.sha256(contiguous.tobytes()).hexdigest()
        key = (contiguous.shape, contiguous.dtype.str, digest, config, frame, unit)
        if key not in self._entries:
            self._entries[key] = (cKDTree(contiguous), local_descriptors(contiguous, config))
        return self._entries[key]


def validated_volume(vertices, faces):
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError('reference vertices must be finite [N, 3]')
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu':
        raise ValueError('reference faces must be integer [F, 3]')
    if len(faces) and (np.any(faces < 0) or np.any(faces >= len(vertices))):
        raise ValueError('reference face indices out of bounds')
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if not mesh.is_watertight or not mesh.is_volume or not np.isfinite(mesh.volume) or mesh.volume <= 0:
        return None
    return float(mesh.volume)


def aggregate_components(components):
    """Return conservative volume completion bounds with unknowns in denominator."""
    if not components or any(c['reference_volume'] is None for c in components):
        return {'status': 'INVALID_VOLUME', 'completion': None, 'lower_bound': None, 'upper_bound': None,
                'unknown_volume_fraction': None, 'known_volume_fraction': None}
    volumes = np.array([c['reference_volume'] for c in components], dtype=float)
    if not np.isfinite(volumes).all() or np.any(volumes <= 0):
        raise ValueError('reference volumes must be positive and finite')
    known = np.array([c['estimated_completion'] is not None for c in components])
    fractions = np.array([c['estimated_completion'] if c['estimated_completion'] is not None else 0 for c in components], dtype=float)
    bounds = np.array([c.get('completion_bounds', [c['estimated_completion'], c['estimated_completion']]
                             if c['estimated_completion'] is not None else [0, 1]) for c in components], dtype=float)
    if (not np.isfinite(fractions).all() or not np.isfinite(bounds).all() or np.any(fractions < 0)
            or np.any(fractions > 1) or np.any(bounds < 0) or np.any(bounds > 1)
            or np.any(bounds[:, 0] > bounds[:, 1])
            or np.any(known & ((fractions < bounds[:, 0]) | (fractions > bounds[:, 1])))):
        raise ValueError('invalid component completion or bounds')
    total = volumes.sum()
    lower = float(np.clip(np.dot(volumes, bounds[:, 0]) / total, 0, 1))
    upper = float(np.clip(np.dot(volumes, bounds[:, 1]) / total, 0, 1))
    # The unresolved interval width is retained even when a heuristic point estimate exists.
    unknown = float(np.clip(np.dot(volumes, bounds[:, 1] - bounds[:, 0]) / total, 0, 1))
    return {'status': ('ASSUMPTION_BASED_ESTIMATES' if any(c.get('validity_status') == 'ASSUMPTION_BASED_ESTIMATE' for c in components) else 'COMPLETE') if known.all() else 'UNKNOWN_COMPONENTS',
            'completion': float(np.dot(volumes, fractions) / total) if known.all() else None,
            'lower_bound': lower, 'upper_bound': upper,
            'unknown_volume_fraction': unknown, 'known_volume_fraction': 1 - unknown}


def estimate_scene(path, mode, config=MatchingConfig(), cache=None, construction_assumptions=None):
    """Compute candidate matching and coverage from Phase 4 interchange only."""
    report, arrays = read_aligned_scene(path)
    if mode not in ('CONTROLLED_ORACLE', 'AUTONOMOUS_ESTIMATED'):
        raise ValueError('mode must be CONTROLLED_ORACLE or AUTONOMOUS_ESTIMATED')
    if report['unit'] != 'm':
        raise ValueError('SD-DPM requires metre units')
    controlled = report['provenance'] == 'oracle_assisted_controlled_alignment'
    if controlled != (mode == 'CONTROLLED_ORACLE'):
        raise ValueError('alignment provenance and selected execution mode differ')
    alignment_valid = report['status'] == ('CONTROLLED_ALIGNMENT' if controlled else 'SUCCESS')
    if alignment_valid:
        if report['cad_to_observation'] is None or report['observation_to_cad'] is None:
            raise ValueError('valid alignment requires both transformations')
        source = CoordinateFrame(report['cad_frame'], CoordinateUnit.METRE)
        target = CoordinateFrame(report['observation_frame'], CoordinateUnit.METRE)
        transform = RigidTransform(source, target, report['cad_to_observation'])
        if not np.allclose(transform.inverse().matrix, report['observation_to_cad'], atol=1e-7):
            raise ValueError('alignment inverse does not match the forward transform')
    references = []
    for item in report['references']:
        prefix = item['array_prefix']
        vertices, faces = arrays[prefix + '_vertices'], arrays[prefix + '_faces']
        volume = validated_volume(vertices, faces)
        prism = item.get('aligned_prism')
        points = arrays.get(prefix + '_aligned_surface_points')
        if prism is not None and (prism.get('frame') != report['observation_frame'] or prism.get('unit') != 'm'):
            raise ValueError('reference and observation coordinate frames differ')
        if points is not None and (points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all()):
            raise ValueError('reference surface samples must be nonempty and finite')
        tree, descriptors = None, None
        if points is not None:
            if cache is None:
                tree, descriptors = cKDTree(points), local_descriptors(points, config.descriptor)
            else:
                tree, descriptors = cache.get(points, config.descriptor, report['observation_frame'], report['unit'])
        references.append({'meta': item, 'volume': volume, 'points': points,
                           'tree': tree, 'descriptors': descriptors})
    all_observations = []
    for item in report['observations']:
        if item['prism']['frame'] != report['observation_frame'] or item['prism']['unit'] != 'm':
            raise ValueError('observation prism frame does not match scene frame')
        points = arrays[item['array_prefix'] + '_points']
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError('observation points must be finite [N, 3]')
        all_observations.append(points)
    raw = np.concatenate(all_observations) if all_observations else np.empty((0, 3))
    points = np.unique(raw, axis=0)
    descriptors = local_descriptors(points, config.descriptor)
    assigned = np.full(len(points), -1, dtype=int)
    distances = np.full(len(points), np.inf)
    ambiguous = np.zeros(len(points), dtype=bool)
    contributions = np.zeros((len(points), 5), dtype=float)
    confidence = np.zeros(len(points), dtype=float)
    if alignment_valid:
        for index, point in enumerate(points):
            candidates = []
            for j, ref in enumerate(references):
                prism = ref['meta'].get('aligned_prism')
                if prism is None or ref['tree'] is None:
                    continue
                center = np.asarray(prism['center'])
                radius = np.linalg.norm(prism['dimensions']) / 2 + config.distance_threshold
                if np.linalg.norm(point - center) > radius:
                    continue
                distance, nearest = ref['tree'].query(point)
                distance = float(distance)
                if distance > config.distance_threshold:
                    continue
                ref_desc = ref['descriptors']
                parts = np.zeros(5)
                parts[0] = distance / config.distance_threshold
                if descriptors['valid'][index] and ref_desc['valid'][nearest]:
                    for position, key, weight in ((1, 'normalized_density', config.density_weight),
                                                  (2, 'normalized_spacing', config.spacing_weight)):
                        left = descriptors[key][index]
                        right = ref_desc[key][nearest]
                        if left > 0 and right > 0:
                            parts[position] = weight * min(abs(np.log(left / right)), 2)
                    parts[3] = config.shape_weight * float(np.linalg.norm(descriptors['shape'][index] - ref_desc['shape'][nearest]))
                    parts[4] = config.normal_weight * (1 - abs(float(np.dot(descriptors['normal'][index], ref_desc['normal'][nearest]))))
                candidates.append((float(parts.sum()), j, distance, parts))
            candidates.sort(key=lambda item: (item[0], item[1]))
            if candidates:
                score, selected, distance, parts = candidates[0]
                distances[index] = distance
                contributions[index] = parts
                confidence[index] = float(np.clip(1 - score, 0, 1))
                if score >= 1:
                    continue
                if len(candidates) > 1 and candidates[1][0] - score <= config.ambiguity_margin / config.distance_threshold:
                    ambiguous[index] = True
                else:
                    assigned[index] = selected
    construction_assumptions = {} if construction_assumptions is None else construction_assumptions
    unknown_assumptions = set(construction_assumptions) - {ref['meta']['id'] for ref in references}
    if unknown_assumptions:
        raise ValueError('construction assumptions contain unknown component IDs')
    components = []
    for index, ref in enumerate(references):
        selected = points[assigned == index]
        samples = ref['points']
        covered = 0
        if len(selected) and samples is not None:
            covered = int(np.count_nonzero(cKDTree(selected).query(samples)[0] <= config.coverage_radius))
        coverage = None if samples is None or not len(selected) else covered / len(samples)
        component = {'component_id': ref['meta']['id'], 'semantic_class': ref['meta'].get('semantic_class'),
                           'reference_volume': ref['volume'], 'volume_validity': ref['volume'] is not None,
                           'reference_weight': ref['volume'], 'estimated_completion': None,
                           'observed_coverage': coverage, 'matched_point_count': len(selected),
                           'unique_covered_reference_cells': covered, 'reference_sample_count': 0 if samples is None else len(samples),
                           'matching_confidence': float(np.mean(confidence[assigned == index])) if len(selected) else None, 'visibility_status': 'PARTIAL_OR_UNKNOWN' if len(selected) else 'UNKNOWN',
                           'completion_bounds': [0.0, 1.0], 'validity_status': 'VOLUME_COMPLETION_UNOBSERVABLE',
                           'diagnostic_metadata': {'coverage_basis': 'reference_surface_samples'}}
        category = ref['meta'].get('semantic_class')
        if alignment_valid and category in ('column', 'beam', 'wall', 'slab'):
            try:
                decomposition_mode = 'linear' if category in ('column', 'beam') else 'planar'
                regions = decompose_box(ref['meta']['aligned_prism'], ref['volume'], mode=decomposition_mode)
                component['region_evidence'] = surface_evidence(regions, selected)
            except ValueError:
                component['region_evidence'] = {'status': 'UNSUPPORTED_GEOMETRY'}
        assumption = construction_assumptions.get(ref['meta']['id'])
        if assumption is not None and alignment_valid:
            key = ref['meta']['array_prefix'] + '_aligned_vertices'
            component.update(linear_completion(arrays[key], selected, ref['volume'], ref['meta']['aligned_prism'], assumption))
            component['diagnostic_metadata']['construction_assumption'] = assumption
            component['diagnostic_metadata']['bounds_reliability'] = 'CONSERVATIVE_UNINFORMATIVE'
        components.append(component)
    result = {'sample_id': report['sample_id'], 'input_fingerprint': aligned_scene_fingerprint(path), 'building_id': report.get('scene_id'), 'alignment_mode': mode,
              'alignment_status': report['status'], 'alignment_confidence': report.get('confidence'),
              'observation_frame': report['observation_frame'], 'cad_frame': report['cad_frame'], 'unit': report['unit'],
              'status': ('ESTIMATES_AVAILABLE' if any(c['estimated_completion'] is not None for c in components) else 'COVERAGE_ONLY') if alignment_valid else 'INVALID_ALIGNMENT',
              'components': components, 'global': aggregate_components(components),
              'bounds_reliability': 'CONSERVATIVE_UNINFORMATIVE',
              'observation_count': len(raw), 'unique_point_count': len(points),
              'matched_point_count': int(np.count_nonzero(assigned >= 0)),
              'ambiguous_point_count': int(ambiguous.sum()), 'unmatched_point_count': int(np.count_nonzero((assigned < 0) & ~ambiguous)),
              'descriptor_summary': {'valid_point_count': int(descriptors['valid'].sum()),
                                     'median_density': float(np.median(descriptors['density'])) if len(points) else None,
                                     'median_spacing': float(np.median(descriptors['spacing'])) if len(points) else None},
              'matching_method': 'density_spacing_shape_normal_surface_distance_prototype'}
    return result, {'points': points, 'assigned_reference_index': assigned, 'distance': distances,
                    'ambiguous': ambiguous, 'score_contributions': contributions, 'matching_confidence': confidence, **descriptors}
