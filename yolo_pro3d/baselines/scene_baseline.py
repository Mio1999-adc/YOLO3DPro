"""Conventional OBB/ICP and voxel proxy on Phase 4 geometry interchange."""
from __future__ import annotations

import numpy as np
from yolo_pro3d.aligned_scene import aligned_scene_fingerprint, read_aligned_scene
from yolo_pro3d.baselines.obb_icp import register
from yolo_pro3d.baselines.voxel_estimator import component_coverage
from yolo_pro3d.schema import CoordinateFrame, CoordinateUnit, RigidTransform
from yolo_pro3d.sddpm.matching import validated_volume


def run_scene(path, *, protocol, voxel_size=.1, distance_threshold=.3, assignment_distance=.15):
    meta, arrays = read_aligned_scene(path)
    if protocol not in ('controlled', 'autonomous') or meta['unit'] != 'm':
        raise ValueError('protocol must be controlled or autonomous and units must be metres')
    refs, volumes = {}, {}
    for item in meta['references']:
        key, identifier = item['array_prefix'], item['id']
        if identifier in refs:
            raise ValueError('duplicate reference component ID')
        refs[identifier] = arrays[key + '_surface_points']
        volumes[identifier] = validated_volume(arrays[key + '_vertices'], arrays[key + '_faces'])
    clouds = [arrays[item['array_prefix'] + '_points'] for item in meta['observations']]
    observed = np.concatenate(clouds) if clouds else np.empty((0, 3))
    source = CoordinateFrame(meta['cad_frame'], CoordinateUnit.METRE)
    target = CoordinateFrame(meta['observation_frame'], CoordinateUnit.METRE)
    if protocol == 'controlled':
        if meta['provenance'] != 'oracle_assisted_controlled_alignment' or meta['status'] != 'CONTROLLED_ALIGNMENT':
            raise ValueError('controlled protocol requires authorized controlled alignment')
        pose = RigidTransform(source, target, meta['cad_to_observation'])
        registration = {'status': 'CONTROLLED', 'valid': True, 'transform': pose.matrix.tolist(), 'provenance': 'oracle_controlled'}
    else:
        result = register(np.concatenate(list(refs.values())), observed, distance_threshold=distance_threshold)
        valid = result['transform'] is not None and result.get('converged', False)
        pose = RigidTransform(source, target, result['transform']) if valid else None
        registration = {key: (value.tolist() if isinstance(value, np.ndarray) else value) for key, value in result.items()}
        registration['valid'] = valid
        registration['provenance'] = 'obb_icp_estimated'
    output = {'method_id': 'obb_icp_voxel', 'sample_id': meta['sample_id'], 'building_id': meta.get('scene_id'),
              'input_fingerprint': aligned_scene_fingerprint(path), 'protocol': protocol,
              'input_provenance': meta['provenance'], 'unit': 'm', 'reference_frame': source.name,
              'observation_frame': target.name, 'registration': registration, 'proxy': None}
    if pose is not None:
        result = component_coverage(refs, pose.inverse().apply(observed), volumes, voxel_size=voxel_size,
                                    assignment_distance=assignment_distance)
        result['assignments'] = result['assignments'].tolist()
        output['proxy'] = result
    return output
