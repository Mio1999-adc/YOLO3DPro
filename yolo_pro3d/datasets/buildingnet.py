"""BuildingNet v1 point labels and face-to-component annotation reader."""
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from trimesh.exchange.ply import load_ply


SOURCE_TO_UNIFIED = {1: 3, 2: 6, 4: 7, 6: 5, 10: 2, 12: 1}


def load_building(root, building_id):
    root = Path(root)
    if not building_id or Path(building_id).name != building_id:
        raise ValueError('building ID must be a single path component')
    annotation_root = root / 'extracted/model_data'
    with zipfile.ZipFile(root / 'POINT_CLOUDS.zip') as archive:
        payload = archive.read(f'POINT_CLOUDS/{building_id}.ply')
    point_cloud = load_ply(io.BytesIO(payload), fix_texture=False, skip_materials=True)
    xyz = np.asarray(point_cloud['vertices'], dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError(f'{building_id}: invalid point coordinates')
    with zipfile.ZipFile(annotation_root / 'point_cloud/point_labels.zip') as archive:
        labels = json.loads(archive.read(f'point_labels/{building_id}_label.json'))
    if set(labels) != {str(index) for index in range(len(xyz))}:
        raise ValueError(f'{building_id}: point labels do not match point indices')
    source = np.asarray([labels[str(index)] for index in range(len(xyz))], dtype=np.int64)
    if np.any((source < 0) | (source > 31)):
        raise ValueError(f'{building_id}: semantic label outside 0..31')
    mapped = np.asarray([SOURCE_TO_UNIFIED.get(int(value), -1) for value in source], dtype=np.int64)
    with zipfile.ZipFile(annotation_root / 'point_cloud/point_faceindex.zip') as archive:
        face_ids = np.loadtxt(io.BytesIO(archive.read(f'point_faceindex/{building_id}.txt')), dtype=np.int64, ndmin=1)
    if face_ids.shape != (len(xyz),) or np.any(face_ids < 0):
        raise ValueError(f'{building_id}: invalid point-to-face indices')
    with zipfile.ZipFile(annotation_root / 'obj/faceindex_componentID.zip') as archive:
        ranges = json.loads(archive.read(f'faceindex_componentID/{building_id}.json'))
    intervals = []
    for first, item in ranges.items():
        if len(item) != 1:
            raise ValueError(f'{building_id}: invalid component interval')
        last, component = next(iter(item.items()))
        intervals.append((int(first), int(last), int(component)))
    intervals.sort()
    starts = np.asarray([entry[0] for entry in intervals])
    ends = np.asarray([entry[1] for entry in intervals])
    ids = np.asarray([entry[2] for entry in intervals])
    if not len(starts) or np.any(ends < starts) or np.any(starts[1:] <= ends[:-1]):
        raise ValueError(f'{building_id}: invalid or overlapping component intervals')
    positions = np.searchsorted(starts, face_ids, side='right') - 1
    if np.any(positions < 0) or np.any(face_ids > ends[positions]):
        raise ValueError(f'{building_id}: point references an unmapped face')
    with zipfile.ZipFile(annotation_root / 'obj/component_labels.zip') as archive:
        components = json.loads(archive.read(f'component_labels/{building_id}_label.json'))
    if not set(map(str, ids)).issubset(components):
        raise ValueError(f'{building_id}: component labels missing for a face interval')
    result = {'xyz': xyz, 'source_semantic': source, 'semantic': mapped,
              'face_id': face_ids, 'instance': ids[positions], 'component_labels': components}
    for source_key, target_key in (('vertex_colors', 'rgb'), ('vertex_normals', 'normals')):
        if point_cloud.get(source_key) is not None:
            values = np.asarray(point_cloud[source_key])
            if values.shape[0] != len(xyz) or values.ndim != 2 or values.shape[1] < 3 or not np.isfinite(values).all():
                raise ValueError(f'{building_id}: invalid {target_key} attributes')
            result[target_key] = values[:, :3]
    return result
