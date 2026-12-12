import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

from test_phase4 import make_scene
from yolo_pro3d.aligned_scene import controlled_alignment, write_aligned_scene
from yolo_pro3d.schema import RigidTransform
from yolo_pro3d.sddpm.descriptors import DescriptorConfig, local_descriptors
from yolo_pro3d.sddpm.matching import ReferenceCache, aggregate_components, estimate_scene, validated_volume


class DescriptorTests(unittest.TestCase):
    def test_density_spacing_and_degeneracy(self):
        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], float)
        result = local_descriptors(points, DescriptorConfig(radius=1.01, min_neighbors=3))
        self.assertAlmostEqual(result['density'][0], 4 / (4 * np.pi * 1.01 ** 3 / 3))
        self.assertAlmostEqual(result['spacing'][0], 1)
        self.assertAlmostEqual(result['shape'][0, 1], 1)
        self.assertTrue(result['valid'][0])
        empty = local_descriptors(np.empty((0, 3)))
        self.assertEqual(len(empty['density']), 0)
        single = local_descriptors(np.zeros((1, 3)))
        self.assertFalse(single['valid'][0])
        self.assertEqual(single['spacing'][0], 0)

    def test_duplicate_coordinates_do_not_change_descriptors(self):
        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
        config = DescriptorConfig(radius=2, min_neighbors=3)
        a = local_descriptors(points, config)
        b = local_descriptors(np.concatenate((points, points)), config)
        np.testing.assert_allclose(a['density'], b['density'][:4])
        np.testing.assert_allclose(a['spacing'], b['spacing'][:4])

    def test_volume_weighting_and_unknown(self):
        box = trimesh.creation.box(extents=[1, 2, 3])
        self.assertAlmostEqual(validated_volume(box.vertices, box.faces), 6)
        incomplete = aggregate_components([{'reference_volume': 1, 'estimated_completion': .5},
                                           {'reference_volume': 3, 'estimated_completion': None}])
        self.assertEqual(incomplete['completion'], None)
        self.assertAlmostEqual(incomplete['lower_bound'], .125)
        self.assertAlmostEqual(incomplete['upper_bound'], .875)
        self.assertAlmostEqual(incomplete['unknown_volume_fraction'], .75)
        self.assertEqual(aggregate_components([{'reference_volume': None, 'estimated_completion': None}])['status'], 'INVALID_VOLUME')

    def test_controlled_interchange_and_mode_separation(self):
        data, rotation, translation = make_scene()
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = rotation, translation
        pose = RigidTransform(data.references[0].prism.frame, data.observation_frame, matrix)
        result = controlled_alignment(data, pose, {'obs0': '0'})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'scene'
            write_aligned_scene(path, data, result)
            metadata_path = path.with_suffix('.json')
            metadata = json.loads(metadata_path.read_text())
            metadata['references'][0]['semantic_class'] = 'column'
            metadata_path.write_text(json.dumps(metadata))
            result, arrays = estimate_scene(path, 'CONTROLLED_ORACLE')
            self.assertEqual(result['alignment_mode'], 'CONTROLLED_ORACLE')
            cached, _ = estimate_scene(path, 'CONTROLLED_ORACLE', cache=ReferenceCache())
            self.assertEqual(result, cached)
            self.assertEqual(result['status'], 'COVERAGE_ONLY')
            self.assertIsNone(result['global']['completion'])
            self.assertTrue(all(item['estimated_completion'] is None for item in result['components']))
            self.assertEqual(result['unique_point_count'], len(arrays['points']))
            with self.assertRaises(ValueError):
                estimate_scene(path, 'AUTONOMOUS_ESTIMATED')

    def test_obb_icp_and_surface_voxel_coverage(self):
        from yolo_pro3d.baselines.obb_icp import register, voxel_surface_coverage
        rng = np.random.default_rng(32)
        points = rng.normal(size=(100, 3)) * [1, .5, .2]
        rotation = np.array([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])
        shift = np.array([2., -1., .5])
        observed = points @ rotation.T + shift
        output = register(points, observed, distance_threshold=.5)
        self.assertEqual(output['status'], 'ESTIMATED')
        np.testing.assert_allclose(output['transform'][:3, :3], rotation, atol=1e-6)
        np.testing.assert_allclose(output['transform'][:3, 3], shift, atol=1e-6)
        self.assertEqual(voxel_surface_coverage(points, points, .1)['coverage'], 1)
        self.assertIsNone(voxel_surface_coverage(points, np.empty((0, 3)), .1)['coverage'])

    def test_dual_branch_unknown_and_fusion(self):
        from yolo_pro3d.sddpm.results import dual_branch_result
        analytical = {'sample_id': 's', 'alignment_mode': 'CONTROLLED_ORACLE',
                      'alignment_status': 'CONTROLLED_ALIGNMENT', 'alignment_confidence': None,
                      'status': 'COVERAGE_ONLY', 'components': [{'component_id': 'a', 'reference_volume': 2}],
                      'global': {'completion': None, 'lower_bound': 0, 'upper_bound': 1}}
        ml = [{'sample_id': 's', 'cad_component_id': 'a', 'valid': True, 'progress': .5, 'alignment_provenance': 'oracle_assisted_controlled_alignment'}]
        result = dual_branch_result(analytical, ml, alpha=.5)
        self.assertEqual(result['c_hat_ml'], .5)
        self.assertIsNone(result['c_hat_fixed_diagnostic'])
        self.assertEqual(result['global_completion_bounds'], [0, 1])
        with self.assertRaises(ValueError):
            dual_branch_result(analytical, [{'sample_id': 'other', 'cad_component_id': 'a'}])

    def test_constant_section_completion_and_uncertainty(self):
        from yolo_pro3d.alignment import prism_from_points
        from yolo_pro3d.schema import CoordinateFrame, CoordinateUnit
        from yolo_pro3d.sddpm.completion import linear_completion
        mesh = trimesh.creation.box(extents=[.5, .6, 3])
        frame = CoordinateFrame('observed', CoordinateUnit.METRE)
        prism = prism_from_points('column', mesh.vertices, frame)
        metadata = {'dimensions': prism.dimensions.tolist(), 'rotation': prism.rotation.tolist()}
        rng = np.random.default_rng(7)
        for stage in (.1, .25, .5, .75, .9, 1):
            samples = np.column_stack((np.full(1000, .25), rng.uniform(-.3, .3, 1000),
                                       rng.uniform(-1.5, -1.5 + 3 * stage, 1000)))
            assumptions = {'axis': [0, 0, 1], 'frontier_visible': True, 'position_tolerance': .03}
            result = linear_completion(mesh.vertices, samples, mesh.volume, metadata, assumptions)
            self.assertEqual(result['validity_status'], 'ASSUMPTION_BASED_ESTIMATE')
            self.assertLess(abs(result['estimated_completion'] - stage), .05)
            assumptions['frontier_visible'] = False
            uncertain = linear_completion(mesh.vertices, samples, mesh.volume, metadata, assumptions)
            self.assertIsNone(uncertain['estimated_completion'])
            self.assertEqual(uncertain['completion_bounds'], [0., 1.])
            self.assertEqual(uncertain['conditional_completion_bounds'][1], 1)
        empty = linear_completion(mesh.vertices, np.empty((0, 3)), mesh.volume, metadata,
                                  {'axis': [0, 0, 1], 'frontier_visible': True})
        self.assertEqual(empty['completion_bounds'], [0, 1])

    def test_completion_bound_aggregation(self):
        result = aggregate_components([
            {'reference_volume': 2, 'estimated_completion': .5, 'completion_bounds': [.4, .6]},
            {'reference_volume': 1, 'estimated_completion': None, 'completion_bounds': [.3, 1]},
        ])
        self.assertAlmostEqual(result['lower_bound'], 1.1 / 3)
        self.assertAlmostEqual(result['upper_bound'], 2.2 / 3)
        self.assertIsNone(result['completion'])

    def test_building_workload_stages_and_splits(self):
        import json
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'workload'
            script = Path(__file__).resolve().parents[1] / 'scripts/generate_building_workloads.py'
            subprocess.run([sys.executable, str(script), '--output-dir', str(output), '--floors', '2',
                            '--points-per-component', '8', '--noise', '0'], check=True, capture_output=True)
            labels = json.loads((output / 'supervision.json').read_text())
            splits = json.loads((output / 'splits.json').read_text())
            scenes = [{labels[name]['scene_id'] for name in samples} for samples in splits.values()]
            self.assertFalse(scenes[0] & scenes[1] or scenes[0] & scenes[2] or scenes[1] & scenes[2])
            for names in splits.values():
                last = None
                for name in names:
                    record = labels[name]
                    self.assertAlmostEqual(record['requested_completion'], record['completion'])
                    self.assertEqual(len(record['components']), 16)
                    self.assertAlmostEqual(record['completion'], sum(c['volume'] * c['completion']
                        for c in record['components'].values()) / sum(c['volume'] for c in record['components'].values()))
                    if last is not None:
                        self.assertTrue(all(record['components'][key]['completion'] >= last[key]['completion']
                                            for key in last))
                    last = record['components']

    def test_box_decomposition_does_not_turn_surface_support_into_volume(self):
        from yolo_pro3d.alignment import prism_from_points
        from yolo_pro3d.schema import CoordinateFrame, CoordinateUnit
        from yolo_pro3d.sddpm.decomposition import decompose_box, surface_evidence
        mesh = trimesh.creation.box(extents=[4, .2, 3])
        prism = prism_from_points('wall', mesh.vertices, CoordinateFrame('scan', CoordinateUnit.METRE))
        record = {'center': prism.center, 'dimensions': prism.dimensions, 'rotation': prism.rotation,
                  'frame': 'scan', 'unit': 'm'}
        grid = decompose_box(record, mesh.volume, mode='planar', divisions=3)
        self.assertEqual(len(grid['regions']), 9)
        self.assertAlmostEqual(sum(r['reference_volume'] for r in grid['regions']), mesh.volume)
        points = np.repeat([[0., .1, 0.]], 5, axis=0)
        result = surface_evidence(grid, points)
        self.assertEqual(sum(r['surface_point_count'] for r in result['regions']), 1)
        self.assertTrue(all(r['state'] == 'UNKNOWN' for r in result['regions']))
        with self.assertRaisesRegex(ValueError, 'rectangular'):
            decompose_box(record, mesh.volume / 2, mode='planar')

    def test_supervision_file_cannot_change_sddpm_inference(self):
        import json
        data, rotation, translation = make_scene()
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = rotation, translation
        transform = RigidTransform(data.references[0].prism.frame, data.observation_frame, matrix)
        alignment = controlled_alignment(data, transform, {'obs0': '0'})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'scene'
            write_aligned_scene(path, data, alignment)
            labels = Path(folder) / 'supervision.json'
            labels.write_text(json.dumps({'progress': 0, 'visibility': [0], 'ground_truth_pose': matrix.tolist()}))
            first, _ = estimate_scene(path, 'CONTROLLED_ORACLE')
            labels.write_text(json.dumps({'progress': 1, 'visibility': [1], 'ground_truth_pose': (matrix * 2).tolist()}))
            second, _ = estimate_scene(path, 'CONTROLLED_ORACLE')
            self.assertEqual(first, second)
