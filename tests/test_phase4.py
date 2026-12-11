import numpy as np
import unittest

from yolo_pro3d.alignment import ComponentGeometry, prism_from_points
from yolo_pro3d.registration import AlignmentInput, ObservedComponent, RegistrationConfig, align, dimension_cost, signed_permutations
from yolo_pro3d.schema import CoordinateFrame, CoordinateUnit


def make_scene():
    cad = CoordinateFrame('cad', CoordinateUnit.METRE)
    obs = CoordinateFrame('scan', CoordinateUnit.METRE)
    rng = np.random.default_rng(4)
    references, observations = [], []
    rotation = np.array([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]])
    translation = np.array([1., -2., 3.])
    for index, center in enumerate(([0, 0, 0], [2, 0, 0], [0, 3, 0], [1, 1, 2])):
        points = rng.uniform(-.25, .25, (80, 3)) * [1, 2, 3] + center
        prism = prism_from_points(str(index), points, cad)
        references.append(ComponentGeometry(str(index), points, np.empty((0, 3), dtype=int), None,
                                            prism, points.mean(axis=0), 1., None, points, False,
                                            semantic_class=str(index)))
        transformed = points @ rotation.T + translation
        observations.append(ObservedComponent('obs' + str(index), transformed, obs, semantic_class=str(index)))
    return AlignmentInput('sample', tuple(references), tuple(observations), obs, 'controlled_geometry'), rotation, translation


class Phase4Tests(unittest.TestCase):
    def test_rotations_are_proper(self):
        matrices = signed_permutations()
        assert len(matrices) == 24
        assert all(np.isclose(np.linalg.det(m), 1) and np.allclose(m.T @ m, np.eye(3)) for m in matrices)


    def test_autonomous_rigid_alignment(self):
        data, rotation, translation = make_scene()
        result = align(data, RegistrationConfig(distance_threshold=.1))
        assert result['status'] in ('LOW_CONFIDENCE', 'AMBIGUOUS')
        assert len(result['matches']) == 4
        assert np.allclose(result['transform'].matrix[:3, :3], rotation, atol=1e-5)
        assert np.allclose(result['transform'].matrix[:3, 3], translation, atol=1e-5)
        assert all(np.allclose(m['aligned_prism'].dimensions, m['reference'].prism.dimensions) for m in result['matches'])


    def test_insufficient_and_partial_dimensions(self):
        data, _, _ = make_scene()
        result = align(AlignmentInput(data.sample_id, data.references, data.observations[:1], data.observation_frame, data.mode))
        assert result['status'] == 'INSUFFICIENT_GEOMETRY'
        assert result['transform'] is None
        assert dimension_cost(data.references[0].prism, data.observations[0].prism) < 1e-6


    def test_invalid_inputs(self):
        data, _, _ = make_scene()
        with self.assertRaisesRegex(ValueError, 'confidence'):
            ObservedComponent('bad', np.ones((3, 3)), data.observation_frame, confidence=2)
        with self.assertRaisesRegex(ValueError, 'unique'):
            AlignmentInput('sample', data.references, data.observations * 2, data.observation_frame, data.mode)

    def test_controlled_and_autonomous_serialization(self):
        import tempfile
        from pathlib import Path
        from yolo_pro3d.aligned_scene import controlled_alignment, read_aligned_scene, write_aligned_scene
        from yolo_pro3d.schema import RigidTransform
        data, rotation, translation = make_scene()
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = rotation, translation
        transform = RigidTransform(data.references[0].prism.frame, data.observation_frame, matrix)
        pairs = {f'obs{i}': str(i) for i in range(3)}
        oracle = controlled_alignment(data, transform, pairs)
        autonomous = align(data, RegistrationConfig(distance_threshold=.1))
        with tempfile.TemporaryDirectory() as folder:
            for name, result in [('controlled', oracle), ('autonomous', autonomous)]:
                path = Path(folder) / name
                write_aligned_scene(path, data, result)
                report, arrays = read_aligned_scene(path)
                self.assertEqual(len(report['references']), 4)
                self.assertEqual(len(report['observations']), 4)
                self.assertTrue(np.allclose(report['cad_to_observation'], matrix))
                self.assertTrue(np.allclose(arrays['reference_0_aligned_vertices'],
                                            transform.apply(data.references[0].vertices)))
                if name == 'controlled':
                    self.assertEqual(report['provenance'], 'oracle_assisted_controlled_alignment')
                    self.assertEqual(report['unmatched_references'], ['3'])
                    self.assertEqual(report['unmatched_observations'], ['obs3'])
                else:
                    self.assertEqual(report['provenance'], 'autonomous_alignment')

    def test_controlled_mode_rejects_learned_inputs(self):
        from yolo_pro3d.aligned_scene import controlled_alignment
        from yolo_pro3d.schema import RigidTransform
        data, _, _ = make_scene()
        learned = AlignmentInput(data.sample_id, data.references, data.observations,
                                 data.observation_frame, 'learned_perception')
        transform = RigidTransform(data.references[0].prism.frame, data.observation_frame, np.eye(4))
        with self.assertRaisesRegex(ValueError, 'controlled geometry'):
            controlled_alignment(learned, transform, {})

    def test_observation_ids_do_not_determine_correspondence(self):
        data, _, _ = make_scene()
        renamed = tuple(ObservedComponent('changed-' + item.component_id, item.points, item.frame,
                                          semantic_class=item.semantic_class, confidence=item.confidence)
                        for item in data.observations)
        second = AlignmentInput(data.sample_id, data.references, renamed, data.observation_frame, data.mode)
        first_result = align(data, RegistrationConfig(distance_threshold=.1))
        second_result = align(second, RegistrationConfig(distance_threshold=.1))
        self.assertEqual(first_result['status'], second_result['status'])
        self.assertTrue(np.allclose(first_result['transform'].matrix, second_result['transform'].matrix))
        self.assertEqual([m['cad_component_id'] for m in first_result['matches']],
                         [m['cad_component_id'] for m in second_result['matches']])

    def test_partial_noisy_geometry_with_missing_and_false_components(self):
        data, rotation, translation = make_scene()
        rng = np.random.default_rng(113)
        partial = []
        for item in data.observations[:3]:
            points = item.points[:60] + rng.normal(0, 0.001, (60, 3))
            partial.append(ObservedComponent(item.component_id, points, item.frame,
                                              semantic_class=item.semantic_class))
        partial.append(ObservedComponent('false', rng.normal(20, .1, (40, 3)), data.observation_frame,
                                          semantic_class='unknown'))
        scenario = AlignmentInput(data.sample_id, data.references, tuple(partial), data.observation_frame, data.mode)
        result = align(scenario, RegistrationConfig(distance_threshold=.1))
        self.assertIn(result['status'], ('LOW_CONFIDENCE', 'AMBIGUOUS'))
        self.assertEqual(len(result['matches']), 3)
        self.assertIn('false', result['unmatched_observations'])
        self.assertIn('3', result['unmatched_references'])
        self.assertTrue(np.allclose(result['transform'].matrix[:3, :3], rotation, atol=.03))
        self.assertTrue(np.allclose(result['transform'].matrix[:3, 3], translation, atol=.05))

    def test_supervision_changes_do_not_change_geometry_alignment(self):
        from dataclasses import replace
        from pathlib import Path
        from yolo_pro3d.manifest import read_manifest
        from yolo_pro3d.pipeline import prepare_sample
        fixture = Path(__file__).parent / 'fixtures/perception_scenes/heldout.json'
        original = next(read_manifest(fixture))
        prepared = prepare_sample(original)
        instances = prepared.targets.segmentation.point_instance
        observations = tuple(ObservedComponent(str(value), prepared.cloud.xyz[instances == value],
                                                prepared.cloud.coordinates.model)
                             for value in np.unique(instances) if value >= 0)
        from yolo_pro3d.schema import RigidTransform
        altered_pose = np.eye(4)
        altered_pose[:3, 3] = [7, -3, 2]
        redacted = replace(original, uav_to_cad=RigidTransform(original.uav.frame, original.cad.frame, altered_pose),
                           detections=None, segmentation=None, progress=None)
        clean = prepare_sample(redacted)
        first = AlignmentInput(original.sample_id, prepared.alignment.components, observations,
                               prepared.cloud.coordinates.model, 'controlled_geometry')
        second = AlignmentInput(original.sample_id, clean.alignment.components, observations,
                                clean.cloud.coordinates.model, 'controlled_geometry')
        first_result, second_result = align(first), align(second)
        self.assertEqual(first_result['status'], second_result['status'])
        self.assertEqual([(m['observation_id'], m['cad_component_id']) for m in first_result['matches']],
                         [(m['observation_id'], m['cad_component_id']) for m in second_result['matches']])
        if first_result['transform'] is None:
            self.assertIsNone(second_result['transform'])
        else:
            self.assertTrue(np.allclose(first_result['transform'].matrix, second_result['transform'].matrix))
