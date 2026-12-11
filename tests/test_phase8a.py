import unittest
import numpy as np
from yolo_pro3d.baselines.obb_icp import oriented_box, register
from yolo_pro3d.baselines.voxel_estimator import component_coverage


class BaselineTests(unittest.TestCase):
    def test_box_and_degeneracy(self):
        points = np.array([[x, y, z] for x in (-1, 1) for y in (-2, 2) for z in (-3, 3)])
        box = oriented_box(points)
        self.assertEqual(box['rank'], 3)
        self.assertAlmostEqual(np.linalg.det(box['rotation']), 1)
        np.testing.assert_allclose(np.sort(box['dimensions']), [2, 4, 6])
        self.assertEqual(box['corners'].shape, (8, 3))
        self.assertTrue(oriented_box(np.zeros((1, 3)))['orientation_ambiguous'])

    def test_empty_and_linear_rejected(self):
        line = np.array([[0., 0, 0], [1, 0, 0], [2, 0, 0]])
        self.assertEqual(register(line, line)['status'], 'INSUFFICIENT_GEOMETRY')
        self.assertEqual(register(np.empty((0, 3)), line)['status'], 'INSUFFICIENT_GEOMETRY')

    def test_unknown_volume_and_duplicate_invariance(self):
        ref = {'a': np.array([[0., 0, 0], [.11, 0, 0]]), 'b': np.array([[2., 0, 0]])}
        volumes = {'a': 1., 'b': 3.}
        one = np.array([[0., 0, 0]])
        result = component_coverage(ref, one, volumes, voxel_size=.1)
        repeated = component_coverage(ref, np.repeat(one, 20, axis=0), volumes, voxel_size=.1)
        self.assertEqual(result['components'], repeated['components'])
        self.assertIsNone(result['building_coverage_proxy'])
        self.assertEqual(result['unknown_components'], ['b'])
        self.assertAlmostEqual(result['known_volume_fraction'], .25)

    def test_near_tied_components_are_ambiguous(self):
        ref = {'a': np.array([[0., 0, 0]]), 'b': np.array([[.01, 0, 0]])}
        result = component_coverage(ref, np.array([[.005, 0, 0]]), {'a': 1., 'b': 1.})
        self.assertEqual(result['ambiguous_points'], 1)
        self.assertEqual(result['unknown_components'], ['a', 'b'])

    def test_paired_regressor_empty_cloud_and_gradients(self):
        import torch
        from types import SimpleNamespace
        from yolo_pro3d.baselines.ptv3_pair import PairedProgressRegressor

        class Backbone(torch.nn.Module):
            def __init__(self, **kwargs):
                super().__init__()
                self.projection = torch.nn.Linear(3, 32)

            def forward(self, inputs):
                return SimpleNamespace(feat=self.projection(inputs['feat']))

        model = PairedProgressRegressor(Backbone, pooling='mean_max')
        points = torch.tensor([[0., 0., 0.], [0.2, 0., 0.], [0., 0.2, 0.]])
        prediction = model(points, points)
        self.assertTrue(0 <= prediction.item() <= 1)
        prediction.backward()
        self.assertIsNotNone(model.backbone.projection.weight.grad)
        with self.assertRaisesRegex(ValueError, 'empty'):
            model(torch.empty((0, 3)), points)
