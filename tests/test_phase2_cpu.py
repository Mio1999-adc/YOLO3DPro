"""CPU checks for Phase 2 feature contracts and sparse coordinate matching."""
import unittest

import torch

from yolo_pro3d.models.coordinates import fuse_on_target, match_features, validate_coordinates
from yolo_pro3d.models.voxel_encoder import FeatureContract, VoxelFeatureEncoder
from yolo_pro3d.models.dataset import collate_inference
from yolo_pro3d.manifest import read_manifest
from yolo_pro3d.pipeline import prepare_sample
from pathlib import Path


class PhaseTwoCPUTest(unittest.TestCase):
    def test_encoder_shapes_gradients_and_single_voxel(self):
        encoder = VoxelFeatureEncoder(FeatureContract.from_names(("point_count", "red", "has_rgb")))
        for count in (1, 7):
            values = torch.ones(count, 3, requires_grad=True)
            result = encoder(values, ("point_count", "red", "has_rgb"))
            self.assertEqual(result.shape, (count, 32))
            result.square().mean().backward()
            self.assertTrue(torch.isfinite(values.grad).all())
        encoder.eval()
        self.assertTrue(torch.isfinite(encoder(torch.ones(1, 3))).all())

    def test_encoder_invalid_input(self):
        encoder = VoxelFeatureEncoder(FeatureContract.from_names(("x", "y")))
        for data in (torch.empty(0, 2), torch.ones(1, 3), torch.tensor([[float("nan"), 0]])):
            with self.assertRaises(ValueError):
                encoder(data)
        with self.assertRaises(ValueError):
            encoder(torch.ones(1, 2), ("y", "x"))

    def test_match_shuffled_partial_cross_batch_and_gradients(self):
        source = torch.tensor([[0, 1, 2, 3], [1, 1, 2, 3]], dtype=torch.int32)
        target = torch.tensor([[1, 1, 2, 3], [0, 0, 0, 0], [0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.int32)
        features = torch.tensor([[2.0], [5.0]], requires_grad=True)
        result = match_features(source, features, target)
        torch.testing.assert_close(result[:, 0], torch.tensor([5.0, 0.0, 2.0, 2.0]))
        result.sum().backward()
        torch.testing.assert_close(features.grad[:, 0], torch.tensor([2.0, 1.0]))

    def test_dataloader_inference_has_no_supervision(self):
        fixture = Path(__file__).resolve().parent / "fixtures/construction/manifest.json"
        samples = [prepare_sample(sample).inference_inputs() for sample in read_manifest(fixture)]
        loader = torch.utils.data.DataLoader(samples, batch_size=2, collate_fn=collate_inference)
        batch = next(iter(loader))
        self.assertEqual(batch.voxels.batch_size, 2)
        self.assertEqual(len(batch.cad_context), 2)
        self.assertFalse(hasattr(batch, "targets"))
        self.assertFalse(hasattr(batch, "alignment"))

    def test_validate_coordinates(self):
        coords = torch.tensor([[0, 0, 0, 0], [1, 1, 2, 3]], dtype=torch.int32)
        validate_coordinates(coords, (2, 3, 4), 2)
        with self.assertRaises(ValueError):
            validate_coordinates(coords, (1, 3, 4), 2)
        with self.assertRaises(ValueError):
            validate_coordinates(torch.cat((coords, coords[:1])), (2, 3, 4), 2)

    def test_fusion_values_and_gradients(self):
        target = torch.tensor([[0, 1, 2, 3], [1, 1, 2, 3], [0, 0, 0, 0]], dtype=torch.int32)
        source = torch.tensor([[1, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.int32)
        left = torch.tensor([[1.], [2.], [3.]], requires_grad=True)
        right = torch.tensor([[10.], [20.]], requires_grad=True)
        addition = fuse_on_target(target, left, source, right, mode="add")
        torch.testing.assert_close(addition[:, 0], torch.tensor([21., 12., 3.]))
        concatenation = fuse_on_target(target, left, source, right, mode="concat")
        torch.testing.assert_close(concatenation, torch.tensor([[1., 20.], [2., 10.], [3., 0.]]))
        (addition.sum() + concatenation.sum()).backward()
        torch.testing.assert_close(right.grad[:, 0], torch.tensor([2., 2.]))


if __name__ == "__main__":
    unittest.main()


class SpatialInterfaceTest(unittest.TestCase):
    def test_metric_centers_and_reordered_point_features(self):
        import numpy as np
        from types import SimpleNamespace
        from yolo_pro3d.models.feature_interface import FeatureLevel, FeatureOutput
        from yolo_pro3d.preprocessing import PreprocessConfig, preprocess_cloud
        from yolo_pro3d.schema import CoordinateFrame, CoordinateUnit, UAVObservation
        from yolo_pro3d.voxelization import VoxelConfig, voxelize, collate_sparse
        frame = CoordinateFrame("survey", CoordinateUnit.METRE)
        points = np.array([[-1., 0, 0], [float('nan'), 0, 0], [1., 0, 0], [-1., 0, 0]])
        cloud = preprocess_cloud(UAVObservation(Path("scan"), frame, points), PreprocessConfig())
        grid = voxelize(cloud.xyz, VoxelConfig(size=1), frame=cloud.coordinates.model)
        batch = collate_sparse([grid, grid])
        permutation = torch.tensor([3, 1, 0, 2])
        indices = torch.tensor(batch.coordinates, dtype=torch.int32)[permutation]
        features = torch.tensor([[10.], [11.], [20.], [21.]])[permutation]
        tensor = SimpleNamespace(indices=indices, features=features)
        level = FeatureLevel("F0", tensor, 1, batch.spatial_shape, tuple(s.grid for s in batch.samples))
        output = FeatureOutput({"F0": level}, {}, batch, cloud_context=(cloud, cloud))
        np.testing.assert_allclose(level.metric_centers().numpy()[2], [-0.5, 0.5, 0.5])
        first, second = output.point_features(0), output.point_features(1)
        torch.testing.assert_close(first.features[:, 0], torch.tensor([10., 0., 11., 0.]))
        torch.testing.assert_close(second.features[:, 0], torch.tensor([20., 0., 21., 0.]))
        self.assertEqual(first.valid.tolist(), [True, False, True, False])
        coarse = FeatureLevel("F2", tensor, 4, batch.spatial_shape, (grid.grid, grid.grid))
        self.assertEqual(coarse.effective_spacing, (4., 4.))
        np.testing.assert_allclose(coarse.metric_centers().numpy()[1], [7.5, 0.5, 0.5])

    def test_missing_sparse_coordinate_is_masked(self):
        from types import SimpleNamespace
        from yolo_pro3d.models.feature_interface import FeatureLevel, FeatureOutput
        from yolo_pro3d.manifest import read_manifest
        from yolo_pro3d.pipeline import prepare_sample
        from yolo_pro3d.voxelization import collate_sparse
        sample = prepare_sample(next(read_manifest(Path(__file__).parent / "fixtures/construction/manifest.json")))
        batch = collate_sparse([sample.voxels])
        coords = torch.as_tensor(batch.coordinates[:-1], dtype=torch.int32)
        tensor = SimpleNamespace(indices=coords, features=torch.ones((len(coords), 2)))
        level = FeatureLevel("F0", tensor, 1, batch.spatial_shape, (sample.voxels.grid,))
        mapped = FeatureOutput({"F0": level}, {}, batch, cloud_context=(sample.cloud,)).point_features(0)
        self.assertEqual(int(mapped.valid.sum()), len(sample.cloud.xyz) - 1)
