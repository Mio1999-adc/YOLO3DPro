"""GPU tests run explicitly on hydro1 by setting YOLO_PHASE2_TEST_DEVICE."""
import io
import os
import unittest
from pathlib import Path

import torch

from yolo_pro3d.manifest import read_manifest
from yolo_pro3d.pipeline import prepare_sample
from yolo_pro3d.voxelization import collate_sparse

DEVICE = os.environ.get("YOLO_PHASE2_TEST_DEVICE")
ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(DEVICE and torch.cuda.is_available(), "requires explicit YOLO_PHASE2_TEST_DEVICE and CUDA")
class SparseModelTest(unittest.TestCase):
    def test_dataset_backbones_necks_optimizer_and_checkpoint(self):
        from yolo_pro3d.models.sparse_backbone import YOLOPro3DFeatureExtractor
        samples = [prepare_sample(sample) for sample in read_manifest(ROOT / "tests/fixtures/construction/manifest.json")]
        batch = collate_sparse([sample.voxels for sample in samples])
        for block in ("residual", "csp"):
            for neck in ("none", "fpn", "fpn_pan"):
                with self.subTest(block=block, neck=neck):
                    model = YOLOPro3DFeatureExtractor(batch.feature_names, channels=(8, 12, 16, 24),
                                                      depths=(1, 1, 1), neck_channels=8,
                                                      block_type=block, neck_mode=neck).to(DEVICE)
                    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
                    before = next(model.parameters()).detach().clone()
                    tracked = {name: param.detach().clone() for name, param in model.named_parameters()}
                    output = model(batch, cad_context=tuple(sample.cad for sample in samples))
                    self.assertEqual(set(output.backbone_features), {"F0", "F1", "F2", "F3"})
                    self.assertEqual(set(output.neck_features), set() if neck == "none" else {"P1", "P2", "P3"})
                    self.assertEqual(len(output.cad_context), 2)
                    self.assertFalse(hasattr(output, "targets"))
                    levels = [*output.backbone_features.values(), *output.neck_features.values()]
                    for level in levels:
                        self.assertEqual(level.tensor.indices.device, level.tensor.features.device)
                        self.assertTrue(torch.isfinite(level.tensor.features).all())
                    sum(level.tensor.features.square().mean() for level in levels).backward()
                    for name, param in model.named_parameters():
                        self.assertIsNotNone(param.grad, name)
                        self.assertTrue(torch.isfinite(param.grad).all(), name)
                    optimizer.step()
                    self.assertFalse(torch.equal(before, next(model.parameters()).detach()))
                    groups = ["vfe.", "stem.", "down.", "stages."]
                    if neck != "none":
                        groups.extend(["lateral.", "fpn."])
                    if neck == "fpn_pan":
                        groups.extend(["pan_down.", "pan."])
                    for prefix in groups:
                        self.assertTrue(any(not torch.equal(tracked[name], param.detach())
                                            for name, param in model.named_parameters()
                                            if name.startswith(prefix)), prefix)
                    saved = io.BytesIO()
                    torch.save(model.state_dict(), saved)
                    saved.seek(0)
                    clone = YOLOPro3DFeatureExtractor(batch.feature_names, channels=(8, 12, 16, 24),
                                                      depths=(1, 1, 1), neck_channels=8,
                                                      block_type=block, neck_mode=neck).to(DEVICE)
                    clone.load_state_dict(torch.load(saved, map_location=DEVICE, weights_only=True))
                    model.eval()
                    clone.eval()
                    with torch.no_grad():
                        expected = model(batch).backbone_features["F0"].tensor
                        actual = clone(batch).backbone_features["F0"].tensor
                    from yolo_pro3d.models.coordinates import match_features
                    aligned, valid = match_features(actual.indices, actual.features, expected.indices,
                                                    return_mask=True)
                    self.assertTrue(valid.all())
                    torch.testing.assert_close(aligned, expected.features, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(DEVICE and torch.cuda.is_available(), "requires explicit YOLO_PHASE2_TEST_DEVICE and CUDA")
class SparseIntegrationTest(unittest.TestCase):
    def test_sparse_blocks_and_odd_spatial_shape(self):
        import spconv.pytorch as spconv
        from yolo_pro3d.models.sparse_backbone import SubMConvBlock, SparseResidualBlock, SparseCSPBlock, SparseDownsampleBlock
        torch.cuda.set_device(DEVICE)
        indices = torch.tensor([[0, 0, 0, 0], [0, 2, 4, 6], [1, 1, 2, 3]],
                               dtype=torch.int32, device=DEVICE)
        inputs = torch.randn(3, 4, device=DEVICE, requires_grad=True)
        tensor = spconv.SparseConvTensor(inputs, indices, [3, 5, 7], 2)
        submanifold = SubMConvBlock(4, 4, "unit_subm").to(DEVICE)(tensor)
        self.assertTrue(torch.equal(submanifold.indices, indices))
        projected = SparseResidualBlock(4, 6, "unit_residual").to(DEVICE)(submanifold)
        self.assertEqual(projected.features.shape, (3, 6))
        self.assertTrue(torch.equal(projected.indices, indices))
        csp = SparseCSPBlock(6, "unit_csp").to(DEVICE)(projected)
        self.assertTrue(torch.equal(csp.indices, indices))
        coarse = SparseDownsampleBlock(6, 8, "unit_down").to(DEVICE)(csp)
        self.assertEqual(tuple(coarse.spatial_shape), (2, 3, 4))
        coarse.features.square().mean().backward()
        self.assertIsNotNone(inputs.grad)
        self.assertTrue(torch.isfinite(inputs.grad).all())

    def test_supervision_independence_and_point_mapping(self):
        from dataclasses import replace
        from yolo_pro3d.models.dataset import collate_inference
        from yolo_pro3d.models.sparse_backbone import YOLOPro3DFeatureExtractor
        from yolo_pro3d.schema import RigidTransform
        import numpy as np
        source = next(read_manifest(ROOT / "tests/fixtures/construction/manifest.json"))
        source = replace(source, uav_to_cad=RigidTransform(source.uav.frame, source.cad.frame, np.eye(4)))
        stripped = replace(source, detections=None, segmentation=None, progress=None, uav_to_cad=None)
        prepared = [prepare_sample(item) for item in (source, stripped)]
        inputs = [collate_inference([item.inference_inputs()]) for item in prepared]
        model = YOLOPro3DFeatureExtractor(inputs[0].voxels.feature_names, channels=(8, 12, 16, 24),
                                           depths=(1, 1, 1), neck_channels=8).to(DEVICE).eval()
        with torch.no_grad():
            outputs = [model(item) for item in inputs]
        from yolo_pro3d.models.coordinates import match_features
        levels_a = {**outputs[0].backbone_features, **outputs[0].neck_features}
        levels_b = {**outputs[1].backbone_features, **outputs[1].neck_features}
        for name in ("F0", "F1", "F2", "F3", "P1", "P2", "P3"):
            first = levels_a[name].tensor
            second = levels_b[name].tensor
            aligned, mask = match_features(second.indices, second.features, first.indices, return_mask=True)
            self.assertTrue(mask.all())
            self.assertEqual(len(first.indices), len(second.indices))
            torch.testing.assert_close(first.features, aligned, rtol=1e-5, atol=1e-6)
        points = outputs[0].point_features(0)
        self.assertTrue(points.valid.all())
        self.assertEqual(len(points.features), len(source.uav.xyz))
        self.assertEqual(len(outputs[0].cad_geometry[0]), 4)
        self.assertTrue(torch.isfinite(outputs[0].backbone_features["F0"].metric_centers()).all())

    def test_odd_non_cubic_shape_and_batch_isolation(self):
        from dataclasses import replace
        import numpy as np
        from yolo_pro3d.models.coordinates import match_features
        from yolo_pro3d.models.sparse_backbone import YOLOPro3DFeatureExtractor
        from yolo_pro3d.voxelization import VoxelConfig, voxelize
        first = voxelize([[0, 0, 0], [4, 2, 0], [2, 1, 0]], VoxelConfig(size=1))
        second = voxelize([[0, 0, 0], [6, 4, 2]], VoxelConfig(size=1))
        batch = collate_sparse([first, second])
        self.assertEqual(batch.spatial_shape, (3, 5, 7))
        single = replace(collate_sparse([first]), spatial_shape=batch.spatial_shape)
        model = YOLOPro3DFeatureExtractor(batch.feature_names, channels=(8, 12, 16, 24),
                                           depths=(1, 1, 1), neck_channels=8).to(DEVICE).eval()
        with torch.no_grad():
            a, b = model(batch), model(single)
        all_a = {**a.backbone_features, **a.neck_features}
        all_b = {**b.backbone_features, **b.neck_features}
        for name in ("F0", "F1", "F2", "F3", "P1", "P2", "P3"):
            mixed = all_a[name].tensor
            isolated = all_b[name].tensor
            mask = mixed.indices[:, 0] == 0
            aligned, found = match_features(mixed.indices[mask], mixed.features[mask], isolated.indices,
                                             return_mask=True)
            self.assertTrue(found.all())
            self.assertEqual(int(mask.sum()), len(isolated.indices))
            torch.testing.assert_close(aligned, isolated.features, rtol=1e-5, atol=1e-6)
        self.assertEqual(a.backbone_features["F1"].spatial_shape, (2, 3, 4))
