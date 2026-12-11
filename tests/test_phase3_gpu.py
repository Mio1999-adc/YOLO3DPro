"""Dataset-driven CUDA perception smoke test."""
import os
import unittest
from pathlib import Path

import torch

from yolo_pro3d.manifest import read_manifest
from yolo_pro3d.models.dataset import collate_inference
from yolo_pro3d.pipeline import prepare_sample

DEVICE = os.environ.get("YOLO_PHASE2_TEST_DEVICE")


@unittest.skipUnless(DEVICE and torch.cuda.is_available(), "requires explicit CUDA device and spconv")
class PerceptionGPUTest(unittest.TestCase):
    def test_partial_supervision_modes(self):
        from dataclasses import replace
        from yolo_pro3d.perception.model import YOLOPro3DPerception
        from yolo_pro3d.perception.losses import multitask_loss
        root = Path(__file__).resolve().parent / "fixtures/construction/manifest.json"
        source = next(read_manifest(root))
        variants = [replace(source, segmentation=None), replace(source, detections=None),
                    replace(source, detections=()), replace(source, detections=None, segmentation=None),
                    replace(source, segmentation=replace(source.segmentation, instance_ids=None))]
        for index, original in enumerate(variants):
            sample = prepare_sample(original)
            inputs = collate_inference([sample.inference_inputs()])
            model = YOLOPro3DPerception(inputs.voxels.feature_names, 3, 3, channels=(8, 12, 16, 24),
                                        depths=(1, 1, 1), neck_channels=8, head_width=12).to(DEVICE)
            total, parts, counts = multitask_loss(model(inputs), [sample], 3)
            self.assertTrue(torch.isfinite(total))
            if index == 0:
                self.assertEqual(counts["semantic_points"], 0)
            if index == 1:
                self.assertEqual(counts["valid_detection"], 0)
            if index == 2:
                self.assertEqual(counts["positive"], 0)
            if index == 3:
                self.assertEqual(float(total), 0)
            if index == 4:
                self.assertEqual(counts["instance_points"], 0)
            if index != 3:
                total.backward()
    def test_perception_supervision_removal(self):
        from dataclasses import replace
        from yolo_pro3d.perception.model import YOLOPro3DPerception
        from yolo_pro3d.perception.postprocess import decode_scene
        from yolo_pro3d.models.coordinates import match_features
        import numpy as np
        from yolo_pro3d.schema import RigidTransform
        root = Path(__file__).resolve().parent / "fixtures/construction/manifest.json"
        source = next(read_manifest(root))
        source = replace(source, uav_to_cad=RigidTransform(source.uav.frame, source.cad.frame, np.eye(4)))
        variants = [source, replace(source, detections=None, segmentation=None, progress=None, uav_to_cad=None)]
        inputs = [collate_inference([prepare_sample(item).inference_inputs()]) for item in variants]
        model = YOLOPro3DPerception(inputs[0].voxels.feature_names, 3, 3, channels=(8, 12, 16, 24),
                                    depths=(1, 1, 1), neck_channels=8, head_width=12).to(DEVICE).eval()
        with torch.no_grad():
            first, second = [model(item) for item in inputs]
            scenes = [decode_scene(item, confidence_threshold=.3, max_candidates=12) for item in (first, second)]
        start_a = start_b = 0
        for a, b in zip(first.detection.levels, second.detection.levels):
            count_a, count_b = len(a.tensor.indices), len(b.tensor.indices)
            for name in ("logits", "boxes"):
                left = getattr(first.detection, name)[start_a:start_a + count_a]
                right = getattr(second.detection, name)[start_b:start_b + count_b]
                matched, valid = match_features(b.tensor.indices, right, a.tensor.indices, return_mask=True)
                self.assertTrue(valid.all())
                torch.testing.assert_close(left, matched, rtol=1e-5, atol=1e-6)
            start_a += count_a
            start_b += count_b
        for name in ("semantic_logits", "embeddings", "center_offsets"):
            torch.testing.assert_close(getattr(first.points[0], name), getattr(second.points[0], name))
        np.testing.assert_array_equal(scenes[0].semantic_classes[0], scenes[1].semantic_classes[0])
        np.testing.assert_array_equal(scenes[0].instance_ids[0], scenes[1].instance_ids[0])
        self.assertGreater(len(scenes[0].detections), 0)
        self.assertEqual(len(scenes[0].detections), len(scenes[1].detections))
        for left, right in zip(scenes[0].detections, scenes[1].detections):
            self.assertEqual((left.class_id, left.sample), (right.class_id, right.sample))
            np.testing.assert_allclose(left.center, right.center, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(left.rotation, right.rotation, rtol=1e-5, atol=1e-6)

    def test_checkpoint_and_independent_task_updates(self):
        import io
        from yolo_pro3d.perception.model import YOLOPro3DPerception
        from yolo_pro3d.perception.losses import multitask_loss
        from yolo_pro3d.perception.postprocess import decode_scene
        root = Path(__file__).resolve().parent / "fixtures/construction/manifest.json"
        samples = [prepare_sample(sample) for sample in read_manifest(root)]
        inputs = collate_inference([sample.inference_inputs() for sample in samples])
        config = dict(num_classes=3, semantic_classes=3, channels=(8, 12, 16, 24),
                      depths=(1, 1, 1), neck_channels=8, head_width=12)
        model = YOLOPro3DPerception(inputs.voxels.feature_names, **config).to(DEVICE)
        for active, prefixes in (
            ({"classification", "center", "dimension", "rotation"},
             ("extractor.vfe.", "detection.classifier.", "detection.regressor.")),
            ({"semantic", "instance", "offset"},
             ("extractor.vfe.", "segmentation.refine.", "segmentation.semantic.",
              "segmentation.embedding.", "segmentation.offset.")),
        ):
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
            optimizer.zero_grad(set_to_none=True)
            weights = {name: float(name in active) for name in
                       ("classification", "center", "dimension", "rotation", "semantic", "instance", "offset")}
            loss, _, _ = multitask_loss(model(inputs), samples, 3, weights=weights)
            loss.backward()
            before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
            for prefix in prefixes:
                self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                                    for n, p in model.named_parameters() if n.startswith(prefix)), prefix)
            if "center" in active:
                gradient = model.detection.regressor[-1].weight.grad
                for start, end in ((0, 3), (3, 6), (6, 12)):
                    self.assertGreater(float(gradient[start:end].abs().sum()), 0)
            optimizer.step()
            for prefix in prefixes:
                self.assertTrue(any(not torch.equal(before[n], p.detach()) for n, p in model.named_parameters()
                                    if n.startswith(prefix)), prefix)
        model.eval()
        with torch.no_grad():
            before = model(inputs)
            scene_before = decode_scene(before, confidence_threshold=.3, max_candidates=12)
        buffer = io.BytesIO()
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "config": config, "feature_names": inputs.voxels.feature_names, "step": 2, "epoch": 0}, buffer)
        buffer.seek(0)
        state = torch.load(buffer, map_location=DEVICE, weights_only=True)
        clone = YOLOPro3DPerception(state["feature_names"], **state["config"]).to(DEVICE).eval()
        clone.load_state_dict(state["model"])
        restored_optimizer = torch.optim.AdamW(clone.parameters(), lr=.001)
        restored_optimizer.load_state_dict(state["optimizer"])
        self.assertEqual(state["step"], 2)
        self.assertTrue(restored_optimizer.state)
        with torch.no_grad():
            after = clone(inputs)
            scene_after = decode_scene(after, confidence_threshold=.3, max_candidates=12)
        from yolo_pro3d.models.coordinates import match_features
        # The same sparse coordinate may occur at different feature levels.
        # Match within each level and include its batch index.
        start = 0
        for prior, restored in zip(before.detection.levels, after.detection.levels):
            length = len(prior.tensor.indices)
            aligned, valid = match_features(restored.tensor.indices,
                                            after.detection.logits[start:start + length],
                                            prior.tensor.indices, return_mask=True)
            self.assertTrue(valid.all())
            torch.testing.assert_close(before.detection.logits[start:start + length], aligned)
            aligned = match_features(restored.tensor.indices, after.detection.boxes[start:start + length],
                                     prior.tensor.indices)
            torch.testing.assert_close(before.detection.boxes[start:start + length], aligned)
            start += length
        for left, right in zip(before.points, after.points):
            torch.testing.assert_close(left.semantic_logits, right.semantic_logits)
            torch.testing.assert_close(left.embeddings, right.embeddings)
            torch.testing.assert_close(left.center_offsets, right.center_offsets)
        self.assertEqual(len(scene_before.objects), len(scene_after.objects))
        import numpy as np
        self.assertGreater(len(scene_before.detections), 0)
        self.assertEqual(len(scene_before.detections), len(scene_after.detections))
        for first, second in zip(scene_before.detections, scene_after.detections):
            self.assertEqual((first.sample, first.class_id), (second.sample, second.class_id))
            np.testing.assert_allclose(first.center, second.center, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(first.dimensions, second.dimensions, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(first.rotation, second.rotation, rtol=1e-5, atol=1e-6)
            self.assertAlmostEqual(first.score, second.score, places=5)
        for first, second in zip(scene_before.semantic_classes, scene_after.semantic_classes):
            np.testing.assert_array_equal(first, second)
        for first, second in zip(scene_before.instance_ids, scene_after.instance_ids):
            np.testing.assert_array_equal(first, second)

    def test_joint_training_on_dataset(self):
        from yolo_pro3d.perception.model import YOLOPro3DPerception
        from yolo_pro3d.perception.losses import multitask_loss
        from yolo_pro3d.perception.postprocess import decode_scene
        root = Path(__file__).resolve().parent / "fixtures/construction/manifest.json"
        samples = [prepare_sample(sample) for sample in read_manifest(root)]
        inputs = collate_inference([sample.inference_inputs() for sample in samples])
        model = YOLOPro3DPerception(inputs.voxels.feature_names, 3, 3, channels=(8, 12, 16, 24),
                                    depths=(1, 1, 1), neck_channels=8, head_width=12).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        predicted = model(inputs)
        loss, parts, counts = multitask_loss(predicted, samples, 3)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(counts["positive"], 0)
        self.assertGreater(counts["semantic_points"], 0)
        self.assertGreater(counts["instance_points"], 0)
        parameter = next(model.extractor.vfe.parameters())
        for objective in (parts["classification"] + parts["center"] + parts["dimension"] + parts["rotation"],
                          parts["semantic"] + parts["instance"] + parts["offset"]):
            gradient, = torch.autograd.grad(objective, parameter, retain_graph=True)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(float(gradient.abs().sum()), 0)
        loss.backward()
        for prefix in ("extractor.vfe.", "extractor.stem.", "detection.", "segmentation."):
            self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all()
                                for n, p in model.named_parameters() if n.startswith(prefix)), prefix)
        optimizer.step()
        model.eval()
        with torch.no_grad():
            scene = decode_scene(model(inputs), confidence_threshold=.99)
        self.assertEqual(len(scene.semantic_classes), 2)
        self.assertEqual(len(scene.cad_context), 2)
