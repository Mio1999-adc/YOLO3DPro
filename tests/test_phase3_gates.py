"""Focused CPU acceptance checks for Phase 3 geometry and supervision."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from yolo_pro3d.perception.boxes import encode_boxes, oriented_iou
from yolo_pro3d.perception.heads import DetectionPredictions, PerceptionPredictions, PointPredictions
from yolo_pro3d.perception.losses import discriminative_embedding_loss
from yolo_pro3d.perception.postprocess import BoxPrediction, decode_scene, group_instances, oriented_nms
from yolo_pro3d.schema import CoordinateFrame, CoordinateUnit


class GeometryGateTests(unittest.TestCase):
    def test_nearly_collinear_rotation_prediction_is_proper(self):
        from yolo_pro3d.perception.boxes import rotation_6d_to_matrix
        values = torch.tensor([[1., 2., 3., 2., 4., 6.0000005],
                               [0., 0., 0., 1e-9, 0., 0.]])
        rotation = rotation_6d_to_matrix(values)
        torch.testing.assert_close(rotation.transpose(1, 2) @ rotation, torch.eye(3).repeat(2, 1, 1),
                                   atol=1e-6, rtol=0)
        torch.testing.assert_close(torch.linalg.det(rotation), torch.ones(2), atol=1e-6, rtol=0)

    def test_scene_disjoint_fixture_integrity(self):
        from pathlib import Path
        from yolo_pro3d.manifest import read_manifest
        from yolo_pro3d.pipeline import prepare_sample
        root = Path(__file__).resolve().parent / "fixtures/perception_scenes"
        train = [prepare_sample(sample) for sample in read_manifest(root / "train.json")]
        heldout = [prepare_sample(sample) for sample in read_manifest(root / "heldout.json")]
        self.assertEqual((len(train), len(heldout)), (4, 2))
        self.assertFalse({sample.original.cad.path for sample in train} &
                         {sample.original.cad.path for sample in heldout})
        for sample in train + heldout:
            self.assertEqual(len(sample.cloud.xyz), 108)
            self.assertEqual(int(sample.targets.progress_valid.sum()), 0)
            self.assertEqual(len(sample.cad.components), 4)
            self.assertEqual(len(sample.targets.detections), 3)
            self.assertTrue(sample.targets.segmentation.instance_available)

    def test_checkpoint_contract_rejects_incompatible_resume(self):
        from yolo_pro3d.perception.checkpoint import validate_checkpoint
        state = {"config": {"num_classes": 3}, "feature_names": ("count", "rgb"),
                 "orientation": "rotation_6d_first_two_columns"}
        validate_checkpoint(state, {"num_classes": 3}, ("count", "rgb"))
        with self.assertRaisesRegex(ValueError, "taxonomy"):
            validate_checkpoint(state, {"num_classes": 2}, ("count", "rgb"))
        with self.assertRaisesRegex(ValueError, "ordering"):
            validate_checkpoint(state, {"num_classes": 3}, ("rgb", "count"))
        with self.assertRaisesRegex(ValueError, "orientation"):
            validate_checkpoint({**state, "orientation": "yaw"}, {"num_classes": 3}, ("count", "rgb"))

    def test_unsupervised_batch_skips_adamw_weight_decay(self):
        from scripts.train_perception import supervised_optimizer_step
        value = torch.nn.Parameter(torch.tensor([1.0]))
        optimizer = torch.optim.AdamW([value], lr=.01, weight_decay=.1)
        counts = {"valid_detection": 0, "semantic_points": 0, "instance_points": 0}
        self.assertFalse(supervised_optimizer_step(value.sum() * 0, optimizer, counts))
        self.assertEqual(float(value), 1.0)
        self.assertFalse(optimizer.state)

    def test_assignment_visibility_distance_and_same_class_conflicts(self):
        from test_phase3_cpu import Level, box, target
        from dataclasses import replace
        from yolo_pro3d.perception.assignment import assign_targets
        level = Level([[0, 0, 0], [2, 0, 0], [10, 0, 0], [0, 0, 0]], [0, 0, 0, 1], .5)
        hidden = replace(box(center=(10, 0, 0)), visibility=0.0)
        sample = target([box(center=(0, 0, 0)), box(center=(2, 0, 0)), hidden])
        result = assign_targets([level], [sample, target([])], 2, max_positive=1, fallback_distance=.2)
        self.assertEqual(result.classes.tolist(), [0, 0, -2, -1])
        self.assertEqual(result.matched_objects.tolist(), [0, 1, -1, -1])
        distant = assign_targets([Level([[1.3, 0, 0]], [0], .5)], [target([box()])], 2,
                                 fallback_distance=.2)
        self.assertEqual(distant.classes.tolist(), [-1])
        self.assertEqual(distant.unmatched, ((0, 0),))
        repeated = assign_targets([level], [sample, target([])], 2, max_positive=1, fallback_distance=.2)
        torch.testing.assert_close(result.classes, repeated.classes)

    def test_arbitrary_rotation_symmetry_and_containment(self):
        from scipy.spatial.transform import Rotation
        r = Rotation.from_euler("xyz", [.3, -.2, .7]).as_matrix()
        s = np.array([3., 2., 1.])
        small = s / 2
        value = oriented_iou([0, 0, 0], s, r, [0, 0, 0], small, r)
        self.assertAlmostEqual(value, .125, places=6)
        reverse = oriented_iou([0, 0, 0], small, r, [0, 0, 0], s, r)
        self.assertAlmostEqual(value, reverse, places=9)
        self.assertAlmostEqual(oriented_iou([0, 0, 0], s, r, [0, 0, 0], s, r @ np.diag([-1, -1, 1])), 1.)

    def test_nms_determinism_empty_and_invalid(self):
        r = np.eye(3)
        def box(score, batch=0, cls=1):
            return BoxPrediction(batch, cls, score, np.zeros(3), np.ones(3), r)
        self.assertEqual(oriented_nms([]), [])
        self.assertEqual(oriented_nms([box(.8), box(.8), box(.7, 1), box(.6, 0, 2)]), [0, 3, 2])
        with self.assertRaises(ValueError):
            oriented_nms([BoxPrediction(0, 1, .8, np.zeros(3), np.array([0, 1, 1]), r)])

    def test_instance_losses_and_same_class_separation(self):
        compact = torch.tensor([[0., 0], [0., 0], [3., 0], [3., 0]], requires_grad=True)
        labels = torch.tensor([0, 0, 1, 1])
        self.assertLess(float(discriminative_embedding_loss(compact, labels)), 1e-8)
        mixed = torch.zeros((4, 2), requires_grad=True)
        self.assertGreater(float(discriminative_embedding_loss(mixed, labels)), .9)
        single = discriminative_embedding_loss(compact[:2], labels[:2])
        self.assertTrue(torch.isfinite(single))
        pts = np.array([[0, 0, 0], [.1, 0, 0], [.2, 0, 0], [.3, 0, 0]])
        emb = np.array([[0, 0], [0, 0], [3, 0], [3, 0]])
        result = group_instances(pts, np.array([1, 1, 1, 1]), emb, np.zeros_like(pts), radius=.25)
        np.testing.assert_array_equal(result, [0, 0, 1, 1])
        np.testing.assert_array_equal(group_instances(np.empty((0, 3)), np.empty(0), np.empty((0, 2)), np.empty((0, 3))), [])

    def test_repeated_instance_ids_are_sample_local(self):
        from test_phase3_cpu import Level, target
        from yolo_pro3d.perception.losses import multitask_loss
        level = Level([[0, 0, 0], [0, 0, 0]], [0, 1], 1)
        det = DetectionPredictions((level,), torch.zeros((2, 2), requires_grad=True), torch.zeros((2, 12)),
                                   level.points, torch.ones(2), level.tensor.indices)
        points, samples = [], []
        for index in range(2):
            embedding = torch.full((2, 2), float(index * 10), requires_grad=True)
            point = PointPredictions(torch.tensor([[0., 2.], [0., 2.]], requires_grad=True), embedding,
                                     torch.zeros((2, 3), requires_grad=True), torch.zeros((2, 3)),
                                     torch.arange(2), index, torch.zeros((2, 1)))
            segmentation = SimpleNamespace(point_semantic=np.array([1, 1]), point_instance=np.array([0, 0]))
            supervision = target(None)
            supervision.segmentation = segmentation
            samples.append(SimpleNamespace(targets=supervision,
                                           cloud=SimpleNamespace(original_to_filtered=np.arange(2))))
            points.append(point)
        total, parts, counts = multitask_loss(PerceptionPredictions(det, tuple(points), None), samples, 2)
        self.assertEqual(float(parts["instance"]), 0.)
        self.assertEqual(counts["instance_points"], 4)
        self.assertTrue(torch.isfinite(total))

    def test_instance_offset_targets_use_observed_centroid(self):
        from test_phase3_cpu import Level, target
        from yolo_pro3d.perception.losses import multitask_loss
        level = Level([[0, 0, 0]], [0], 1)
        detection = DetectionPredictions((level,), torch.zeros((1, 2), requires_grad=True), torch.zeros((1, 12)),
                                         level.points, torch.ones(1), level.tensor.indices)
        observed = torch.tensor([[0., 0, 0], [2., 0, 0]])
        offsets = torch.zeros((2, 3), requires_grad=True)
        points = PointPredictions(torch.zeros((2, 2), requires_grad=True), torch.zeros((2, 2), requires_grad=True),
                                  offsets, observed, torch.arange(2), 0, torch.zeros((2, 1)))
        supervision = target(None)
        supervision.segmentation = SimpleNamespace(point_semantic=np.array([1, 1]), point_instance=np.array([0, 0]))
        sample = SimpleNamespace(targets=supervision, cloud=SimpleNamespace(original_to_filtered=np.arange(2)))
        _, losses, counts = multitask_loss(PerceptionPredictions(detection, (points,), None), [sample], 2)
        self.assertAlmostEqual(float(losses["offset"]), 1 / 6)
        self.assertEqual(counts["instance_points"], 2)
        losses["offset"].backward()
        self.assertGreater(float(offsets.grad.abs().sum()), 0)

    def test_association_and_degenerate_observed_prisms(self):
        anchors = torch.tensor([[0., 0, 0], [3., 0, 0], [9., 0, 0]])
        sizes = torch.tensor([[1., 1, 1]] * 3)
        rotations = torch.eye(3).repeat(3, 1, 1)
        values = encode_boxes(anchors, torch.ones(3), anchors, sizes, rotations)
        detection = DetectionPredictions((), torch.tensor([[-5., 6], [-5., 5], [-5., 4]]), values,
                                         anchors, torch.ones(3), torch.zeros((3, 4), dtype=torch.int32))
        pts = torch.tensor([[0., 0, 0], [.1, 0, 0], [3., 0, 0], [3.1, 0, 0], [6., 0, 0]])
        logits = torch.tensor([[-5., 5]] * 5)
        embeddings = torch.tensor([[0., 0], [0., 0], [2., 0], [2., 0], [4., 0]])
        frame = CoordinateFrame("model", CoordinateUnit.METRE)
        points = PointPredictions(logits, embeddings, torch.zeros_like(pts), pts,
                                  torch.tensor([7, 8, 9, 10, 11]), 0, torch.arange(10.).reshape(5, 2))
        context = SimpleNamespace(cloud_context=(SimpleNamespace(coordinates=SimpleNamespace(model=frame)),),
                                  sample_ids=("sample",), cad_context=None)
        scene = decode_scene(PerceptionPredictions(detection, (points,), context), confidence_threshold=.5,
                             grouping_radius=.25)
        self.assertEqual(len(scene.objects), 3)
        self.assertEqual(len(scene.unmatched_detections), 1)
        self.assertEqual(sum(obj.detection is not None for obj in scene.objects), 2)
        self.assertTrue(all(not obj.prism.valid for obj in scene.objects))
        np.testing.assert_array_equal(scene.objects[0].original_point_indices, [7, 8])
        np.testing.assert_allclose(scene.objects[0].pooled_features, [1, 2, 2, 3])
        self.assertEqual(scene.objects[0].frame, frame)

    def test_conflicting_box_association_preserves_two_matches(self):
        anchors = torch.tensor([[.5, 0, 0], [-.3, 0, 0]])
        sizes = torch.tensor([[2., 1, 1], [.8, 1, 1]])
        values = encode_boxes(anchors, torch.ones(2), anchors, sizes, torch.eye(3).repeat(2, 1, 1))
        detection = DetectionPredictions((), torch.tensor([[-5., 6], [-5., 5]]), values,
                                         anchors, torch.ones(2), torch.zeros((2, 4), dtype=torch.int32))
        pts = torch.tensor([[0., 0, 0], [.1, 0, 0], [1., 0, 0], [1.1, 0, 0]])
        frame = CoordinateFrame("model", CoordinateUnit.METRE)
        points = PointPredictions(torch.tensor([[-5., 5]] * 4), torch.zeros((4, 2)), torch.zeros_like(pts),
                                  pts, torch.arange(4), 0, torch.ones((4, 2)))
        context = SimpleNamespace(cloud_context=(SimpleNamespace(coordinates=SimpleNamespace(model=frame)),),
                                  sample_ids=("sample",), cad_context=None)
        scene = decode_scene(PerceptionPredictions(detection, (points,), context), confidence_threshold=.5,
                             nms_threshold=.9, grouping_radius=.25)
        self.assertEqual(len(scene.objects), 2)
        self.assertEqual(len(scene.unmatched_detections), 0)
        self.assertTrue(all(obj.detection is not None for obj in scene.objects))

    def test_empty_scene_predictions(self):
        detection = DetectionPredictions((), torch.empty((0, 2)), torch.empty((0, 12)),
                                         torch.empty((0, 3)), torch.empty(0), torch.empty((0, 4), dtype=torch.int32))
        points = PointPredictions(torch.empty((0, 2)), torch.empty((0, 3)), torch.empty((0, 3)),
                                  torch.empty((0, 3)), torch.empty(0, dtype=torch.long), 0,
                                  torch.empty((0, 4)))
        context = SimpleNamespace(cloud_context=(), sample_ids=("sample",), cad_context=None)
        scene = decode_scene(PerceptionPredictions(detection, (points,), context))
        self.assertEqual(scene.detections, ())
        self.assertEqual(scene.objects, ())
        self.assertEqual(scene.unmatched_detections, ())
