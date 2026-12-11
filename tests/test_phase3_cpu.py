"""CPU tests for full-rotation geometry, assignment and task heads."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from yolo_pro3d.perception.assignment import assign_targets
from yolo_pro3d.perception.boxes import (decode_boxes, encode_boxes, oriented_iou,
                                         rotation_6d_to_matrix)
from yolo_pro3d.perception.heads import DetectionHead
from yolo_pro3d.perception.losses import discriminative_embedding_loss
from yolo_pro3d.schema import Detection3D


class Level:
    def __init__(self, points, batches, spacing):
        self.points = torch.tensor(points, dtype=torch.float32)
        self.tensor = SimpleNamespace(indices=torch.tensor([[i, 0, 0, j] for j, i in enumerate(batches)], dtype=torch.int32),
                                      features=torch.randn(len(points), 4, requires_grad=True))
        self.effective_spacing = (spacing, spacing)

    def metric_centers(self):
        return self.points


def target(detections, valid=None):
    valid = [True] * len(detections) if valid is None and detections is not None else valid
    return SimpleNamespace(detections=detections, detection_valid=valid)


def box(center=(0, 0, 0), size=(2, 2, 2), class_id=0, orientation=None):
    return Detection3D(None, center, size, class_id=class_id, orientation=orientation)


class PhaseThreeCPUTest(unittest.TestCase):
    def test_box_round_trip_and_rotation(self):
        a = torch.tensor([[1., 2, 3]])
        center = torch.tensor([[1.5, 2, 4]])
        size = torch.tensor([[2., 3, 4]])
        r = torch.tensor([[[0., -1, 0], [1, 0, 0], [0, 0, 1]]])
        packed = encode_boxes(a, torch.tensor([0.5]), center, size, r)
        actual = decode_boxes(a, torch.tensor([0.5]), packed)
        for first, second in zip(actual, (center, size, r)):
            torch.testing.assert_close(first, second)
        degenerate = rotation_6d_to_matrix(torch.zeros(3, 6))
        torch.testing.assert_close(degenerate.transpose(1, 2) @ degenerate, torch.eye(3).repeat(3, 1, 1))
        torch.testing.assert_close(torch.linalg.det(degenerate), torch.ones(3))

    def test_iou_arbitrary_rotation(self):
        identity = np.eye(3)
        self.assertAlmostEqual(oriented_iou([0, 0, 0], [2, 2, 2], identity, [0, 0, 0], [2, 2, 2], identity), 1)
        self.assertEqual(oriented_iou([0, 0, 0], [2, 2, 2], identity, [4, 0, 0], [2, 2, 2], identity), 0)
        self.assertAlmostEqual(oriented_iou([0, 0, 0], [2, 2, 2], identity, [1, 0, 0], [2, 2, 2], identity), 1/3)
        with self.assertRaises(ValueError):
            oriented_iou([0, 0, 0], [0, 2, 2], identity, [0, 0, 0], [2, 2, 2], identity)

    def test_assignment_missing_overlap_fallback_and_isolation(self):
        level = Level([[0.9, 0, 0], [0, 0, 0], [0, 0, 0], [9, 9, 9]], [0, 0, 1, 0], .5)
        result = assign_targets([level], [target([box(), box(center=(20, 0, 0))]), target(None)], 2, max_positive=1)
        self.assertEqual(result.classes.tolist(), [-1, 0, -2, -1])
        self.assertEqual(result.unmatched, ((0, 1),))
        near = assign_targets([Level([[1.1, 0, 0]], [0], .5)], [target([box()])], 2, fallback_distance=1.2)
        self.assertEqual(near.classes.tolist(), [0])
        overlap = assign_targets([Level([[0, 0, 0]], [0], .5)], [target([box(), box()])], 2)
        self.assertEqual(overlap.matched_objects.tolist(), [0])
        self.assertEqual(overlap.unmatched, ((0, 1),))

    def test_head_and_instance_loss_gradients(self):
        levels = [Level([[0, 0, 0]], [0], 1)] * 3
        head = DetectionHead([4, 4, 4], num_classes=2)
        output = head(levels)
        self.assertEqual(output.logits.shape, (3, 2))
        self.assertEqual(output.boxes.shape, (3, 12))
        embeddings = torch.tensor([[0., 0], [0.1, 0], [2., 0], [2.1, 0]], requires_grad=True)
        loss = discriminative_embedding_loss(embeddings, torch.tensor([0, 0, 1, 1]))
        (loss + output.logits.square().mean() + output.boxes.square().mean()).backward()
        self.assertTrue(torch.isfinite(embeddings.grad).all())
        self.assertTrue(all(parameter.grad is not None for parameter in head.parameters()))

    def test_grouping_and_class_aware_nms(self):
        from yolo_pro3d.perception.postprocess import BoxPrediction, group_instances, oriented_nms
        identity = np.eye(3)
        boxes = [BoxPrediction(0, 1, .9, np.zeros(3), np.ones(3), identity),
                 BoxPrediction(0, 1, .8, np.zeros(3), np.ones(3), identity),
                 BoxPrediction(0, 2, .7, np.zeros(3), np.ones(3), identity),
                 BoxPrediction(1, 1, .6, np.zeros(3), np.ones(3), identity)]
        self.assertEqual(oriented_nms(boxes), [0, 2, 3])
        self.assertEqual(oriented_nms(boxes, max_candidates=1), [0, 3])
        points = np.array([[0, 0, 0], [.1, 0, 0], [2, 0, 0], [2.1, 0, 0]])
        embeddings = np.array([[0, 0], [0, 0], [3, 0], [3, 0]])
        result = group_instances(points, np.ones(4), embeddings, np.zeros_like(points), radius=.3)
        np.testing.assert_array_equal(result, [0, 0, 1, 1])

    def test_rotated_iou_and_instance_grouping(self):
        theta = np.pi / 4
        rotation = np.array([[np.cos(theta), -np.sin(theta), 0],
                             [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
        iou = oriented_iou([0, 0, 0], [2, 2, 2], np.eye(3),
                           [0, 0, 0], [2, 2, 2], rotation)
        self.assertAlmostEqual(iou, 2 ** -0.5, places=6)

    def test_unlabeled_classification_ignored_and_zero_supervision(self):
        from yolo_pro3d.perception.losses import multitask_loss
        from yolo_pro3d.perception.heads import DetectionPredictions
        level = Level([[0, 0, 0]], [0], 0.5)
        logits = torch.randn(1, 2, requires_grad=True)
        raw = torch.randn(1, 12, requires_grad=True)
        det = DetectionPredictions((level,), logits, raw, level.points, torch.tensor([.5]), level.tensor.indices)
        predictions = SimpleNamespace(detection=det, points=())
        sample = SimpleNamespace(targets=target(None))
        loss, terms, counts = multitask_loss(predictions, [sample], 2)
        self.assertEqual(float(loss), 0.)
        self.assertEqual(counts["valid_detection"], 0)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_multiscale_size_aware_assignment(self):
        levels = [Level([[0, 0, 0]], [0], .5), Level([[0, 0, 0]], [0], 2.0)]
        result = assign_targets(levels, [target([box(size=(8, 8, 8))])], 2)
        self.assertEqual(result.classes.tolist(), [-1, 0])

    def test_rotated_box_containment_and_invalid_rotation(self):
        theta = np.pi / 2
        rotation = np.array([[np.cos(theta), -np.sin(theta), 0],
                             [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
        level = Level([[0, .8, 0], [.8, 0, 0]], [0, 0], .5)
        result = assign_targets([level], [target([box(size=(2, .5, 1), orientation=rotation)])],
                                2, max_positive=2, fallback_distance=0)
        self.assertEqual(result.classes.tolist(), [0, -1])
        with self.assertRaises(ValueError):
            assign_targets([level], [target([box(orientation=np.diag([1, 1, -1]))])], 2)
