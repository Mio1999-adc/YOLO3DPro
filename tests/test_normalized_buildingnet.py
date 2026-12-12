import unittest

from yolo_pro3d.preprocessing import PreprocessConfig, scale_for, working_frame
from yolo_pro3d.schema import CoordinateFrame, CoordinateUnit


class NormalizedGeometryTests(unittest.TestCase):
    def test_normalized_coordinates_are_never_relabelled_metres(self):
        frame = CoordinateFrame('building', CoordinateUnit.NORMALIZED)
        self.assertEqual(working_frame(frame, PreprocessConfig()), frame)
        self.assertEqual(scale_for(frame, PreprocessConfig()), 1.)

    def test_partial_detection_annotations_do_not_create_background(self):
        from test_phase3_cpu import Level, box, target
        from yolo_pro3d.perception.assignment import assign_targets
        record = target([box()])
        record.detection_complete = False
        result = assign_targets([Level([[0, 0, 0], [10, 0, 0]], [0, 0], .5)], [record], 2, max_positive=1)
        self.assertEqual(result.classes.tolist(), [0, -2])

    def test_checkpoint_geometry_protocol_is_checked(self):
        from types import SimpleNamespace
        from yolo_pro3d.perception.checkpoint import validate_geometry_protocol
        sample = SimpleNamespace(
            cloud=SimpleNamespace(coordinates=SimpleNamespace(model=CoordinateFrame('b', CoordinateUnit.NORMALIZED))),
            voxels=SimpleNamespace(grid=SimpleNamespace(size=0.02)),
        )
        validate_geometry_protocol({'geometry_protocol': {'unit': 'normalized', 'voxel_size': 0.02}}, sample)
        with self.assertRaisesRegex(ValueError, 'geometry protocol'):
            validate_geometry_protocol({'geometry_protocol': {'unit': 'm', 'voxel_size': 0.02}}, sample)
        validate_geometry_protocol({}, sample)


if __name__ == '__main__':
    unittest.main()
