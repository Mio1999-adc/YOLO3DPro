import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import trimesh

from yolo_pro3d.datasets.buildingnet import load_building
from yolo_pro3d.datasets.livingbim import read_segment


class BuildingSourceTests(unittest.TestCase):
    def test_livingbim_segment_preserves_unknown(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'unknown_2.txt'
            path.write_text('1 2 3 100 120 140 -22\n')
            result = read_segment(path)
            self.assertEqual(result['semantic_id'], -1)
            self.assertEqual(result['object_id'], 'unknown_2')
            np.testing.assert_array_equal(result['intensity'], [-22])

    def test_buildingnet_point_face_component_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'extracted/model_data/obj').mkdir(parents=True)
            (root / 'extracted/model_data/point_cloud').mkdir(parents=True)
            cloud = trimesh.points.PointCloud(np.array([[0., 0, 0], [1, 0, 0]]))
            with zipfile.ZipFile(root / 'POINT_CLOUDS.zip', 'w') as z:
                z.writestr('POINT_CLOUDS/sample.ply', cloud.export(file_type='ply'))
            values = [('point_cloud/point_labels.zip', 'point_labels/sample_label.json', json.dumps({'0': 1, '1': 0})),
                      ('point_cloud/point_faceindex.zip', 'point_faceindex/sample.txt', '0\n1\n'),
                      ('obj/faceindex_componentID.zip', 'faceindex_componentID/sample.json', json.dumps({'0': {'0': '2'}, '1': {'1': '3'}})),
                      ('obj/component_labels.zip', 'component_labels/sample_label.json', json.dumps({'2': 1, '3': 0}))]
            for archive, member, value in values:
                with zipfile.ZipFile(root / 'extracted/model_data' / archive, 'w') as z:
                    z.writestr(member, value)
            result = load_building(root, 'sample')
            np.testing.assert_array_equal(result['semantic'], [3, -1])
            np.testing.assert_array_equal(result['instance'], [2, 3])


if __name__ == '__main__':
    unittest.main()
