import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

from yolo_pro3d.datasets.bimnet import building_identity, load_native_points
from yolo_pro3d.datasets.splits import validate_building_splits
from yolo_pro3d.manifest import read_manifest


class DatasetIntegrationTests(unittest.TestCase):
    def test_bimnet_format_and_masks(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'scan.txt'
            path.write_text('0 0 0 255 0 0 0\n1 0 0 0 255 0 8\n')
            xyz, rgb, source, mapped = load_native_points(path)
            self.assertEqual(xyz.shape, (2, 3))
            self.assertEqual(rgb.shape, (2, 3))
            self.assertEqual(source.tolist(), [0, 8])
            self.assertEqual(mapped.tolist(), [3, -1])
            path.write_text('0 0 0 0 0 0 14\n')
            with self.assertRaisesRegex(ValueError, '0..13'):
                load_native_points(path)

    def test_floor_leakage(self):
        self.assertEqual(building_identity('7y3_1'), building_identity('7y3_2'))
        with self.assertRaisesRegex(ValueError, 'occurs'):
            validate_building_splits({'train': ['7y3'], 'test': ['7y3']})

    def test_native_manifest_and_evaluator_pose_are_separate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'components').mkdir()
            trimesh.creation.box().export(root / 'components' / 'wall_guid.obj')
            trimesh.creation.box().export(root / 'components' / 'slab_guid.obj')
            (root / 'scan.txt').write_text('0 0 0 255 0 0 0\n1 0 0 0 255 0 8\n')
            np.savetxt(root / 'matrix.txt', np.eye(4))
            script = Path(__file__).resolve().parents[1] / 'scripts/prepare_bimnet.py'
            command = [sys.executable, str(script), '--scan', str(root / 'scan.txt'), '--components',
                       str(root / 'components'), '--scan-id', '7y3_1', '--unit', 'm',
                       '--scan-to-reference', str(root / 'matrix.txt'), '--output-dir', str(root / 'out')]
            subprocess.run(command, check=True, capture_output=True)
            sample = list(read_manifest(root / 'out/manifest.json'))[0]
            self.assertEqual(len(sample.cad.components), 2)
            self.assertEqual({c.component_id for c in sample.cad.components}, {'wall_guid', 'slab_guid'})
            self.assertIsNone(sample.uav_to_cad)
            self.assertIsNone(sample.progress)
            self.assertIsNone(sample.segmentation.instance_ids)
            self.assertEqual(sample.segmentation.class_ids.tolist(), [3, -1])
            evaluation = json.loads((root / 'out/evaluation_transform.json').read_text())
            self.assertEqual(evaluation['source_frame'], 'scan')
            self.assertEqual(evaluation['target_frame'], 'reference')
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            bad_matrix = np.eye(4)
            bad_matrix[0, 0] = 2
            np.savetxt(root / 'matrix.txt', bad_matrix)
            command[-1] = str(root / 'invalid')
            failure = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(failure.returncode, 0)
            self.assertFalse((root / 'invalid').exists())


if __name__ == '__main__':
    unittest.main()
