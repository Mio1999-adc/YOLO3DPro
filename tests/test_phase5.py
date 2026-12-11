import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from test_phase4 import make_scene
from yolo_pro3d.aligned_scene import controlled_alignment, write_aligned_scene
from yolo_pro3d.progress.data import collate, components_from_aligned
from yolo_pro3d.progress.model import ProgressModel, progress_loss
from yolo_pro3d.schema import RigidTransform


class ProgressTests(unittest.TestCase):
    def test_controlled_geometry_and_missing_observation(self):
        data, rotation, translation = make_scene()
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = rotation, translation
        transform = RigidTransform(data.references[0].prism.frame, data.observation_frame, matrix)
        aligned = controlled_alignment(data, transform, {'obs0': '0', 'obs1': '1', 'obs2': '2'})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'scene'
            write_aligned_scene(path, data, aligned)
            components = components_from_aligned(path)
        batch = collate(components)
        model = ProgressModel(embedding_dim=16)
        output = model(batch)
        self.assertEqual(output['valid'].tolist(), [True, True, True, False])
        self.assertTrue(torch.all((output['prediction'] >= 0) & (output['prediction'] <= 1)))
        self.assertEqual(components[0]['alignment_provenance'], 'oracle_assisted_controlled_alignment')
        self.assertEqual(len(components[3]['observation']), 0)
        labels = torch.tensor([0., .4, .8, 0.])
        loss = progress_loss(output['prediction'], labels, torch.ones(4, dtype=torch.bool), output['valid'])
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        self.assertGreater(float(model.observation_encoder.points[0].weight.grad.norm()), 0)
        self.assertGreater(float(model.reference_encoder.points[0].weight.grad.norm()), 0)

    def test_pooling_permutation_and_loss(self):
        torch.manual_seed(1)
        model = ProgressModel(embedding_dim=16).eval()
        point = torch.randn(2, 10, 3)
        mask = torch.ones(2, 10, dtype=torch.bool)
        mask[1] = False
        first = model.observation_encoder(point, mask)
        second = model.observation_encoder(point[:, torch.randperm(10)], mask[:, torch.randperm(10)])
        self.assertTrue(torch.allclose(first, second))
        self.assertTrue(torch.equal(first[1], torch.zeros(16)))
        self.assertIsNone(progress_loss(torch.tensor([.3]), torch.tensor([.9]),
                                        torch.tensor([False]), torch.tensor([True])))
        with self.assertRaises(ValueError):
            progress_loss(torch.tensor([.3]), torch.tensor([1.1]), torch.tensor([True]), torch.tensor([True]))

    def test_checkpoint_roundtrip(self):
        model = ProgressModel(embedding_dim=16)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'checkpoint.pt'
            torch.save(model.state_dict(), path)
            restored = ProgressModel(embedding_dim=16)
            restored.load_state_dict(torch.load(path, weights_only=True))
            for left, right in zip(model.parameters(), restored.parameters()):
                self.assertTrue(torch.equal(left, right))

    def test_synthetic_volume_labels_and_occluded_abstention(self):
        import json
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / 'dataset'
            script = Path(__file__).resolve().parents[1] / 'scripts/generate_progress_dataset.py'
            subprocess.run([sys.executable, str(script), '--output-dir', str(root), '--train-scenes', '1',
                            '--val-scenes', '1', '--test-scenes', '1', '--points', '12',
                            '--occlusion-probability', '1'], check=True, capture_output=True)
            splits = json.loads((root / 'splits.json').read_text())
            supervision = json.loads((root / 'supervision.json').read_text())
            scenes = [{supervision[name]['scene_id'] for name in names} for names in splits.values()]
            self.assertFalse(scenes[0] & scenes[1] or scenes[0] & scenes[2] or scenes[1] & scenes[2])
            for name in splits['train']:
                label = supervision[name]
                self.assertEqual(label['basis'], 'constructed_volume_fraction')
                self.assertTrue(0 <= label['progress'] <= 1)
                component = components_from_aligned(root / name)[0]
                self.assertEqual(len(component['observation']), 0)
                self.assertNotIn('progress', component)
