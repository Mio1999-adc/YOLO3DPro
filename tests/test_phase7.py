import unittest
from dataclasses import replace

from yolo_pro3d.fusion import BranchEstimate, FusionConfig, fuse


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.ml = BranchEstimate('sample', 'component', .2, True, 'CONTROLLED_ORACLE',
                                 'CONTROLLED_ALIGNMENT', 'scan', reliability=.8, input_fingerprint='a' * 64)
        self.sd = BranchEstimate('sample', 'component', .8, True, 'CONTROLLED_ORACLE',
                                 'CONTROLLED_ALIGNMENT', 'scan', reliability=.2, bounds=(0, 1), input_fingerprint='a' * 64)

    def test_fixed_confidence_and_single_branch(self):
        self.assertAlmostEqual(fuse(self.ml, self.sd)['value'], .5)
        self.assertAlmostEqual(fuse(self.ml, self.sd, FusionConfig(method='confidence'))['value'], .32)
        unavailable = replace(self.sd, value=None, valid=False)
        self.assertFalse(fuse(self.ml, unavailable)['valid'])
        result = fuse(self.ml, unavailable, FusionConfig(allow_single_branch=True))
        self.assertEqual(result['status'], 'DEGRADED')
        self.assertEqual(result['value'], .2)
        self.assertEqual(result['analytical_bounds'], (0, 1))

    def test_alignment_and_disagreement(self):
        ml = replace(self.ml, alignment_mode='AUTONOMOUS_ESTIMATED', alignment_status='LOW_CONFIDENCE')
        sd = replace(self.sd, alignment_mode='AUTONOMOUS_ESTIMATED', alignment_status='LOW_CONFIDENCE')
        self.assertFalse(fuse(ml, sd)['valid'])
        self.assertEqual(fuse(self.ml, self.sd, FusionConfig(max_disagreement=.2))['status'], 'AMBIGUOUS')
        with self.assertRaisesRegex(ValueError, 'frames'):
            fuse(self.ml, replace(self.sd, frame='cad'))

    def test_invalid_reliability_and_interval(self):
        self.assertFalse(fuse(replace(self.ml, reliability=0), replace(self.sd, reliability=0),
                              FusionConfig(method='confidence'))['valid'])
        with self.assertRaises(ValueError):
            replace(self.ml, bounds=(.8, .2))
        with self.assertRaises(ValueError):
            replace(self.sd, value=float('nan'))

    def test_unimodal_modes(self):
        self.assertEqual(fuse(self.ml, self.sd, FusionConfig(method='learned'))['value'], .2)
        self.assertEqual(fuse(self.ml, self.sd, FusionConfig(method='analytical'))['value'], .8)

    def test_assumption_based_analytical_estimate_is_not_promoted(self):
        from yolo_pro3d.fusion.adapters import analytical_estimate
        scene = {'sample_id': 'sample', 'alignment_mode': 'CONTROLLED_ORACLE',
                 'alignment_status': 'CONTROLLED_ALIGNMENT', 'observation_frame': 'scan', 'unit': 'm', 'input_fingerprint': 'a' * 64}
        component = {'component_id': 'component', 'validity_status': 'ASSUMPTION_BASED_ESTIMATE',
                     'estimated_completion': .8, 'completion_bounds': [0, 1], 'matching_confidence': .9}
        record = analytical_estimate(scene, component)
        self.assertFalse(record.valid)
        self.assertFalse(fuse(self.ml, record)['valid'])

    def test_reject_mixed_geometry_and_invalid_boolean(self):
        first = replace(self.ml, input_fingerprint='a' * 64)
        second = replace(self.sd, input_fingerprint='b' * 64)
        with self.assertRaisesRegex(ValueError, 'identity'):
            fuse(first, second)
        with self.assertRaisesRegex(ValueError, 'boolean'):
            replace(self.ml, valid='false')

    def test_actual_serialized_branches_and_input_identity(self):
        import json
        import os
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        import numpy as np
        import torch
        from test_phase4 import make_scene
        from yolo_pro3d.aligned_scene import controlled_alignment, write_aligned_scene
        from yolo_pro3d.progress.model import ProgressModel
        from yolo_pro3d.schema import RigidTransform
        data, rotation, translation = make_scene()
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = rotation, translation
        pose = RigidTransform(data.references[0].prism.frame, data.observation_frame, matrix)
        aligned = controlled_alignment(data, pose, {f'obs{i}': str(i) for i in range(4)})
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / 'scene'
            write_aligned_scene(source, data, aligned)
            checkpoint = folder / 'model.pt'
            model = ProgressModel(embedding_dim=16)
            torch.save({'model_config': {'embedding_dim': 16, 'object_feature_dim': 0},
                        'model': model.state_dict()}, checkpoint)
            learned = folder / 'learned.json'
            subprocess.run([sys.executable, str(root / 'scripts/infer_progress.py'), '--aligned-scene', str(source),
                            '--checkpoint', str(checkpoint), '--output', str(learned)], env=env, check=True, capture_output=True)
            sd = folder / 'analytical'
            subprocess.run([sys.executable, str(root / 'scripts/infer_sddpm.py'), '--aligned-scene', str(source),
                            '--mode', 'CONTROLLED_ORACLE', '--output', str(sd)], env=env, check=True, capture_output=True)
            output = folder / 'fusion.json'
            command = [sys.executable, str(root / 'scripts/fuse_progress.py'), '--learned', str(learned),
                       '--analytical', str(sd.with_suffix('.json')), '--output', str(output), '--allow-single-branch']
            subprocess.run(command, env=env, check=True, capture_output=True)
            result = json.loads(output.read_text())
            self.assertTrue(all(item['status'] == 'DEGRADED' for item in result['components']))
            from yolo_pro3d.progress_pipeline import predict_aligned_scene
            pipeline = predict_aligned_scene(source, checkpoint, alignment_mode='CONTROLLED_ORACLE',
                                             fusion_config=FusionConfig(allow_single_branch=True))
            self.assertTrue(all(item['fused']['status'] == 'DEGRADED' for item in pipeline['components']))
            metadata = json.loads(source.with_suffix('.json').read_text())
            metadata['provenance'] = 'autonomous_alignment'
            metadata['status'] = 'LOW_CONFIDENCE'
            source.with_suffix('.json').write_text(json.dumps(metadata))
            rejected = predict_aligned_scene(source, checkpoint, alignment_mode='AUTONOMOUS_ESTIMATED',
                                             fusion_config=FusionConfig(allow_single_branch=True))
            self.assertTrue(all(not item['fused']['valid'] for item in rejected['components']))
            payload = json.loads(sd.with_suffix('.json').read_text())
            payload['input_fingerprint'] = '0' * 64
            sd.with_suffix('.json').write_text(json.dumps(payload))
            command[command.index('--output') + 1] = str(folder / 'mismatched.json')
            failed = subprocess.run(command, env=env, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn('branch identity', failed.stderr)
