"""Numerical CPU checks for preprocessing, voxelization, targets and alignment."""

import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import trimesh

from yolo_pro3d.alignment import InitialPose, Prism, alignment_diagnostics, prepare_alignment, prism_from_points
from yolo_pro3d.annotations import AnnotationConfig
from yolo_pro3d.manifest import read_manifest
from yolo_pro3d.pipeline import DatasetConfig, prepare_sample, validate_prepared
from yolo_pro3d.preprocessing import PreprocessConfig, geometry_features, preprocess_cloud
from yolo_pro3d.schema import ComponentProgress, CoordinateFrame, CoordinateUnit, RigidTransform, Segmentation3D, UAVObservation
from yolo_pro3d.voxelization import VoxelConfig, collate_sparse, validate_sparse, voxelize

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "tests/fixtures/synthetic/manifest.json"
FRAME = CoordinateFrame("survey", CoordinateUnit.CENTIMETRE)


class PhaseOneTest(unittest.TestCase):
    def cloud(self, points, rgb=None, intensity=None):
        return UAVObservation(Path("fixture"), FRAME, np.asarray(points, dtype=float),
                              None if rgb is None else np.asarray(rgb),
                              None if intensity is None else np.asarray(intensity))

    def test_cleaning_indices_and_attributes(self):
        cloud = self.cloud([[1, 0, 0], [np.nan, 0, 0], [1, 0, 0], [3, 0, 0]],
                           [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]], [1, 2, 3, 4])
        result = preprocess_cloud(cloud)
        np.testing.assert_allclose(result.xyz[:, 0], [0.01, 0.03])
        np.testing.assert_array_equal(result.retained_indices, [0, 3])
        np.testing.assert_array_equal(result.original_to_filtered, [0, -1, -1, 1])
        np.testing.assert_array_equal(result.rgb, [[1, 2, 3], [10, 11, 12]])
        np.testing.assert_array_equal(result.intensity, [1, 4])
        self.assertEqual((result.report.nonfinite_xyz, result.report.duplicates), (1, 1))
        np.testing.assert_allclose(result.coordinates.from_model(result.xyz), [[1, 0, 0], [3, 0, 0]])

    def test_invalid_and_small_cloud(self):
        with self.assertRaisesRegex(ValueError, "no valid points"):
            preprocess_cloud(self.cloud([[np.nan, 0, 0]]))
        with self.assertRaisesRegex(ValueError, "intensity"):
            preprocess_cloud(self.cloud([[0, 0, 0]], intensity=[np.nan]))
        features = geometry_features([[1, 2, 3]], PreprocessConfig(estimate_normals=True, estimate_density=True))
        np.testing.assert_array_equal(features.eigenvalues, [0, 0, 0])
        self.assertFalse(features.normal_valid[0])
        self.assertEqual(features.density[0], 0)

    def test_outlier_and_seeded_downsampling(self):
        points = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [10000, 0, 0]]
        clean = preprocess_cloud(self.cloud(points), PreprocessConfig(outlier_std_ratio=1, neighbors=2))
        self.assertEqual(clean.report.outliers, 1)
        config = PreprocessConfig(remove_duplicates=False, downsample_size=0.1, seed=42)
        first = preprocess_cloud(self.cloud(points), config)
        second = preprocess_cloud(self.cloud(points), config)
        np.testing.assert_array_equal(first.retained_indices, second.retained_indices)
        self.assertEqual(first.report.downsampled, 2)

    def test_transform_composition_and_validation(self):
        a, b, c = (CoordinateFrame(name, CoordinateUnit.METRE) for name in ("a", "b", "c"))
        matrix = np.eye(4)
        matrix[:3, 3] = [1, 2, 3]
        first = RigidTransform(a, b, matrix)
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        matrix2 = np.eye(4)
        matrix2[:3, :3] = rotation
        second = RigidTransform(b, c, matrix2)
        composed = first.then(second)
        np.testing.assert_allclose(composed.apply([[1, 0, 0]]), second.apply(first.apply([[1, 0, 0]])))
        np.testing.assert_allclose(composed.inverse().matrix @ composed.matrix, np.eye(4), atol=1e-8)
        with self.assertRaises(ValueError):
            RigidTransform(a, b, np.diag([2, 1, 1, 1]))
        with self.assertRaises(ValueError):
            second.then(first)

    def test_features_known_pca(self):
        features = geometry_features([[-2, 0, 0], [0, 0, 0], [2, 0, 0]])
        np.testing.assert_array_equal(features.bounds, [[-2, 0, 0], [2, 0, 0]])
        np.testing.assert_array_equal(features.centroid, [0, 0, 0])
        np.testing.assert_allclose(features.eigenvalues, [4, 0, 0])
        np.testing.assert_allclose(np.abs(features.eigenvectors[:, 0]), [1, 0, 0])

    def test_voxel_assignment_order_features_and_batch(self):
        points = [[-1, 0, 0], [-0.1, 0, 0], [0, 0, 0], [1, 0, 0]]
        rgb = [[10, 0, 0], [30, 0, 0], [0, 10, 0], [0, 0, 10]]
        voxels = voxelize(points, VoxelConfig(size=1), rgb=rgb, intensity=[1, 3, 5, 7])
        np.testing.assert_array_equal(voxels.coordinates, [[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 2]])
        np.testing.assert_array_equal(voxels.point_to_voxel, [0, 0, 1, 2])
        np.testing.assert_array_equal(voxels.group_offsets, [0, 2, 3, 4])
        np.testing.assert_array_equal(voxels.grouped_point_indices, [0, 1, 2, 3])
        np.testing.assert_allclose(voxels.features[0, :8], [2, -0.05, -0.5, -0.5, 20, 0, 0, 2])
        np.testing.assert_allclose(voxels.grid.centers(voxels.coordinates[:, 1:]),
                                   [[-0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [1.5, 0.5, 0.5]])
        other = voxelize([[3, 0, 0]], VoxelConfig(size=1))
        batch = collate_sparse([voxels, other])
        self.assertEqual(batch.coordinates.dtype, np.int32)
        self.assertEqual(batch.features.dtype, np.float32)
        self.assertEqual(batch.batch_size, 2)
        self.assertEqual(batch.coordinates[-1, 0], 1)
        self.assertEqual(batch.features.shape[1], 10)
        np.testing.assert_array_equal(voxelize(points[::-1], VoxelConfig(size=1)).coordinates, voxels.coordinates)
        with self.assertRaises(ValueError):
            collate_sparse([voxels, voxelize([[0, 0, 0]], VoxelConfig(size=2))])

    def test_voxel_invalid_bounds_and_empty(self):
        with self.assertRaises(ValueError):
            voxelize([], VoxelConfig())
        with self.assertRaisesRegex(ValueError, "outside"):
            voxelize([[1, 0, 0]], VoxelConfig(size=1, bounds=((0, -1, -1), (1, 1, 1))))

    def test_segmentation_and_progress_targets(self):
        sample, = read_manifest(MANIFEST)
        sample = replace(sample, segmentation=Segmentation3D(np.array([3, 2, -1]), np.array([8, 7, 6])))
        config = DatasetConfig(voxelization=VoxelConfig(size=10),
                               annotations=AnnotationConfig(class_ids={"slab": 1}))
        prepared = prepare_sample(sample, config)
        targets = prepared.targets
        self.assertTrue(targets.detection_valid[0])
        self.assertEqual(int(targets.segmentation.voxel_semantic[0]), 2)
        self.assertEqual(int(targets.segmentation.voxel_instance[0]), 7)
        self.assertEqual(int(targets.progress_valid.sum()), 1)
        self.assertEqual(len(targets.cad_components), 2)
        ignore = prepare_sample(sample, replace(config, annotations=AnnotationConfig(vote_tie="ignore")))
        self.assertEqual(int(ignore.targets.segmentation.voxel_semantic[0]), -1)

    def test_downsample_segmentation_indices(self):
        sample, = read_manifest(MANIFEST)
        config = DatasetConfig(preprocessing=PreprocessConfig(downsample_size=100, seed=3))
        prepared = prepare_sample(sample, config)
        np.testing.assert_array_equal(prepared.targets.segmentation.point_semantic,
                                      sample.segmentation.class_ids[prepared.cloud.retained_indices])

    def test_box_frame_transform_and_validation(self):
        sample, = read_manifest(MANIFEST)
        box = replace(sample.detections[0], frame=sample.cad.frame, center=(0.0, 0.0, 0.0), class_id=2)
        prepared = prepare_sample(replace(sample, detections=(box,)))
        np.testing.assert_allclose(prepared.targets.detections[0].center, [10, 20, 0])
        self.assertTrue(prepared.targets.detection_valid[0])
        for bad in (replace(box, size=(1, -1, 1)), replace(box, orientation=np.diag([1, 1, -1]))):
            with self.assertRaises(ValueError):
                prepare_sample(replace(sample, detections=(bad,)))

    def test_prism_queries_and_transform(self):
        frame = CoordinateFrame("cad", CoordinateUnit.METRE)
        other = CoordinateFrame("other", CoordinateUnit.METRE)
        prism = Prism("box", np.zeros(3), np.array([2, 4, 6]), np.eye(3), frame)
        self.assertEqual(prism.corners().shape, (8, 3))
        np.testing.assert_array_equal(prism.contains([[0, 0, 0], [2, 0, 0]]), [True, False])
        np.testing.assert_allclose(prism.distance([[2, 0, 0]]), [1])
        self.assertEqual(prism.volume, 48)
        matrix = np.eye(4)
        matrix[:3, 3] = [10, 0, 0]
        moved = prism.transformed(RigidTransform(frame, other, matrix))
        np.testing.assert_allclose(moved.center, [10, 0, 0])
        with self.assertRaises(ValueError):
            Prism("bad", np.zeros(3), [-1, 1, 1], np.eye(3), frame)

    def test_symmetric_degenerate_and_open_mesh(self):
        frame = CoordinateFrame("cad", CoordinateUnit.METRE)
        cube = trimesh.creation.box()
        prism = prism_from_points("cube", cube.vertices, frame)
        self.assertTrue(prism.orientation_ambiguous)
        self.assertFalse(prism_from_points("line", [[0, 0, 0], [1, 0, 0]], frame).valid)
        sample, = read_manifest(MANIFEST)
        prepared = prepare_sample(sample)
        self.assertTrue(all(c.volume is None for c in prepared.alignment.components))
        self.assertEqual({c.component_id for c in prepared.alignment.components}, {"slab", "column"})
        self.assertEqual(prepared.alignment.initial_pose.provenance, "metadata")

    def test_diagnostics_and_frames(self):
        cad = CoordinateFrame("cad", CoordinateUnit.METRE)
        scan = CoordinateFrame("scan", CoordinateUnit.METRE)
        matrix = np.eye(4)
        matrix[0, 3] = 2
        transform = RigidTransform(scan, cad, matrix)
        diagnostics = alignment_diagnostics([[2, 0, 0], [3, 0, 0]], [[0, 0, 0], [1, 0, 0]],
                                            cad, scan, transform, 0.01)
        self.assertEqual(diagnostics["chamfer_mean"], 0)
        self.assertEqual(diagnostics["scan_coverage"], 1)
        with self.assertRaises(ValueError):
            alignment_diagnostics([[0, 0, 0]], [[0, 0, 0]], scan, cad, transform, 1)

    def test_semantic_candidate_and_regions(self):
        sample, = read_manifest(MANIFEST)
        prepared = prepare_sample(sample)
        alignment = prepare_alignment(sample.cad, prepared.cad, prepared.cloud,
                                      regions=[("part", [0, 1], "wall")],
                                      semantic_classes={"slab": "slab"})
        slab = next(c for c in alignment.candidates if c.component_id == "slab")
        self.assertFalse(slab.valid)
        self.assertIn("semantic mismatch", slab.rejection_reasons)
        self.assertEqual(alignment.initial_pose.provenance, "unknown")
        np.testing.assert_array_equal(alignment.regions[0].indices, [0, 1])
        by_instance = prepare_alignment(sample.cad, prepared.cad, prepared.cloud,
                                        instance_ids=np.array([1, 1, -1]))
        self.assertEqual(len(by_instance.regions), 1)
        np.testing.assert_array_equal(by_instance.regions[0].indices, [0, 1])

    def test_report_and_multisample(self):
        sample, = read_manifest(MANIFEST)
        first = prepare_sample(sample)
        second = prepare_sample(replace(sample, sample_id="second", segmentation=None, progress=None))
        batch = collate_sparse([first.voxels, second.voxels])
        self.assertEqual(batch.batch_size, 2)
        self.assertFalse(second.targets.progress_valid.any())
        self.assertFalse(second.targets.segmentation.semantic_available)
        with tempfile.TemporaryDirectory() as directory:
            report_path = Path(directory) / "report.json"
            result = subprocess.run([sys.executable, str(ROOT / "scripts/validate_dataset.py"),
                                     "--manifest", str(MANIFEST), "--output-report", str(report_path)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(report_path.read_text())
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["sample_count"], 1)
            self.assertEqual(len(report["samples"][0]["prisms"]), 2)

    def test_construction_fixture_geometry_and_occlusion(self):
        path = ROOT / "tests/fixtures/construction/manifest.json"
        labeled, unlabeled = read_manifest(path)
        self.assertEqual(labeled.uav_to_cad, None)
        result = prepare_sample(labeled)
        by_id = {c.component_id: c for c in result.alignment.components}
        for name, x in (("complete", 0), ("partial", 3), ("unbuilt", 6), ("occluded", 9)):
            self.assertAlmostEqual(by_id[name].centroid[0], x)
            self.assertAlmostEqual(by_id[name].volume, 1)
        progress = {p.component_id: p.fraction for p in labeled.progress}
        self.assertEqual(progress["unbuilt"], 0)
        self.assertEqual(progress["occluded"], 1)
        self.assertIsNone(unlabeled.progress)
        self.assertEqual(result.alignment.initial_pose.provenance, "unknown")
        self.assertFalse(hasattr(result.inference_inputs(), "targets"))
        state = json.loads((path.parent / "state.json").read_text())
        truth = RigidTransform(labeled.uav.frame, labeled.cad.frame,
                               state["scan_to_cad_ground_truth"])
        np.testing.assert_allclose(truth.apply(labeled.uav.xyz)[0], [-0.4, -0.4, 0], atol=1e-8)
        validate_sparse(result.voxels)

    def test_candidate_spatial_filter_requires_pose(self):
        sample, = read_manifest(MANIFEST)
        prepared = prepare_sample(sample)
        with self.assertRaisesRegex(ValueError, "common-frame"):
            prepare_alignment(sample.cad, prepared.cad, prepared.cloud, max_centroid_distance=1)
        result = prepare_alignment(sample.cad, prepared.cad, prepared.cloud,
                                   prepared.alignment.initial_pose, max_centroid_distance=0.01)
        self.assertTrue(all(c.centroid_distance is not None for c in result.candidates))
        self.assertTrue(any("centroid distance exceeds threshold" in c.rejection_reasons
                            for c in result.candidates))

    def test_progress_validation_and_missing(self):
        sample, = read_manifest(MANIFEST)
        for progress in ((ComponentProgress("slab", 1.5),),
                         (ComponentProgress("unknown", 0.2),),
                         (ComponentProgress("slab", 0.1), ComponentProgress("slab", 0.2))):
            with self.assertRaises(ValueError):
                prepare_sample(replace(sample, progress=progress))
        targets = prepare_sample(replace(sample, progress=(ComponentProgress("slab", None),))).targets
        self.assertFalse(targets.progress_valid.any())

    def test_pose_provenance_validation(self):
        frame = CoordinateFrame("frame", CoordinateUnit.METRE)
        identity = RigidTransform(frame, frame, np.eye(4))
        self.assertEqual(InitialPose(identity, "identity").provenance, "identity")
        with self.assertRaises(ValueError):
            InitialPose(identity, "unknown")
        with self.assertRaises(ValueError):
            InitialPose(None, "ground_truth")

    def test_invalid_manifest_produces_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "invalid.json"
            manifest.write_text('{"schema_version": 1, "samples": []}')
            report = root / "report.json"
            result = subprocess.run([sys.executable, str(ROOT / "scripts/validate_dataset.py"),
                                     "--manifest", str(manifest), "--output-report", str(report)],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(json.loads(report.read_text())["status"], "failed")

    def test_sparse_integrity_rejects_duplicate_indices(self):
        grid = voxelize([[0, 0, 0], [1, 0, 0]], VoxelConfig(size=1))
        coordinates = grid.coordinates.copy()
        coordinates[1] = coordinates[0]
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_sparse(replace(grid, coordinates=coordinates))

    def test_cross_stage_mapping_validation(self):
        sample, = read_manifest(MANIFEST)
        prepared = prepare_sample(sample)
        validate_prepared(prepared)
        points = prepared.cloud.xyz.copy()
        points[0, 0] += 5
        with self.assertRaisesRegex(ValueError, "mapping does not match"):
            validate_prepared(replace(prepared, cloud=replace(prepared.cloud, xyz=points)))

    def test_repeated_complete_pipeline_is_deterministic(self):
        first, second = read_manifest(ROOT / "tests/fixtures/construction/manifest.json")
        for sample in (first, second):
            one, two = prepare_sample(sample), prepare_sample(sample)
            np.testing.assert_array_equal(one.cloud.retained_indices, two.cloud.retained_indices)
            np.testing.assert_array_equal(one.voxels.coordinates, two.voxels.coordinates)
            np.testing.assert_array_equal(one.voxels.features, two.voxels.features)
            for a, b in zip(one.alignment.components, two.alignment.components):
                np.testing.assert_allclose(a.surface_points, b.surface_points)

    def test_surface_normals_and_density(self):
        points = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0.4, 0.3, 0]]
        features = geometry_features(points, PreprocessConfig(neighbors=4, estimate_normals=True,
                                                               estimate_density=True))
        self.assertTrue(features.normal_valid.all())
        np.testing.assert_allclose(np.abs(features.normals[:, 2]), 1)
        self.assertTrue(np.all(features.density > 0))

    def test_grid_to_original_frame_and_density_feature(self):
        cloud = preprocess_cloud(self.cloud([[100, 0, 0], [101, 0, 0]]))
        grid = voxelize(cloud.xyz, VoxelConfig(size=0.1, include_density=True), frame=cloud.coordinates.model)
        center_model = grid.grid.centers(grid.coordinates[:, 1:])
        center_original = cloud.coordinates.from_model(center_model)
        np.testing.assert_allclose(center_original[0], [105, 5, 5])
        self.assertEqual(grid.feature_names[-1], "point_density")
        self.assertAlmostEqual(grid.features[0, -1], 2000)

    def test_missing_transform_keeps_cad_box_unaligned(self):
        sample, = read_manifest(MANIFEST)
        box = replace(sample.detections[0], frame=sample.cad.frame, class_id=1)
        result = prepare_sample(replace(sample, detections=(box,), uav_to_cad=None))
        self.assertFalse(result.targets.detection_in_model_frame[0])
        self.assertFalse(result.targets.detection_valid[0])
        self.assertEqual(result.targets.detections[0].frame, sample.cad.frame)


if __name__ == "__main__":
    unittest.main()
