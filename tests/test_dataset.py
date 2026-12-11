"""Synthetic CPU coverage for the Phase 1 dataset boundary."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh

from yolo_pro3d.loaders import load_cad, load_uav
from yolo_pro3d.manifest import read_manifest
from yolo_pro3d.schema import CoordinateFrame, CoordinateUnit


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "synthetic"
FRAME = CoordinateFrame("native", CoordinateUnit.METRE)


class DatasetTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def write(self, name, content):
        path = self.directory / name
        path.write_text(content, encoding="utf-8")
        return path

    def fixture_document(self):
        return json.loads((FIXTURE / "manifest.json").read_text(encoding="utf-8"))

    def read_document(self, document):
        manifest = self.write("manifest.json", json.dumps(document))
        return tuple(read_manifest(manifest, FIXTURE))

    def test_cad_individual_mesh_in_stl_and_ply(self):
        mesh = trimesh.creation.box()
        for suffix in ("stl", "ply"):
            with self.subTest(suffix=suffix):
                path = self.directory / f"widget.{suffix}"
                mesh.export(path)
                design = load_cad(path, FRAME)
                self.assertEqual(len(design.components), 1)
                component = design.components[0]
                self.assertEqual(component.component_id, "widget")
                self.assertIsNone(component.local_to_cad)
                np.testing.assert_allclose(component.mesh.bounds, mesh.bounds)

    def test_obj_object_and_group_ids(self):
        content = (FIXTURE / "design.obj").read_text(encoding="utf-8")
        for source in (content, content.replace("\no ", "\ng ")):
            with self.subTest(source=source):
                asset = load_cad(self.write("design.obj", source), FRAME)
                self.assertEqual({item.component_id for item in asset.components}, {"slab", "column"})
        asset = load_cad(self.write("different_filename.obj", content.split("o column")[0]), FRAME)
        self.assertEqual(asset.components[0].component_id, "slab")

    def test_glb_retains_geometry_instances_and_hierarchical_transforms(self):
        scene = trimesh.Scene()
        mesh = trimesh.creation.box()
        parent_pose = trimesh.transformations.translation_matrix([7, 0, 0])
        child_pose = trimesh.transformations.translation_matrix([0, 3, 0])
        scene.graph.update(frame_to="parent", frame_from=scene.graph.base_frame, matrix=parent_pose)
        scene.add_geometry(mesh, geom_name="beam", node_name="beam_a", parent_node_name="parent",
                           transform=child_pose)
        scene.graph.update(frame_to="beam_b", frame_from=scene.graph.base_frame, geometry="beam",
                           matrix=np.diag([2, 2, 2, 1]))
        path = self.directory / "scene.glb"
        scene.export(path)
        design = load_cad(path, FRAME)
        a, b = sorted(design.components, key=lambda item: item.component_id)
        self.assertEqual((a.component_id, b.component_id), ("beam_a", "beam_b"))
        self.assertIn("parent", a.scene_hierarchy)
        self.assertEqual(a.geometry_id, b.geometry_id)
        np.testing.assert_allclose(a.local_to_cad, parent_pose @ child_pose)
        np.testing.assert_allclose(b.local_to_cad, np.diag([2, 2, 2, 1]))
        np.testing.assert_allclose(a.mesh.bounds, mesh.bounds)

    def test_invalid_cad(self):
        with self.assertRaisesRegex(ValueError, "unsupported format"):
            load_cad(self.directory / "design.step", FRAME)
        path = self.write("flat.obj", "v 0 0 0\nv 1 0 0\nv 2 0 0\nf 1 2 3\n")
        with self.assertRaisesRegex(ValueError, "flat.obj.*degenerate triangle"):
            load_cad(path, FRAME)
        path = self.write("points.obj", "v 0 0 0\nv 1 0 0\n")
        with self.assertRaisesRegex(ValueError, "points.obj.*mesh"):
            load_cad(path, FRAME)

    def test_text_clouds(self):
        csv = load_uav(FIXTURE / "scan.csv", FRAME)
        self.assertIs(csv.frame, FRAME)
        np.testing.assert_array_equal(csv.xyz[0], [10, 20, 0])
        np.testing.assert_array_equal(csv.rgb, np.eye(3) * 255)
        np.testing.assert_array_equal(csv.bounds, [[10, 20, 0], [11, 21, 1]])
        xyz = load_uav(self.write("scan.xyz", "# header\n0  1  2\n3\t4\t5\n"), FRAME)
        self.assertIsNone(xyz.rgb)
        np.testing.assert_array_equal(xyz.xyz, [[0, 1, 2], [3, 4, 5]])

    def test_ply_clouds(self):
        points = [[1, 2, 3], [4, 5, 6]]
        colors = [[100, 20, 30, 255], [40, 60, 50, 255]]
        path = self.directory / "colored.ply"
        trimesh.points.PointCloud(points, colors=colors).export(path)
        cloud = load_uav(path, FRAME)
        np.testing.assert_array_equal(cloud.xyz, points)
        np.testing.assert_array_equal(cloud.rgb, np.asarray(colors)[:, :3])
        plain = self.write(
            "plain.ply",
            "ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\n"
            "property float z\nend_header\n1 2 3\n4 5 6\n",
        )
        cloud = load_uav(plain, FRAME)
        np.testing.assert_array_equal(cloud.xyz, points)
        self.assertIsNone(cloud.rgb)

    def test_invalid_ply_points(self):
        header = (
            "ply\nformat ascii 1.0\nelement vertex {count}\nproperty float x\n"
            "property float y\nproperty float z\n"
        )
        for count, properties, points, expected in (
            (0, "", "", "no points"),
            (1, "", "nan 1 2\n", "finite"),
            (1, "property uchar red\n", "1 2 3 255\n", "include red, green, and blue"),
        ):
            with self.subTest(points=points):
                path = self.write(
                    "invalid.ply", header.format(count=count) + properties + "end_header\n" + points
                )
                with self.assertRaisesRegex(ValueError, "invalid.ply.*" + expected):
                    load_uav(path, FRAME)

    def test_bad_clouds(self):
        for data, expected in (
            ("x,y,z\n", "no points"),
            ("0,0\n", "XYZ or XYZRGB"),
            ("0,0,0\n1,2,3,4\n", "row 2"),
            ("0,a,2\n", "numeric"),
            ("0,inf,2\n", "finite"),
            ("0,1,2,0,0,256\n", "RGB values"),
            ("1e308,0,0\n-1e308,0,0\n", "bounds span"),
        ):
            with self.subTest(data=data):
                path = self.write("bad.csv", data)
                with self.assertRaisesRegex(ValueError, "bad.csv.*" + expected):
                    load_uav(path, FRAME)

    def test_manifest_preserves_metadata_and_labels(self):
        sample, = read_manifest(FIXTURE / "manifest.json")
        self.assertEqual(sample.cad.frame, CoordinateFrame("design-world", CoordinateUnit.METRE))
        self.assertEqual(sample.uav.frame, CoordinateFrame("survey-local", CoordinateUnit.METRE))
        self.assertIs(sample.uav_to_cad.source, sample.uav.frame)
        self.assertIs(sample.uav_to_cad.target, sample.cad.frame)
        np.testing.assert_array_equal(sample.uav_to_cad.matrix[:3, 3], [-10, -20, 0])
        np.testing.assert_array_equal(sample.uav.xyz[0], [10, 20, 0])
        self.assertEqual(sample.detections[0].component_id, "slab")
        np.testing.assert_array_equal(sample.segmentation.class_ids, [1, 1, 0])
        self.assertEqual(sample.progress[0].fraction, 0.5)

    def test_manifest_optional_fields_and_mixed_native_units(self):
        document = self.fixture_document()
        record = document["samples"][0]
        del record["uav_to_cad"]
        del record["labels"]
        record["uav"]["unit"] = "cm"
        sample, = self.read_document(document)
        self.assertEqual(sample.uav.frame.unit, CoordinateUnit.CENTIMETRE)
        self.assertIsNone(sample.uav_to_cad)
        self.assertIsNone(sample.detections)
        self.assertIsNone(sample.segmentation)
        self.assertIsNone(sample.progress)
        record["labels"] = {"detections": [], "progress": []}
        sample, = self.read_document(document)
        self.assertEqual(sample.detections, ())
        self.assertEqual(sample.progress, ())

    def test_yaml_manifest(self):
        manifest = self.write(
            "manifest.yaml",
            "schema_version: 1\nsamples:\n  - id: yaml-pair\n"
            "    cad: {path: design.obj, frame: design, unit: m}\n"
            "    uav: {path: scan.csv, frame: survey, unit: m}\n",
        )
        sample, = read_manifest(manifest, FIXTURE)
        self.assertEqual(sample.sample_id, "yaml-pair")

    def test_invalid_manifest_values(self):
        cases = (
            (("uav", "unit"), "yards", "uav.unit"),
            (("uav", "path"), "missing.csv", "missing.csv"),
            (("cad", "frame"), "", "cad.frame"),
            (("uav", "unit"), "cm", "matching units"),
            (("uav_to_cad",), np.diag([2, 1, 1, 1]).tolist(), "orthonormal rotation"),
            (("uav_to_cad",), np.diag([-1, 1, 1, 1]).tolist(), "determinant"),
            (("uav_to_cad",), np.diag([1, 1, 1, 2]).tolist(), "last row"),
            (("labels", "segmentation", "class_ids"), [1], "one per UAV point"),
            (("labels", "segmentation", "class_ids"), [1, True, 0], "64-bit integers"),
            (("labels", "progress", 0, "fraction"), 1.5, "fraction"),
            (("labels", "progress", 0, "component_id"), "missing", "unknown CAD component"),
            (("labels", "detections", 0, "size"), [1, 0, 1], "strictly positive"),
            (("labels", "detections", 0, "center"), [1, False, 1], "center must contain real numbers"),
        )
        for fields, value, expected in cases:
            with self.subTest(fields=fields, value=value):
                document = self.fixture_document()
                parent = document["samples"][0]
                for field in fields[:-1]:
                    parent = parent[field]
                parent[fields[-1]] = value
                with self.assertRaisesRegex(ValueError, "synthetic-site-01.*" + expected):
                    self.read_document(document)

    def test_cli_valid_and_invalid(self):
        args = [sys.executable, str(ROOT / "scripts" / "validate_dataset.py")]
        valid = subprocess.run(
            [*args, "--manifest", str(FIXTURE / "manifest.json"), "--dataset-root", str(FIXTURE)],
            cwd=self.directory, capture_output=True, text=True,
        )
        self.assertEqual(valid.returncode, 0, valid.stderr)
        self.assertIn("2 CAD component(s), 3 UAV point(s)", valid.stdout)
        invalid = subprocess.run(
            [*args, "--manifest", str(FIXTURE / "manifest.json"), "--dataset-root", str(self.directory)],
            cwd=self.directory, capture_output=True, text=True,
        )
        self.assertEqual(invalid.returncode, 1)
        self.assertIn("design.obj", invalid.stderr)
        self.assertIn("does not exist", invalid.stderr)


if __name__ == "__main__":
    unittest.main()
