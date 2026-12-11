"""CPU readers that preserve native coordinates and scene instances."""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path

import numpy as np
import trimesh
from trimesh.exchange.ply import load_ply

from .geometry import finite_array, validate_bounds, validate_matrix, validate_mesh
from .schema import CADComponent, CADDesign, CoordinateFrame, UAVObservation

CAD_FORMATS = {".obj", ".ply", ".stl", ".glb"}
UAV_FORMATS = {".ply", ".xyz", ".csv"}
XYZ = ("x", "y", "z")
XYZRGB = (*XYZ, "r", "g", "b")
TEXT_LAYOUTS = {3: XYZ, 4: (*XYZ, "intensity"), 6: XYZRGB, 7: (*XYZRGB, "intensity")}


def _geometry_path(path: str | Path, formats: set[str]) -> Path:
    path = Path(path)
    if path.suffix.lower() not in formats:
        supported = ", ".join(sorted(formats))
        raise ValueError(f"{path}: unsupported format; expected one of {supported}")
    if not path.is_file():
        raise ValueError(f"{path}: geometry file does not exist or is not a regular file")
    return path


def _component(component_id, geometry_id, mesh, transform, hierarchy=()):
    try:
        if not isinstance(mesh, trimesh.Trimesh):
            raise ValueError("expected a triangular mesh")
        validate_mesh(mesh)
        points = mesh.vertices
        if transform is not None:
            transform = validate_matrix(transform)
            with np.errstate(over="ignore", invalid="ignore"):
                points = points @ transform[:3, :3].T + transform[:3, 3]
            if not np.isfinite(points).all():
                raise ValueError("scene transform produced nonfinite coordinates")
        validate_bounds(points)
        return CADComponent(component_id, geometry_id, mesh, transform, hierarchy)
    except ValueError as exc:
        raise ValueError(f"component {component_id!r}: {exc}") from exc


def _load_cad_asset(path):
    file_type = path.suffix[1:].lower()
    if file_type != "obj":
        return trimesh.load(str(path), file_type=file_type, process=False)

    # Trimesh reads OBJ object names but ignores group boundaries. For exporters
    # which use groups in place of objects, expose those boundaries as objects.
    source = path.read_bytes()
    if not re.search(rb"^[ \t]*o[ \t]+\S", source, re.MULTILINE):
        source = re.sub(rb"^[ \t]*g[ \t]+(?=\S)", b"o ", source, flags=re.MULTILINE)
    return trimesh.load(
        io.BytesIO(source), file_type="obj", force="scene", process=False,
        group_material=False, resolver=trimesh.resolvers.FilePathResolver(str(path)),
    )


def load_cad(path: str | Path, frame: CoordinateFrame) -> CADDesign:
    path = _geometry_path(path, CAD_FORMATS)
    try:
        asset = _load_cad_asset(path)
        if isinstance(asset, trimesh.Trimesh):
            components = (_component(path.stem, path.stem, asset, None),)
        elif isinstance(asset, trimesh.Scene):
            components = []
            for node in asset.graph.nodes_geometry:
                transform, geometry = asset.graph[node]
                hierarchy = [node]
                parents = asset.graph.transforms.parents
                while hierarchy[-1] != asset.graph.base_frame and hierarchy[-1] in parents:
                    parent = parents[hierarchy[-1]]
                    if parent in hierarchy:
                        raise ValueError(f"scene hierarchy contains a cycle at {parent!r}")
                    hierarchy.append(parent)
                components.append(_component(node, geometry, asset.geometry[geometry], transform,
                                             tuple(reversed(hierarchy))))
            if not components:
                raise ValueError("scene contains no mesh components")
        else:
            raise ValueError(f"expected a mesh or mesh scene, got {type(asset).__name__}")
    except Exception as exc:
        raise ValueError(f"{path}: could not load CAD geometry: {exc}") from exc
    return CADDesign(path, frame, tuple(components))


def _text_points(path):
    rows = []
    columns = None
    csv_input = path.suffix.lower() == ".csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        records = csv.reader(stream, strict=True) if csv_input else (
            line.partition("#")[0].split() for line in stream
        )
        for line_number, fields in enumerate(records, 1):
            fields = [field.strip() for field in fields]
            if not fields or (len(fields) == 1 and not fields[0]):
                continue
            if columns is None:
                normalized = tuple(field.lower() for field in fields)
                normalized = tuple({"red": "r", "green": "g", "blue": "b"}.get(key, key)
                                   for key in normalized)
                columns = len(fields)
                if normalized == TEXT_LAYOUTS.get(columns):
                    continue
            if columns not in TEXT_LAYOUTS or len(fields) != columns:
                raise ValueError(f"row {line_number}: expected consistent XYZ or XYZRGB columns, optionally followed by intensity")
            try:
                rows.append([float(field) for field in fields])
            except ValueError as exc:
                raise ValueError(f"row {line_number}: expected numeric point values") from exc
    if not rows:
        raise ValueError("point cloud contains no points")
    values = np.asarray(rows, dtype=np.float64)
    rgb = values[:, 3:6] if columns in (6, 7) else None
    intensity = values[:, -1] if columns in (4, 7) else None
    return values[:, :3], rgb, intensity


def _ply_points(path):
    with path.open("rb") as stream:
        payload = load_ply(stream, fix_texture=False, skip_materials=True)
    xyz = payload.get("vertices", np.empty((0, 3)))
    metadata = payload.get("metadata", {})
    elements = metadata.get("_ply_raw", metadata.get("ply_raw", {}))
    vertex = elements.get("vertex", {})
    channels = {"red", "green", "blue"}
    present = channels.intersection(vertex.get("properties", {}))
    if present and present != channels:
        raise ValueError("PLY vertex colors must include red, green, and blue")
    rgb = payload.get("vertex_colors")
    if rgb is not None and rgb.ndim == 2 and rgb.shape[1] == 4:
        rgb = rgb[:, :3]
    intensity = vertex["data"]["intensity"] if "intensity" in vertex.get("properties", {}) and len(xyz) else None
    return xyz, rgb, intensity


def load_uav(path: str | Path, frame: CoordinateFrame, *, allow_nonfinite_xyz=False) -> UAVObservation:
    path = _geometry_path(path, UAV_FORMATS)
    try:
        if path.suffix.lower() == ".ply":
            xyz, rgb, intensity = _ply_points(path)
        else:
            xyz, rgb, intensity = _text_points(path)
        if not allow_nonfinite_xyz:
            xyz = finite_array(xyz, (None, 3), "point coordinates")
        if not len(xyz):
            raise ValueError("point cloud contains no points")
        if not allow_nonfinite_xyz:
            validate_bounds(xyz)
        if rgb is not None:
            rgb = finite_array(rgb, (len(xyz), 3), "point RGB")
            if np.any((rgb < 0) | (rgb > 255)):
                raise ValueError("point RGB values must be in [0, 255]")
        if intensity is not None:
            intensity = finite_array(intensity, (len(xyz),), "point intensity")
    except Exception as exc:
        raise ValueError(f"{path}: could not load UAV point cloud: {exc}") from exc
    return UAVObservation(path, frame, xyz, rgb, intensity)
