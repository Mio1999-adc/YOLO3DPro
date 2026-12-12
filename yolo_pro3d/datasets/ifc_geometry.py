"""Optional IFC geometry access without a mandatory core dependency."""
import numpy as np
import trimesh


def read_ifc(path, *, max_components=None):
    try:
        import ifcopenshell
        import ifcopenshell.geom
        import ifcopenshell.util.unit
    except ImportError as exc:
        raise ImportError('IFC inspection requires IfcOpenShell in a separate compatible environment') from exc
    model = ifcopenshell.open(str(path))
    unit_scale = float(ifcopenshell.util.unit.calculate_unit_scale(model))
    if not np.isfinite(unit_scale) or unit_scale <= 0:
        raise ValueError('invalid IFC length-unit scale')
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)
    components, errors = [], []
    for element in model.by_type('IfcElement'):
        if max_components is not None and len(components) >= max_components:
            break
        if not element.Representation:
            continue
        try:
            shape = ifcopenshell.geom.create_shape(settings, element)
            vertices = np.asarray(shape.geometry.verts, dtype=float).reshape((-1, 3))
            faces = np.asarray(shape.geometry.faces, dtype=np.int64).reshape((-1, 3))
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
            if not len(vertices) or not len(faces) or not np.isfinite(vertices).all():
                raise ValueError('empty or nonfinite triangulation')
            components.append({'guid': element.GlobalId, 'ifc_class': element.is_a(), 'name': element.Name,
                               'mesh': mesh})
        except Exception as exc:
            errors.append({'guid': element.GlobalId, 'error': str(exc)})
    return {'schema': model.schema, 'source_to_metres': unit_scale, 'components': components, 'errors': errors}
