# Construction progress generation

The existing `scripts/generate_building_workloads.py` creates procedural synthetic boxes and physical volume-based supervision. It is not a BuildingNet or BIMNet-derived generator. Its limitations and command are in `yolo_pro3d_training_guide.md`.

Generation from external source assets requires verified component units, watertight physical volumes, valid construction geometry, building-disjoint splits and an independent observation simulator. None of those has been demonstrated on an authorized BuildingNet or BIMNet release. Native BIMNet scans have no validated construction completion supervision in this integration. No external-dataset physical progress labels are produced by the current pilot.
