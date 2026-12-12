# BIMNet integration

The official release documents XYZ RGB semantic-label text files, one IFC per floor scan, per-component OBJ files, and matrices mapping point clouds to OBJ coordinates. Floor suffixes share the first three characters of the Matterport3D scene identity. The published scan labels have 14 categories. [Official file organization](https://github.com/LydJason/BIMNet/blob/main/data_organization.md)

`scripts/prepare_bimnet.py` is a fixture-tested pilot for a single explicitly selected scan and directory of component OBJ files. Specify the unit only after verifying both inputs use that unit. The converter rejects invalid numeric values and non-rigid matrices. Its point and component geometry remain in native frames. The optional point-cloud-to-OBJ transform is saved separately as `evaluation_transform.json`, with source and target frames recorded. The regular manifest does not expose that transform. Original semantic IDs are saved in `source_labels.npz`. Unmapped semantic IDs become `-1`, which the existing annotation system masks. No instance or progress labels are invented.

```bash
python scripts/inspect_dataset.py --source bimnet --dataset-root /path/to/authorized/BIMNet
python scripts/prepare_bimnet.py --scan /path/to/scan.txt --components /path/to/component_objs --scan-id 7y3_1 --unit m --scan-to-reference /path/to/mat_pc2obj.txt --output-dir /path/to/new/pilot
python scripts/validate_dataset.py --manifest /path/to/new/pilot/manifest.json
```

The unit and matrix filename above are examples that must be verified from the acquired release. Output paths must be new. The adapter converts all component OBJ files in the specified directory to one GLB without merging component nodes. File stems are retained as component identities, but no IFC GUID mapping is claimed. Mesh volumes are recorded in native cubed units only when the existing watertight-volume validator accepts the mesh. Volume validity, unit certainty, transformations and correspondence remain to be checked against real release files. Individual semantic labels do not establish point-to-component correspondences.

The expanded taxonomy has nine classes, while the preserved perception checkpoint has three. A compatible output head and explicit weight-transfer policy are required before training. Native BIMNet completion labels are unavailable. IFC parsing, split manifests, release-specific matrix layout, component associations, large-scene streaming and actual model training on BIMNet remain unimplemented.
