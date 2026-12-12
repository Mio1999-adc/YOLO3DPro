# LivingBIM integration status

The requested Zenodo record 17934615 is version v5 and lists nine files totaling approximately 15.2 GB under CC BY 4.0. Its L2 hallway archive contains a native `.pts` scan, an IFC model and object-segmented text files. The facility is a single academic building and is reserved as a held-out real-world facility in future cross-building experiments. [Official release](https://zenodo.org/records/17934615), [L2 hallway archive inventory](https://zenodo.org/records/17934615/preview/L2_HW.zip?include_deleted=0)

```bash
python scripts/download_livingbim.py --output-dir datasets/LivingBIM --inventory-only
python scripts/download_livingbim.py --output-dir datasets/LivingBIM
```

The second command resumes verified files and partial transfers, checks available disk space and verifies each complete archive against the published MD5. Partial downloads do not constitute a verified release. Run `scripts/extract_dataset_archive.py --archive ARCHIVE --output-dir NEW_DIRECTORY` to extract verified archives safely.

An exploratory range request retrieved three ZIP members from L2_HW, verified by their ZIP CRC. They are the `L2_HW_IFC.ifc` IFC2X3 model, `wall_2.txt` and `unknown_2.txt` from slice S12. The entire archive's published MD5 has not yet been verified. The observed text rows contain XYZ, RGB and intensity. The two segments contain 3,767 and 115 points respectively. The IFC declares a length scale of 0.3048 metres per unit. Ten triangulated IFC elements were inspected with IfcOpenShell in an isolated local environment. `scripts/prepare_livingbim.py` preserves native coordinates, original filenames and unknown labels. It produces no physical-progress labels or point-to-IFC associations. IFC extraction uses optional IfcOpenShell and reports GUID, class, triangulated geometry, units and watertight volume where available. The point-cloud coordinate units and transform to IFC must be verified before joint registration.

Example pilot command after verifying local paths and installing IfcOpenShell into a separate environment:

```bash
python scripts/prepare_livingbim.py --segments datasets/LivingBIM/pilot_remote_members/wall_2.txt datasets/LivingBIM/pilot_remote_members/unknown_2.txt --ifc datasets/LivingBIM/pilot_remote_members/L2_HW_IFC.ifc --max-components 10 --output-dir datasets/processed/livingbim/new_pilot
```

The pilot export is an inspection format, not yet a YOLO-Pro3D training manifest. Full-release extraction, validated alignment, semantic and instance integration, construction simulation, independent physical labels and actual-data model smoke tests remain incomplete.
