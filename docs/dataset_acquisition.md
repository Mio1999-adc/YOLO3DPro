# Dataset acquisition status

## BuildingNet

The authorized BuildingNet v1 archives are present locally at `datasets/BuildingNet_v1/`. The release README and five actual point-cloud and annotation samples were inspected. All five downloaded archives and nested annotation archives were extracted with per-member ZIP CRC checks. The extracted release contains 1,849 OBJ models and 1,849 PLY point clouds. Metric units, license terms and reliable physical volumes remain unverified. [BuildingNet project](https://buildingnet.org/), [official repository](https://github.com/buildingnet/buildingnet_dataset)

## BIMNet

The current project strategy suspends BIMNet and uses LivingBIM instead. The previous BIMNet pilot is retained.

## LivingBIM

The official Zenodo v5 release contains nine archives and lists CC BY 4.0. The local full download is in progress and has not been fully checksum verified. Three members have been retrieved for exploratory inspection with ZIP CRC verification. See `livingbim_integration.md`. [Official release](https://zenodo.org/records/17934615)

## BIMNet access reference

The requested BIMNet release documents 25 real-world floor scans and paired as-built IFC models. Its authors require Matterport3D access first, followed by a BIMNet access request including the signed form and Matterport3D approval. The source point clouds remain subject to Matterport3D terms, and the authors describe part of BIMNet as MIT licensed. The repository license does not establish permission to redistribute the source scans. Do not submit an access request or redistribute assets on another person's behalf without their authorization. No release samples have been acquired or inspected. [Official download and license](https://github.com/LydJason/BIMNet), [Matterport3D terms](https://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf), [data organization](https://github.com/LydJason/BIMNet/blob/main/data_organization.md)

The repository now includes a preliminary converter for the published seven-column BIMNet point format and explicit OBJ component files. It has passed generated-fixture tests only. Its assumptions must be checked against authorized release samples before use in research. See `bimnet_integration.md`.

## External baselines

The official [GeoTransformer repository](https://github.com/qinzheng93/GeoTransformer) and [Point Transformer V3 repository](https://github.com/Pointcept/PointTransformerV3) were identified. The upstream HEAD revisions observed during this audit are `e7a135af4c318ff3b8d7f6c963df094d7e4ea540` for GeoTransformer and `4e277e6802eb3a6299fd71f707394d918b96f5fc` for PTv3. These are audit references, not installed or validated baselines. Dependencies, licenses and compatibility with hydro1's CentOS 7 environment have not been verified through installation or execution. Both remain non-operational here. The proposed-method environment was preserved.
