# Dataset acquisition status

## BuildingNet

The official project describes 2,000 building models with exterior semantic parts. The official release requests an access form. Samples have not been acquired or inspected in this repository, and dataset license terms, units, mesh instance extraction and valid component volumes remain unverified for a downloaded release. No adapter is claimed operational. [BuildingNet project](https://buildingnet.org/), [official repository](https://github.com/buildingnet/buildingnet_dataset)

## BIMNet

A candidate openBIM scan-to-BIM release describes 25 real-world point clouds with paired IFC models. Its documentation describes refined semantic point clouds and IFC files. The supplied task does not identify the manuscript's exact BIMNet release, and no manuscript is available in the repository. The candidate has not been confirmed as the intended source. Construction-stage supervision, transforms, license terms and component-volume availability remain unverified for local use. No samples were downloaded and no BIMNet adapter is claimed operational. [BIMNet project](https://thucbims.github.io/bimnet.thucbims.github.io/), [data organization](https://github.com/LydJason/BIMNet/blob/main/data_organization.md)

## External baselines

The official [GeoTransformer repository](https://github.com/qinzheng93/GeoTransformer) and [Point Transformer V3 repository](https://github.com/Pointcept/PointTransformerV3) were identified. The upstream HEAD revisions observed during this audit are `e7a135af4c318ff3b8d7f6c963df094d7e4ea540` for GeoTransformer and `4e277e6802eb3a6299fd71f707394d918b96f5fc` for PTv3. These are audit references, not installed or validated baselines. Dependencies, licenses and compatibility with hydro1's CentOS 7 environment have not been verified through installation or execution. Both remain non-operational here. The proposed-method environment was preserved.
