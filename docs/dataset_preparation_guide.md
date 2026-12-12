# Dataset preparation

Request each dataset through the official instructions in `dataset_acquisition.md`. Keep release originals read-only and store derived assets outside their directories. See `buildingnet_integration.md` and `bimnet_integration.md` for supported inspection and pilot conversion commands. The notebook `notebooks/dataset/09_dataset_inspection.ipynb` accepts a prepared BIMNet pilot directory after its path is configured. It displays point clouds in their original frames; the optional evaluator transform is not applied automatically.

This preliminary workflow does not prepare a full benchmark, split multiple buildings, parse IFC or generate construction stages. It must not be presented as an operational BuildingNet/BIMNet training workflow until those capabilities are implemented and validated on authorized source files.
