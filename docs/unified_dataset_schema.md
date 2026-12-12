# Dataset schema and provenance

The native BIMNet pilot writes an existing version-1 paired manifest with explicit reference and scan frames and source units. Semantic labels are one per point. Unsupported source classes use the existing `-1` mask. The pilot preserves source labels, component identities, source paths, taxonomy version and protocol in separate metadata. It stores the optional evaluator-only scan-to-reference rigid transform in a separate file. Physical completion supervision is absent.

The provisional unified IDs are 0 background, 1 column, 2 beam, 3 wall, 4 slab, 5 door, 6 window, 7 roof and 8 other structural. BIMNet source IDs 0 through 5 map to wall, slab, beam, column, door and window. IDs 6 through 13 remain masked. These semantics differ from the existing three-class perception checkpoint. Dataset-combination interfaces, complete dataset registries and split manifests are not yet implemented.
