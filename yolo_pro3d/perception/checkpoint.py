"""Validate perception checkpoint compatibility before resuming training."""


def validate_checkpoint(checkpoint, config, feature_names):
    if checkpoint.get("config") != config:
        raise ValueError("checkpoint model configuration or class taxonomy does not match")
    if tuple(checkpoint.get("feature_names", ())) != tuple(feature_names):
        raise ValueError("checkpoint voxel feature names or ordering do not match")
    taxonomy = checkpoint.get("class_taxonomy")
    if taxonomy is not None:
        if (taxonomy.get("detection_ids") != list(range(config["num_classes"])) or
                taxonomy.get("semantic_ids") != list(range(config["semantic_classes"]))):
            raise ValueError("checkpoint class taxonomy is incompatible")
    orientation = checkpoint.get("orientation", "rotation_6d_first_two_columns")
    if orientation != "rotation_6d_first_two_columns":
        raise ValueError("checkpoint orientation representation is incompatible")


def validate_geometry_protocol(checkpoint, sample):
    protocol = checkpoint.get('geometry_protocol')
    if protocol is None:
        return
    actual = {'unit': sample.cloud.coordinates.model.unit.value, 'voxel_size': sample.voxels.grid.size}
    if protocol != actual:
        raise ValueError(f'checkpoint geometry protocol {protocol} does not match input {actual}')
