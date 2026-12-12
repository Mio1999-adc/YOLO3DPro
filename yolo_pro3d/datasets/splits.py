"""Verify source-building disjointness before derived samples are generated."""


def validate_building_splits(partitions):
    owners = {}
    for split, buildings in partitions.items():
        for building in buildings:
            if not isinstance(building, str) or not building:
                raise ValueError('building identities must be nonempty strings')
            if building in owners and owners[building] != split:
                raise ValueError(f'building {building!r} occurs in {owners[building]!r} and {split!r}')
            owners[building] = split
    return owners
