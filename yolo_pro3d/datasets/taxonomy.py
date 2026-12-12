"""Versioned provisional taxonomy with explicit unsupported semantic labels."""

TAXONOMY_VERSION = '1.0.0'
CLASSES = ('background', 'column', 'beam', 'wall', 'slab', 'door', 'window', 'roof', 'other_structural')

# BIMNet's published semantic indices. Classes without a justified mapping are
# masked; a native semantic label is never silently converted to background.
BIMNET_NAMES = ('wall', 'slab', 'beam', 'column', 'door', 'window', 'stair',
                'railing', 'lighting', 'furniture', 'sanitary', 'equipment', 'object', 'other')
BIMNET_TO_UNIFIED = {0: 3, 1: 4, 2: 2, 3: 1, 4: 5, 5: 6}


def bimnet_class(source_id):
    if not 0 <= source_id < len(BIMNET_NAMES):
        raise ValueError(f'BIMNet semantic class {source_id} is outside 0..13')
    return BIMNET_TO_UNIFIED.get(source_id, -1)
