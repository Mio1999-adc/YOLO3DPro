#!/usr/bin/env python3
"""Inspect locally available source files without modifying them."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=('buildingnet', 'bimnet'), required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--max-files', type=int, default=10)
    args = parser.parse_args()
    if not args.dataset_root.is_dir() or args.max_files < 1:
        parser.error('dataset root must exist and max-files must be positive')
    counts, examples = {}, []
    for path in args.dataset_root.rglob('*'):
        if path.is_file():
            extension = path.suffix.lower() or '<none>'
            counts[extension] = counts.get(extension, 0) + 1
            if len(examples) < args.max_files:
                examples.append(str(path.relative_to(args.dataset_root)))
    print(json.dumps({'source': args.source, 'root': str(args.dataset_root.resolve()),
                      'file_counts_by_extension': counts, 'example_files': examples,
                      'note': 'inventory only; file formats, rights and labels require separate validation'}, indent=2))


if __name__ == '__main__':
    main()
