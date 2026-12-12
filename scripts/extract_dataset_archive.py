#!/usr/bin/env python3
"""Safely extract a dataset ZIP into a dedicated directory and resume verified files."""
import argparse
import shutil
import stat
import zlib
import zipfile
from pathlib import Path, PurePosixPath


def existing_crc(path):
    crc = 0
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            crc = zlib.crc32(chunk, crc)
    return crc & 0xffffffff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    root = args.output_dir.resolve()
    with zipfile.ZipFile(args.archive) as archive:
        entries = archive.infolist()
        seen = set()
        missing_bytes = 0
        for item in entries:
            path = PurePosixPath(item.filename)
            if path.is_absolute() or '..' in path.parts or '\\' in item.filename:
                raise ValueError(f'unsafe archive path {item.filename!r}')
            if stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError(f'archive symlinks are unsupported: {item.filename!r}')
            if item.filename in seen:
                raise ValueError(f'duplicate archive member {item.filename!r}')
            seen.add(item.filename)
            target = root.joinpath(*path.parts)
            if not target.resolve().is_relative_to(root):
                raise ValueError(f'archive path escapes output directory: {item.filename!r}')
            if not item.is_dir() and not target.exists():
                missing_bytes += item.file_size
        if shutil.disk_usage(root).free < missing_bytes + 1024**3:
            raise ValueError('insufficient free space for extraction and 1 GiB reserve')
        for item in entries:
            target = root.joinpath(*PurePosixPath(item.filename).parts)
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if not target.is_file() or target.stat().st_size != item.file_size or existing_crc(target) != item.CRC:
                    raise ValueError(f'existing file differs from archive: {target}')
                continue
            partial = target.with_name(target.name + '.extracting')
            with archive.open(item) as source:
                if partial.exists():
                    with partial.open('rb') as previous:
                        for chunk in iter(lambda: previous.read(1024 * 1024), b''):
                            if source.read(len(chunk)) != chunk:
                                raise ValueError(f'incomplete file differs from archive: {partial}')
                with partial.open('ab' if partial.exists() else 'xb') as dest:
                    shutil.copyfileobj(source, dest, length=1024 * 1024)
            partial.rename(target)
        print(f'extracted or verified {len(entries)} entries from {args.archive}')


if __name__ == '__main__':
    main()
