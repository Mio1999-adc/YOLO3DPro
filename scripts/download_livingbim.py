#!/usr/bin/env python3
"""Download selected official Zenodo files with resumable, verified transfers."""
import argparse
import hashlib
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def checksum(path, algorithm):
    digest = hashlib.new(algorithm)
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def download(file, output):
    target = output / file['key']
    partial = output / (file['key'] + '.part')
    algorithm, expected = file['checksum'].split(':', 1)
    if target.exists():
        if target.stat().st_size == file['size'] and checksum(target, algorithm) == expected:
            print(f'verified existing {target.name}', flush=True)
            return
        raise ValueError(f'{target} exists but does not match the published checksum')
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > file['size']:
        raise ValueError(f'{partial} exceeds the published file size')
    if offset == file['size'] and offset:
        if checksum(partial, algorithm) != expected:
            raise ValueError(f'{partial} failed checksum verification')
        partial.rename(target)
        return
    for attempt in range(8):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {'Range': f'bytes={offset}-'} if offset else {}
        request = urllib.request.Request(file['links']['self'], headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                if offset and response.status != 206:
                    raise ValueError(f'{target.name}: server did not honor the resume request')
                if offset and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                    raise ValueError(f'{target.name}: unexpected Content-Range')
                with partial.open('ab' if partial.exists() else 'xb') as stream:
                    shutil.copyfileobj(response, stream, length=1024 * 1024)
        except (OSError, urllib.error.URLError) as exc:
            print(f'{target.name}: transfer interrupted: {exc}', flush=True)
        if partial.exists() and partial.stat().st_size >= file['size']:
            break
        print(f'{target.name}: incomplete transfer, retry {attempt + 1}/8', flush=True)
        time.sleep(min(2 ** attempt, 30))
    if partial.stat().st_size != file['size'] or checksum(partial, algorithm) != expected:
        raise ValueError(f'{partial} failed size or checksum verification')
    partial.rename(target)
    print(f'downloaded and verified {target.name}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record-id', type=int, default=17934615)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--file', action='append', dest='files', help='exact Zenodo filename, repeat to select')
    parser.add_argument('--inventory-only', action='store_true')
    args = parser.parse_args()
    request = urllib.request.Request(f'https://zenodo.org/api/records/{args.record_id}',
                                     headers={'User-Agent': 'YOLO-Pro3D dataset preparation'})
    with urllib.request.urlopen(request, timeout=30) as response:
        record = json.load(response)
    entries = record['files']
    requested = set(args.files or [file['key'] for file in entries])
    unknown = requested - {file['key'] for file in entries}
    if unknown:
        parser.error(f'unknown files: {sorted(unknown)}')
    selected = [file for file in entries if file['key'] in requested]
    for file in selected:
        if Path(file['key']).name != file['key']:
            raise ValueError('Zenodo filename must be a single path component')
        print(file['key'], file['size'], file['checksum'], flush=True)
    if args.inventory_only:
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output_dir / f'zenodo_record_{args.record_id}.json'
    if not metadata_path.exists():
        with metadata_path.open('x', encoding='utf-8') as stream:
            json.dump(record, stream, indent=2)
            stream.write('\n')
    remaining = sum(max(0, file['size'] - (args.output_dir / (file['key'] + '.part')).stat().st_size)
                    if (args.output_dir / (file['key'] + '.part')).exists() else
                    (0 if (args.output_dir / file['key']).exists() else file['size']) for file in selected)
    if shutil.disk_usage(args.output_dir).free < remaining + 1024**3:
        raise ValueError('insufficient free storage for selected downloads plus 1 GiB reserve')
    for file in selected:
        download(file, args.output_dir)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, urllib.error.URLError) as exc:
        print(f'download failed: {exc}', file=sys.stderr)
        sys.exit(1)
