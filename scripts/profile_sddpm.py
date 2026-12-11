#!/usr/bin/env python3
"""Measure one CPU SD-DPM prototype invocation and process peak RSS."""
import argparse
import json
import resource
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yolo_pro3d.sddpm.matching import estimate_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aligned-scene', type=Path, required=True)
    parser.add_argument('--mode', choices=('CONTROLLED_ORACLE', 'AUTONOMOUS_ESTIMATED'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    result, _ = estimate_scene(args.aligned_scene, args.mode)
    report = {'sample_id': result['sample_id'], 'elapsed_seconds': time.perf_counter() - start,
              'process_peak_rss_kib_linux': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              'observation_points': result['observation_count'], 'reference_components': len(result['components']),
              'device': 'cpu', 'scope': 'one end-to-end cold invocation'}
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
