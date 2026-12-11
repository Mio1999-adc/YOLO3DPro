#!/usr/bin/env python3
"""Run SD-DPM unit checks and report incomplete acceptance gates."""
import argparse
import json
import sys
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    tests = unittest.defaultTestLoader.discover(str(ROOT / 'tests'), pattern='test_phase6.py')
    result = unittest.TextTestRunner(verbosity=2).run(tests)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'unit_tests_run': result.testsRun, 'errors': len(result.errors),
                                       'failures': len(result.failures), 'mandatory_gates_complete': False,
                                       'reason': 'density-aware matching and volume completion remain unvalidated'}, indent=2) + '\n')
    return 1


if __name__ == '__main__':
    sys.exit(main())
