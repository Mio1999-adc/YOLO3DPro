#!/usr/bin/env python3
"""Run the current CPU registration checks and write their results as JSON."""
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
    suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests'), pattern='test_phase4.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {'tests_run': result.testsRun, 'failures': len(result.failures),
              'errors': len(result.errors), 'skipped': len(result.skipped),
              'successful': False,
              'mandatory_gates_complete': False,
              'scope': 'local synthetic unit checks only, not the complete Phase 4 acceptance suite'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    # Mandatory controlled recovery and verification gates are not yet satisfied.
    return 1


if __name__ == '__main__':
    sys.exit(main())
