#!/usr/bin/env python3
"""Run current progress unit tests and report outstanding acceptance gates."""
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
    suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests'), pattern='test_phase5.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
              'unit_tests_passed': result.wasSuccessful(), 'mandatory_gates_complete': False,
              'outstanding': ['full controlled dataset correctness and observation simulation',
                              'complete leakage regression', 'held-out diagnostic baselines and sensitivity',
                              'full checkpoint resumption validation']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    return 1


if __name__ == '__main__':
    sys.exit(main())
