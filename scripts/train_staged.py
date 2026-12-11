#!/usr/bin/env python3
"""Run configured training and analytical calibration stages in order."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml


SCRIPTS = {
    'perception': 'train_perception.py',
    'progress': 'train_building_progress.py',
    'alignment_validation': 'validate_alignment.py',
    'sddpm_calibration_diagnostic': 'evaluate_building_pilot.py',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    args = parser.parse_args()
    if args.report.exists():
        parser.error('report already exists')
    config = yaml.safe_load(args.config.read_text())
    stages = config.get('stages') if isinstance(config, dict) else None
    if not isinstance(stages, list) or not stages:
        parser.error('config must contain a nonempty stages list')
    results = []
    for stage in stages:
        if not isinstance(stage, dict) or stage.get('name') not in SCRIPTS or not isinstance(stage.get('args'), list):
            parser.error('each stage requires a supported name and an args list')
        if not all(isinstance(value, (str, int, float)) for value in stage['args']):
            parser.error('stage arguments must be scalar command-line values')
        command = [sys.executable, str(Path(__file__).resolve().parent / SCRIPTS[stage['name']]),
                   *[str(value) for value in stage['args']]]
        completed = subprocess.run(command, check=False)
        results.append({'name': stage['name'], 'arguments': stage['args'], 'exit_code': completed.returncode})
        args.report.write_text(json.dumps({'stages': results}, indent=2) + '\n')
        if completed.returncode:
            return completed.returncode
    return 0


if __name__ == '__main__':
    sys.exit(main())
