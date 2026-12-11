#!/usr/bin/env python3
"""Evaluate available global completion predictions against separate labels."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, nargs='+', required=True)
    parser.add_argument('--labels', type=Path, required=True, help='JSON mapping sample IDs to volume completion')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    labels = json.loads(args.labels.read_text())
    predictions, truth = [], []
    unavailable = 0
    for path in args.results:
        result = json.loads(path.read_text())
        sample = result['sample_id']
        if sample not in labels:
            raise ValueError(f'{sample}: missing evaluation label')
        label = float(labels[sample])
        if not np.isfinite(label) or not 0 <= label <= 1:
            raise ValueError(f'{sample}: invalid completion label')
        prediction = result['global']['completion']
        if prediction is None:
            unavailable += 1
            continue
        if not np.isfinite(prediction) or not 0 <= prediction <= 1:
            raise ValueError(f'{sample}: invalid completion prediction')
        predictions.append(prediction)
        truth.append(label)
    error = np.asarray(predictions) - np.asarray(truth)
    output = {'evaluated': len(error), 'unavailable': unavailable,
              'mae': float(np.mean(np.abs(error))) if len(error) else None,
              'rmse': float(np.sqrt(np.mean(error ** 2))) if len(error) else None}
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    print(json.dumps(output))


if __name__ == '__main__':
    main()
