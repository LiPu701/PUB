"""Report visual call spacing from one or more evaluation *_raw.npz files."""
import argparse
import json
from pathlib import Path

import numpy as np


def call_gaps(actions):
    calls = np.flatnonzero(actions == 1)
    gaps = np.diff(calls)
    if calls.size:
        boundary_gap = max(int(calls[0]), actions.size - 1 - int(calls[-1]))
    else:
        boundary_gap = actions.size
    return {
        'frames': actions.size,
        'calls': calls.size,
        'gap1_pct': 100.0 * float((gaps == 1).mean()) if gaps.size else None,
        'max_gap': max(int(gaps.max(initial=0)), boundary_gap),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path, nargs='+', help='files produced by test_crvio.py')
    args = parser.parse_args()
    report = {}
    for path in args.raw:
        with np.load(path) as raw:
            report[str(path)] = call_gaps(raw['a'])
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
