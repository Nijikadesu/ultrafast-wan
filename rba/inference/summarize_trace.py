"""Summarize GPU kernel time within synchronized Wan pipeline stage ranges."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path


def summarize(events):
    stages = [e for e in events if e.get('cat') == 'user_annotation'
              and e.get('name', '').startswith('wan/') and 'dur' in e]
    kernels = [e for e in events if e.get('cat') == 'kernel' and 'dur' in e]
    result = []
    for stage in stages:
        totals = defaultdict(lambda: [0, 0.0])
        for kernel in kernels:
            if stage['ts'] <= kernel['ts'] < stage['ts'] + stage['dur']:
                row = totals[kernel['name']]
                row[0] += 1
                row[1] += kernel['dur'] / 1e6
        result.append({'stage': stage['name'], 'host_seconds': stage['dur'] / 1e6,
                       'kernel_seconds': sum(v[1] for v in totals.values()),
                       'kernels': [{'name': k, 'calls': v[0], 'seconds': v[1]}
                                   for k, v in sorted(totals.items(), key=lambda x: -x[1][1])]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    opener = gzip.open if args.trace.suffix == '.gz' else open
    with opener(args.trace, 'rt') as handle:
        events = json.load(handle)['traceEvents']
    with args.output.open('x') as handle:
        json.dump(summarize(events), handle, indent=2)
        handle.write('\n')


if __name__ == '__main__':
    main()
