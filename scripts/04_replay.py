"""Replays for RQ1: gains of every pool."""
import argparse

import _path  # noqa: F401
from sourcing import replay
from sourcing.results import POOLS

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool-sizes', nargs='+', type=int, default=replay.REP['pool_sizes'])
    args = parser.parse_args()
    conds = [f'{p}_{mode}' for p in POOLS for mode in ['independent', 'list']]
    for cond in conds:
        replay.run(cond, pool_sizes=args.pool_sizes)
