"""Aggregate replays into the numbers reported for RQ1."""
import collections

import numpy as np

from .utils import CONFIG, DATASETS, MODELS, WORK, questions, read_csv

POOLS = MODELS + ['mixed']


def gains(cond, n=None):
    """{dataset: {m: (per-question gH, per-question gL)}}."""
    rows = read_csv(WORK / 'replay' / f'{cond}.csv')
    n = CONFIG['replay']['pool_size'] if n is None else n
    out = collections.defaultdict(lambda: collections.defaultdict(lambda: ([], [])))
    for r in rows:
        if int(r['n']) != n:
            continue
        h, l = out[r['dataset']][int(r['m'])]
        h.append(float(r['gH']))
        l.append(float(r['gL']))
    return out


def exchange_ratio(cond, m=0, n=None):
    """R(n, m) per dataset: ratio of mean gains, and lower quartile of question-level ratios."""
    out = {}
    for d, by_m in gains(cond, n=n).items():
        h, l = map(np.array, by_m[m])
        ok = l > 0                      # questions whose held-out LLM answers are all repeats have no ratio
        out[d] = dict(R=h.mean() / l.mean(), lower_quartile=np.quantile(h[ok] / l[ok], 0.25))
    return out


def saturation(cond):
    """Gain of the next LLM answer relative to the first increment, averaged over the questions of each dataset."""
    curves = np.load(WORK / 'replay' / f'{cond}_saturation.npz')
    by_d = collections.defaultdict(list)
    for q in questions():
        if str(q['index']) in curves:
            by_d[q['dataset']].append(curves[str(q['index'])])
    out = {}
    for d, cs in by_d.items():
        length = min(len(c) for c in cs)
        mean = np.mean([c[:length] for c in cs], 0)
        out[d] = mean / mean[0]
    return out


def human_gain_curve(cond='mixed_list'):
    """Mean g_H(192, m) for each m and the reference g_L(192, 0), per dataset."""
    out = {}
    for d, by_m in gains(cond).items():
        out[d] = dict(m=sorted(by_m), gH=[np.mean(by_m[m][0]) for m in sorted(by_m)], gL=np.mean(by_m[0][1]))
    return out


def table1():
    return {(d, mode, p): exchange_ratio(f'{p}_{mode}')[d]['R']
            for p in POOLS for mode in ['independent', 'list'] for d in DATASETS}
