"""Replays: random orders of the LLM and human answers of a question.

In each replay the first n LLM answers form the pool L_n. A fixed evaluation suffix, starting
at heldout_start, is shared across pool sizes. g_H(n, m) is the mean nearest-neighbour distance of the human answers not yet collected, and
g_L(n, m) that of the held-out LLM answers, after the pool and the first m human answers.
"""
import numpy as np

from .embed import Bank
from .utils import CONFIG, WORK, pools, questions, rng, write_csv

REP = CONFIG['replay']


def similarity(ta, A, tb, B):
    """Cosine similarity; identical strings count as exactly 1."""
    S = np.clip(A @ B.T, -1, 1)
    pos = {}
    for j, t in enumerate(tb):
        pos.setdefault(t, []).append(j)
    for i, t in enumerate(ta):
        if t in pos:
            S[i, pos[t]] = 1.0
    return S


def human_orders(q, repeats=REP['repeats']):
    r = rng('human', q['dataset'], q['qid'])
    return np.array([r.permutation(len(q['human'])) for _ in range(repeats)])


def llm_orders(cond, q, size, repeats=REP['repeats']):
    r = rng('llm', cond, q['dataset'], q['qid'])
    return np.array([r.permutation(size) for _ in range(repeats)])


def replay_question(q, answers, bank, cond, m_grid=REP['m_grid'], curves=True, pool_size=None):
    """Mean g_H(n, m), g_L(n, m) over replays, and the saturation curve of the LLM pool."""
    n = REP['pool_size'] if pool_size is None else pool_size
    P, heldout_start = len(answers), REP['heldout_start']
    if not 0 < n <= heldout_start < P:
        raise ValueError(f'Expected 0 < pool size <= heldout_start < answer count; got {n}, {heldout_start}, {P}')
    L, H = bank(answers), bank(q['human'])
    SLL = similarity(answers, L, answers, L)
    SHL = similarity(q['human'], H, answers, L)
    SHH = similarity(q['human'], H, q['human'], H)
    gH, gL, sat = np.zeros((len(m_grid),)), np.zeros((len(m_grid),)), np.zeros(P - 1)
    lo_all, ho_all = llm_orders(cond, q, P), human_orders(q)
    for lo, ho in zip(lo_all, ho_all):
        pool, held = lo[:n], lo[heldout_start:]
        best_h = SHL[:, pool].max(1)            # each human answer vs the pool
        best_l = SLL[np.ix_(held, pool)].max(1)  # each held-out LLM answer vs the pool
        for i, m in enumerate(m_grid):
            seen = ho[:m]
            bh, bl = best_h, best_l
            if m:
                bh = np.maximum(best_h, SHH[:, seen].max(1))
                bl = np.maximum(best_l, SHL[np.ix_(seen, held)].max(0))
            gH[i] += (1 - bh[ho[m:]]).mean()
            gL[i] += (1 - bl).mean()
        if curves:
            M = SLL[np.ix_(lo, lo)]
            M[np.triu_indices(P)] = -np.inf
            sat += 1 - M[1:].max(1)
    k = len(lo_all)
    return gH / k, gL / k, sat / k


def run(cond, curves=True, pool_sizes=None):
    """Write per-question gains with an explicit n column for the requested pool sizes."""
    sizes = [REP['pool_size']] if pool_sizes is None else sorted(set(pool_sizes))
    bank = Bank()
    ps = pools(cond)
    rows, sats = [], {}
    for q in questions():
        if q['index'] not in ps:
            continue
        for j, n in enumerate(sizes):
            gH, gL, sat = replay_question(q, ps[q['index']], bank, cond, curves=curves and j == 0, pool_size=n)
            for m, h, l in zip(REP['m_grid'], gH, gL):
                rows.append(dict(condition=cond, dataset=q['dataset'], qid=q['qid'], n=n, m=m, gH=h, gL=l))
            if curves and j == 0:
                sats[q['index']] = sat
    out = WORK / 'replay'
    write_csv(out / f'{cond}.csv', rows)
    if sats:
        np.savez_compressed(out / f'{cond}_saturation.npz', **{str(i): s for i, s in sats.items()})
