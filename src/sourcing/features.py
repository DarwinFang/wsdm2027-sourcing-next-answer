"""Features of an LLM pool, pilot features, and the human gain targets of each question.

Each question is seen through the first `draws` replays of replay.py: the pool is the first 192 LLM
answers of the replay, and the human answers arrive in the replay's human order.
"""
import numpy as np
from scipy.linalg import cholesky, solve_triangular

from .embed import Bank
from .replay import human_orders, llm_orders, similarity
from .utils import CONFIG, MODELS, WORK, pools, questions

PRED = CONFIG['prediction']
POOL_FEATURES = ['duplicate_fraction', 'distinct_strings', 'mean_pairwise_distance', 'mean_nearest_other_distance',
                 'initial16_gain', 'last16_gain', 'last_initial_ratio', 'stop_0.5', 'stop_0.2', 'stop_0.1',
                 'logdet', 'logdet_per_answer', 'mean_length', 'sd_length']
PILOT_FEATURES = ['pilot_mean_distance', 'pilot_sd_distance', 'pilot_pairwise_distance', 'pilot_exact_fraction']


def pool_features(V, texts):
    """The 14 statistics of Pool, computed on the answers in pool order."""
    K = similarity(texts, V, texts, V)
    np.fill_diagonal(K, 1.0)
    D = 1 - K
    off = ~np.eye(len(texts), dtype=bool)
    nearest = np.where(off, D, np.inf).min(1)
    best = np.full(len(texts), -np.inf)
    gains = []
    for j in range(len(texts)):
        if j:
            gains.append(1 - best[j])
        best = np.maximum(best, K[:, j])
    gains = np.array(gains)
    initial, last = gains[:16].mean(), gains[-16:].mean()
    stops = []
    for alpha in [0.5, 0.2, 0.1]:   # first pool size at which a 16-answer window falls below alpha * initial
        stops.append(next((n for n in range(33, len(texts) + 1)
                           if gains[n - 17:n - 1].mean() < alpha * initial or initial == 0 and gains[n - 17:n - 1].mean() == 0),
                          len(texts)))
    logdet = 2 * np.log(np.diag(cholesky(np.eye(len(texts)) + K, lower=True))).sum()
    length = np.array([len(t) for t in texts])
    return np.array([1 - len(set(texts)) / len(texts), len(set(texts)), D[off].mean(), nearest.mean(), initial, last,
                     last / max(initial, 1e-8), *stops, logdet, logdet / len(texts), length.mean(), length.std()])


def entropy(texts):
    _, counts = np.unique(texts, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def build(cond):
    """Write work/features/<cond>.npz."""
    bank = Bank()
    ps = pools(cond)
    model, mode = cond.split('_')[0], cond.split('_')[-1]
    others = [m for m in MODELS if m != model] if model in MODELS else []
    other_pools = {m: pools(f'{m}_{mode}') for m in others}
    n, M, draws, ks = CONFIG['replay']['pool_size'], PRED['human_budget'], PRED['draws'], PRED['pilot_sizes']
    qs = [q for q in questions() if len(ps.get(q['index'], [])) == CONFIG['generation']['answers_per_pool']]
    out = {key: [] for key in ['X1', 'X2', 'X3', 'evidence', 'steps', 'entropy']}
    for q in qs:
        answers, humans = ps[q['index']], q['human']
        L, H = bank(answers), bank(humans)
        SHL = similarity(humans, H, answers, L)
        SHH = similarity(humans, H, humans, H)
        lo_all, ho_all = llm_orders(cond, q, len(answers))[:draws], human_orders(q)[:draws]
        x1, ent, x3, ev, steps, x2 = [], [], [], [], [], []
        for lo, ho in zip(lo_all, ho_all):
            pool = lo[:n]
            texts = [answers[i] for i in pool]
            x1.append(pool_features(L[pool], texts))
            ent.append(entropy(texts))
            # human gain: the first M human answers of the replay, added one by one after the pool
            best = SHL[:, pool].max(1)
            inc = []
            for j in ho[:M]:
                inc.append(1 - best[j])
                best = np.maximum(best, SHH[:, j])
            steps.append(inc)
            # pilot: the first k human answers, compared with the pool and with each other
            f3, e3 = [], []
            for k in ks:
                pilot = ho[:k]
                dist = 1 - SHL[np.ix_(pilot, pool)].max(1)
                pair = (1 - SHH[np.ix_(pilot, pilot)])[~np.eye(k, dtype=bool)].mean()
                exact = np.mean([humans[i] in set(texts) for i in pilot])
                f3.append([dist.mean(), dist.std(ddof=1), pair, exact])
                e3.append((M - k) * dist.mean())
            x3.append(f3)
            ev.append(e3)
            # Pool+: distance from each other LLM's answers to this pool, and between pool centroids
            row, centers = [], [L[pool].mean(0)]
            for m in others:
                o = other_pools[m][q['index']]
                O = bank(o)
                row.append((1 - similarity(o, O, texts, L[pool]).max(1)).mean())
                centers.append(O.mean(0))
            if others:
                C = np.array(centers)
                C /= np.linalg.norm(C, axis=1, keepdims=True)
                G = C @ C.T
                row.append((1 - G)[~np.eye(len(C), dtype=bool)].mean())
            x2.append(row)
        out['X1'].append(np.mean(x1, 0))
        out['entropy'].append(np.mean(ent))
        out['X2'].append(np.mean(x2, 0))
        out['X3'].append(np.transpose(x3, (1, 0, 2)))        # (k, draws, 4)
        out['evidence'].append(np.transpose(ev))              # (k, draws)
        out['steps'].append(steps)                            # (draws, M)
    arrays = {k: np.array(v) for k, v in out.items()}
    path = WORK / 'features' / f'{cond}.npz'
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, index=np.array([q['index'] for q in qs]), dataset=np.array([q['dataset'] for q in qs]),
                        question_vector=bank([q['question'] for q in qs]),
                        **arrays)
    print(cond, 'questions', len(qs))
