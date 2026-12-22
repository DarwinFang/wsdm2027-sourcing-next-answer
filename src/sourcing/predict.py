"""RQ2 and RQ3: rank questions by their human gain, with and without a pilot of human answers.

Methods are evaluated within each dataset by 5-fold cross-validation over questions, repeated 10
times. The Spearman correlation between scores and targets is computed over all questions of a
dataset for each repetition (and, with a pilot, for each replay draw) and then averaged.
"""
import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import KFold

from . import llm_judge
from .features import POOL_FEATURES
from .utils import CONFIG, WORK, rng, write_csv

PRED = CONFIG['prediction']
LENGTH = [POOL_FEATURES.index('mean_length'), POOL_FEATURES.index('sd_length')]


# ---------------------------------------------------------------- ridge regression
def fit(X, y, alpha):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    A = (X - mu) / sd
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    coef = Vt.T @ (s / (s ** 2 + alpha) * (U.T @ (y - y.mean())))
    return lambda Z: ((Z - mu) / sd) @ coef + y.mean()


def clip(p, y):
    return np.clip(p, 0.5 * y.min(), 2 * y.max())


def ridge(X, y, groups, tag):
    """Ridge with the penalty chosen by 5-fold cross-validation (mean absolute error) within the training set."""
    unique = np.unique(groups)
    folds = KFold(min(PRED['folds'], len(unique)), shuffle=True, random_state=int(rng('inner', tag).integers(2 ** 31)))
    loss = np.zeros(len(PRED['ridge_alphas']))
    for a, b in folds.split(unique):
        tr, te = np.isin(groups, unique[a]), np.isin(groups, unique[b])
        for i, alpha in enumerate(PRED['ridge_alphas']):
            loss[i] += np.abs(clip(fit(X[tr], y[tr], alpha)(X[te]), y[tr]) - y[te]).sum()
    model = fit(X, y, PRED['ridge_alphas'][int(np.argmin(loss))])
    return lambda Z: clip(model(Z), y)


def linear(x, y):
    a, b = np.polyfit(x, y, 1)
    return lambda z: clip(a * z + b, y)


# ---------------------------------------------------------------- methods
def fold_predictions(F, judge, tr, te, tag):
    """Scores for the test questions: zero-pilot scores (n,), and pilot scores (n, draws) for each pilot size."""
    X1, X2, QV = F['X1'], F['X2'], F['question_vector']
    X = np.column_stack([X1, X2])
    nolen = [j for j in range(X.shape[1]) if j not in LENGTH]
    steps = F['steps']                                         # (questions, draws, M)
    y0 = steps.sum(2).mean(1)                                  # Y_q
    draws = steps.shape[1]
    r = rng('random', tag)
    zero = {
        'Random': r.normal(size=len(te)),
        'Length': ridge(X1[tr][:, LENGTH], y0[tr], tr, tag + 'len')(X1[te][:, LENGTH]),
        'QueryEmb': ridge(QV[tr], y0[tr], tr, tag + 'query')(QV[te]),
        'LogDet': X1[te, POOL_FEATURES.index('logdet')],
        'PairDist': X1[te, POOL_FEATURES.index('mean_pairwise_distance')],
        'StrEntropy': F['entropy'][te],
        'LLMJudge': judge[te],
        'Pool': ridge(X1[tr], y0[tr], tr, tag + 'pool')(X1[te]),
    }
    pilot = {}
    if X2.shape[1] == 0:                                       # no reference pools: Pool+ is undefined
        return zero, pilot
    zero['Pool+'] = ridge(X[tr], y0[tr], tr, tag + 'poolx')(X[te])
    zero['Pool+ (no length)'] = ridge(X[tr][:, nolen], y0[tr], tr, tag + 'nolen')(X[te][:, nolen])
    for ki, k in enumerate(PRED['pilot_sizes']):
        yk = steps[:, :, k:].sum(2)                            # gain of the remaining M - k answers
        ev = F['evidence'][:, ki]                              # (questions, draws)
        x4 = np.concatenate([np.repeat(X[:, None], draws, 1), F['X3'][:, ki]], axis=2)
        pilot[k] = {
            'Random': r.normal(size=(len(te), draws)),
            'Pool+': np.repeat(ridge(X[tr], yk[tr].mean(1), tr, tag + f'poolx{k}')(X[te])[:, None], draws, 1),
            'Pilot': linear(ev[tr].ravel(), yk[tr].ravel())(ev[te]),
            'Pool+Pilot': ridge(x4[tr].reshape(-1, x4.shape[2]), yk[tr].ravel(), np.repeat(tr, draws), tag + f'both{k}')(
                x4[te].reshape(-1, x4.shape[2])).reshape(len(te), draws),
        }
    return zero, pilot


def spearman(p, y):
    ok = np.isfinite(p)
    return spearmanr(p[ok], y[ok])[0] if ok.sum() > 2 else np.nan


# ---------------------------------------------------------------- budget strategies
def budget_values(prior, pilot, t3, t20, per_question):
    """Total gain of four ways to spend `per_question` human answers per question on average.

    A: 20 answers for random questions (expected value); B: 20 answers for the questions ranked
    highest by `prior`; C: 3 pilot answers everywhere, then 17 more for the questions ranked highest
    by `pilot`; O: the best possible choice of 0, 3 or 20 answers per question (oracle).
    """
    n = len(prior)
    H = per_question * n
    full = min(n, H // 20)
    A = t20.sum() * full / n
    B = t20[np.argsort(-prior, kind='stable')[:full]].sum()
    complete = min(n, max(0, (H - 3 * n) // 17))
    top = np.argsort(-pilot, kind='stable')[:complete]
    C = t3.sum() + (t20[top] - t3[top]).sum()
    dp = np.full(H + 1, -np.inf)
    dp[0] = 0.0
    for a, b in zip(t3, t20):
        nxt = dp.copy()
        nxt[3:] = np.maximum(nxt[3:], dp[:-3] + a)
        nxt[20:] = np.maximum(nxt[20:], dp[:-20] + b)
        dp = nxt
    return A, B, C, dp.max()


# ---------------------------------------------------------------- driver
def evaluate(cond, datasets=('protoqa', 'hashtagwars')):
    F = dict(np.load(WORK / 'features' / f'{cond}.npz'))
    judge = llm_judge.scores(cond, F['index']) if (WORK / 'judge' / f'{cond}.jsonl').exists() else np.full(len(F['index']), np.nan)
    rows, budget = [], []
    for d in datasets:
        ids = np.flatnonzero(F['dataset'] == d)
        steps = F['steps'][ids]
        y0, draws = steps.sum(2).mean(1), steps.shape[1]
        rho = {}
        world_values = []
        for rep in range(PRED['repeats']):
            folds = KFold(PRED['folds'], shuffle=True, random_state=int(rng('outer', cond, d, rep).integers(2 ** 31)))
            zero, pilots = {}, {}
            for f, (a, b) in enumerate(folds.split(ids)):
                z, p = fold_predictions(F, judge, ids[a], ids[b], f'{cond}|{d}|{rep}|{f}')
                for name, v in z.items():
                    zero.setdefault(name, np.full(len(ids), np.nan))[b] = v
                for k, methods in p.items():
                    for name, v in methods.items():
                        pilots.setdefault(k, {}).setdefault(name, np.full((len(ids), draws), np.nan))[b] = v
            for name, p in zero.items():
                rho.setdefault(('zero', 0, name), []).append(spearman(p, y0))
            for k, methods in pilots.items():
                yk = steps[:, :, k:].sum(2)
                for name, p in methods.items():
                    rho.setdefault(('pilot', k, name), []).extend(spearman(p[:, w], yk[:, w]) for w in range(draws))
            if pilots:
                for w in range(draws):
                    t3, t20 = steps[:, w, :3].sum(1), steps[:, w].sum(1)
                    world_values.append(budget_values(zero['Pool+'], pilots[3]['Pool+Pilot'][:, w], t3, t20,
                                                      PRED['budget_per_question']))
        for (setting, k, name), values in rho.items():
            rows.append(dict(condition=cond, dataset=d, setting=setting, pilot=k, method=name, spearman=np.nanmean(values)))
        if world_values:
            A, B, C, O = np.mean(world_values, 0)
            for name, v in [('Select by Pool+', B), ('Pilot, then select', C)]:
                budget.append(dict(condition=cond, dataset=d, strategy=name, share_of_oracle_gain=(v - A) / (O - A)))
    write_csv(WORK / 'results' / f'prediction_{cond}.csv', rows)
    if budget:
        write_csv(WORK / 'results' / f'budget_{cond}.csv', budget)
