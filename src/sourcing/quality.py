"""Blind quality ratings of human and Mixed List answers, and the exchange ratio without low-rated answers."""
import concurrent.futures
import json
import os
import re
import time

import numpy as np

from .embed import Bank
from .replay import llm_orders, similarity
from .utils import CONFIG, WORK, append_jsonl, pools, questions, read_jsonl, rng, write_csv

QC = CONFIG['quality']
POOL = 'mixed_list'

NOTES = {
    'protoqa': 'The question is from a survey that asks ordinary people for short answers. A good answer is a plausible, common-sense response to it.',
    'crowdea': 'The question asks for ideas to solve a problem, and the answers may be in Japanese. A good answer is a concrete and feasible idea for this problem.',
    'hashtagwars': 'The question is a hashtag from a game in which people write funny tweets for the hashtag. A good answer is a coherent joke that fits the hashtag. Do not penalize crude or offensive humor.',
    'antique': 'The question was posted on a community question answering site. A good answer is responsive and helpful to the person who asked.',
}
PROMPT = '''You are rating answers to an open-ended question. Each answer was written independently. Rate each answer on its own, and do not reward or penalize an answer for its length or writing style alone.

{note}

Scale:
0 = does not address the question (off-topic, empty, or nonsensical)
1 = addresses the question, but poorly (barely relevant, unclear, or clearly unhelpful)
2 = acceptable
3 = good

QUESTION:
{question}

ANSWERS:
{answers}

Return only a JSON array of {n} integers from 0 to 3, one for each answer in the given order.'''


def jobs():
    """Every distinct answer of a question is rated once; human and LLM answers are shuffled together."""
    ps = pools(POOL)
    out = []
    for q in questions():
        texts = sorted(set(q['human']) | set(ps[q['index']]))
        texts = [texts[i] for i in rng('quality', q['index']).permutation(len(texts))]
        chunk, size = [], 0
        for t in texts + [None]:
            if chunk and (t is None or len(chunk) >= QC['answers_per_request'] or size + len(t) > QC['max_chars_per_request']):
                shown = '\n'.join(f'{i + 1}. ' + ' '.join(c.split()) for i, c in enumerate(chunk))
                out.append(dict(id=f'{q["index"]}|{len(out)}', index=q['index'], texts=chunk,
                                prompt=PROMPT.format(note=NOTES[q['dataset']], question=q['question'], answers=shown, n=len(chunk))))
                chunk, size = [], 0
            if t is not None:
                chunk.append(t)
                size += len(t)
    return out


def parse(text, n):
    m = re.search(r'\[[\s\S]*?\]', text or '')
    try:
        v = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None
    ok = isinstance(v, list) and len(v) == n and all(isinstance(x, int) and 0 <= x <= 3 for x in v)
    return v if ok else None


def rate(workers=8):
    import httpx
    path = WORK / 'quality' / 'ratings.jsonl'
    client = httpx.Client(base_url='https://api.openai.com/v1',
                          headers={'Authorization': 'Bearer ' + os.environ['OPENAI_API_KEY']}, timeout=180)

    def call(job):
        body = dict(model=QC['model'], input=job['prompt'], reasoning={'effort': QC['reasoning_effort']},
                    max_output_tokens=4000, store=False)
        for attempt in range(5):
            r = client.post('/responses', json=body)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            obj = r.json()
            text = ''.join(c.get('text', '') for item in obj.get('output', []) if item.get('type') == 'message'
                           for c in item.get('content', []))
            return dict(id=job['id'], index=job['index'], texts=job['texts'], scores=parse(text, len(job['texts'])))
        raise RuntimeError('request failed after retries')

    for attempt in range(2):            # a second pass re-asks requests whose output could not be parsed
        done = {r['id'] for r in read_jsonl(path) if r['scores'] is not None}
        todo = [j for j in jobs() if j['id'] not in done]
        with concurrent.futures.ThreadPoolExecutor(workers) as ex:
            for row in ex.map(call, todo):
                append_jsonl(path, row)


def ratings():
    out = {}
    for r in read_jsonl(WORK / 'quality' / 'ratings.jsonl'):
        if r['scores'] is not None:
            out.update({(r['index'], t): s for t, s in zip(r['texts'], r['scores'])})
    return out


def filtered_ratio(threshold=2):
    """Share of acceptable answers and R(192, 0) before and after removing answers rated below `threshold`.

    Low-rated answers are removed from the pool, from the held-out LLM answers and from the human
    answers. Each occurrence of a repeated answer carries the rating of its text.
    """
    sc, bank, ps = ratings(), Bank(), pools(POOL)
    n = CONFIG['replay']['pool_size']
    per_q, share = [], {}
    for q in questions():
        answers, humans = ps[q['index']], q['human']
        okL = np.array([sc[(q['index'], t)] >= threshold for t in answers])
        okH = np.array([sc[(q['index'], t)] >= threshold for t in humans])
        share.setdefault(q['dataset'], [[], []])
        share[q['dataset']][0] += okH.tolist()
        share[q['dataset']][1] += okL.tolist()
        L, H = bank(answers), bank(humans)
        SLL, SHL = similarity(answers, L, answers, L), similarity(humans, H, answers, L)
        res = {'all': [], 'filtered': []}
        for lo in llm_orders(POOL, q, len(answers)):
            for key, (kl, kh) in {'all': (np.ones_like(okL), np.ones_like(okH)), 'filtered': (okL, okH)}.items():
                pool, held = [i for i in lo[:n] if kl[i]], [i for i in lo[n:] if kl[i]]
                if pool and held and kh.any():
                    res[key].append(((1 - SHL[kh][:, pool].max(1)).mean(), (1 - SLL[np.ix_(held, pool)].max(1)).mean()))
        per_q.append(dict(dataset=q['dataset'], **{k: np.mean(v, 0) if v else None for k, v in res.items()}))
    rows = []
    for d, (h, l) in share.items():
        def ratio(key):
            v = np.array([r[key] for r in per_q if r['dataset'] == d and r[key] is not None])
            return v[:, 0].mean() / v[:, 1].mean()
        rows.append(dict(dataset=d, acceptable_human=np.mean(h), acceptable_llm=np.mean(l), R_all=ratio('all'), R_filtered=ratio('filtered')))
    write_csv(WORK / 'results' / 'quality.csv', rows)
    return rows
