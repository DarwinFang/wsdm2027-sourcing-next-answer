"""LLMJudge: an LLM rates, from 32 pool answers, how likely people are to give different answers."""
import concurrent.futures
import os
import re
import time

import numpy as np

from .replay import llm_orders
from .utils import CONFIG, WORK, append_jsonl, pools, questions, read_jsonl, rng

PROMPT = '''You are assessing the remaining diversity of answers to an open-ended question. Below are 32 answers already collected from language models. Without generating any additional answers, estimate the probability that people will provide answers with substantially different semantic content from these collected answers. Do not judge answer quality or relevance. Output only one integer from 0 to 100, where 0 means almost no chance and 100 means almost certain.

QUESTION:
{question}

COLLECTED ANSWERS:
{answers}

INTEGER:'''


def jobs(cond):
    J = CONFIG['judge']
    ps = pools(cond)
    out = []
    for q in questions():
        if q['index'] not in ps:
            continue
        answers = ps[q['index']]
        orders = llm_orders(cond, q, len(answers))
        for r in range(J['subsets']):
            ids = rng('judge', cond, q['index'], r).choice(orders[r][:CONFIG['replay']['pool_size']], J['answers_shown'], replace=False)
            shown = '\n'.join(f'{i + 1}. {answers[j]}' for i, j in enumerate(ids))
            out.append(dict(id=f'{cond}|{q["index"]}|{r}', index=q['index'], subset=r,
                            prompt=PROMPT.format(question=q['question'], answers=shown)))
    return out


def score(text):
    text = text.strip()
    return int(text) if re.fullmatch(r'100|[1-9]?[0-9]', text) else None


def run(cond, workers=6):
    import httpx
    path = WORK / 'judge' / f'{cond}.jsonl'
    done = {r['id'] for r in read_jsonl(path)}
    todo = [j for j in jobs(cond) if j['id'] not in done]
    client = httpx.Client(base_url='https://api.deepseek.com',
                          headers={'Authorization': 'Bearer ' + os.environ['DEEPSEEK_API_KEY']}, timeout=180)

    def call(job):
        body = dict(model=CONFIG['judge']['model'], messages=[dict(role='user', content=job['prompt'])],
                    temperature=0.0, max_tokens=32, thinking=dict(type='disabled'))
        for attempt in range(5):
            r = client.post('/chat/completions', json=body)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            text = r.json()['choices'][0]['message'].get('content') or ''
            return dict(id=job['id'], index=job['index'], subset=job['subset'], text=text, score=score(text))
        raise RuntimeError('request failed after retries')

    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        for row in ex.map(call, todo):
            append_jsonl(path, row)


def scores(cond, indices):
    """Mean rating per question; NaN unless every subset was rated."""
    by_q = {}
    for r in read_jsonl(WORK / 'judge' / f'{cond}.jsonl'):
        by_q.setdefault(r['index'], {})[r['subset']] = r['score']
    out = []
    for i in indices:
        s = list(by_q.get(int(i), {}).values())
        ok = len(s) == CONFIG['judge']['subsets'] and all(v is not None for v in s)
        out.append(np.mean(s) if ok else np.nan)
    return np.array(out, dtype=float)
