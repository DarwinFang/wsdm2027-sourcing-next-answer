"""Generate LLM answers and assemble pools of 256 valid answers per question.

Every call is independent of every other call. A pool takes the first 256 valid answers in call
order; questions that are still short receive extra calls.
"""
import concurrent.futures
import os
import time

from . import parsing
from .datasets import clean
from .prompts import prompt
from .utils import CONFIG, MODELS, WORK, append_jsonl, questions, read_jsonl, rng, write_jsonl

GEN = CONFIG['generation']


def pool_name(model, mode):
    return f'{model}_{mode}'


def max_tokens(q, mode):
    return GEN['max_tokens'][mode][q['dataset']]


# ---------------------------------------------------------------- backends
class VLLMBackend:
    def __init__(self, model, temperature):
        from vllm import LLM, SamplingParams
        self.SamplingParams = SamplingParams
        self.temperature = temperature
        self.llm = LLM(model=CONFIG['models'][model]['name'], dtype='bfloat16', seed=CONFIG['seed'],
                       tensor_parallel_size=CONFIG['vllm']['tensor_parallel_size'],
                       max_model_len=CONFIG['vllm']['max_model_len'])
        self.tok = self.llm.get_tokenizer()

    def run(self, jobs):
        chats = [self.tok.apply_chat_template([dict(role='user', content=j['prompt'])], tokenize=False,
                                              add_generation_prompt=True) for j in jobs]
        params = [self.SamplingParams(temperature=self.temperature, top_p=1.0, max_tokens=j['max_tokens'],
                                      seed=int(rng('generate', j['id']).integers(2 ** 31))) for j in jobs]
        outs = self.llm.generate(chats, params, use_tqdm=True)
        return [dict(text=o.outputs[0].text, finish_reason=o.outputs[0].finish_reason) for o in outs]


class APIBackend:
    """DeepSeek chat completions or the OpenAI Responses API, with reasoning turned off."""

    def __init__(self, model, temperature, workers=8):
        import httpx
        spec = CONFIG['models'][model]
        self.kind, self.name, self.temperature, self.workers = spec['backend'], spec['name'], temperature, workers
        if self.kind == 'deepseek':
            url, key = 'https://api.deepseek.com', os.environ['DEEPSEEK_API_KEY']
        else:
            url, key = 'https://api.openai.com/v1', os.environ['OPENAI_API_KEY']
        self.client = httpx.Client(base_url=url, headers={'Authorization': 'Bearer ' + key}, timeout=180)

    def _call(self, job):
        if self.kind == 'deepseek':
            body = dict(model=self.name, messages=[dict(role='user', content=job['prompt'])], temperature=self.temperature,
                        top_p=1.0, max_tokens=job['max_tokens'], thinking=dict(type='disabled'))
            path = '/chat/completions'
        else:
            body = dict(model=self.name, input=job['prompt'], reasoning={'effort': 'none'}, temperature=self.temperature,
                        top_p=1.0, max_output_tokens=job['max_tokens'], store=False)
            path = '/responses'
        for attempt in range(5):
            r = self.client.post(path, json=body)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            obj = r.json()
            if self.kind == 'deepseek':
                choice = obj['choices'][0]
                return dict(text=choice['message'].get('content') or '', finish_reason=choice.get('finish_reason'))
            text = ''.join(c.get('text', '') for item in obj.get('output', []) if item.get('type') == 'message'
                           for c in item.get('content', []))
            return dict(text=text, finish_reason=obj.get('status'))
        raise RuntimeError('request failed after retries')

    def run(self, jobs):
        with concurrent.futures.ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(self._call, jobs))


def backend(model, temperature):
    kind = CONFIG['models'][model]['backend']
    return VLLMBackend(model, temperature) if kind == 'vllm' else APIBackend(model, temperature)


# ---------------------------------------------------------------- pools
def build_pool(qs, raw, mode):
    """First 256 valid, cleaned answers per question, in call order."""
    by_q = {}
    for r in sorted(raw, key=lambda r: (r['index'], r['call'])):
        by_q.setdefault(r['index'], []).extend(parsing.answers(r['text'], mode))
    out = {}
    for q in qs:
        texts = [clean(t, q) for t in by_q.get(q['index'], [])]
        out[q['index']] = [t for t in texts if t][:GEN['answers_per_pool']]
    return out


def generate(model, mode, datasets=None):
    """Generate one pool condition and write work/pools/<condition>.jsonl."""
    name = pool_name(model, mode)
    qs = [q for q in questions() if datasets is None or q['dataset'] in datasets]
    raw_path = WORK / 'raw' / f'{name}.jsonl'
    calls = GEN['answers_per_pool'] if mode == 'independent' else GEN['answers_per_pool'] // GEN['list_size']
    engine = None

    def job(q, call):
        return dict(id=f'{name}|{q["index"]}|{call}', index=q['index'], call=call,
                    prompt=prompt(q, mode), max_tokens=max_tokens(q, mode))

    def run(jobs):
        nonlocal engine
        done = {r['id'] for r in read_jsonl(raw_path)}
        jobs = [j for j in jobs if j['id'] not in done]
        if not jobs:
            return
        engine = engine or backend(model, CONFIG['generation']['temperature'])
        for j, out in zip(jobs, engine.run(jobs)):
            append_jsonl(raw_path, dict(id=j['id'], index=j['index'], call=j['call'], **out))

    run([job(q, c) for q in qs for c in range(calls)])
    for extra in range(GEN['max_extra_calls']):
        raw = read_jsonl(raw_path)
        pool = build_pool(qs, raw, mode)
        short = [q for q in qs if len(pool[q['index']]) < GEN['answers_per_pool']]
        if not short:
            break
        run([job(q, calls + extra) for q in short])
    pool = build_pool(qs, read_jsonl(raw_path), mode)
    write_jsonl(WORK / 'pools' / f'{name}.jsonl', [dict(index=i, answers=a) for i, a in pool.items()])
    print(name, 'questions', len(pool), 'short pools', sum(len(a) < GEN['answers_per_pool'] for a in pool.values()))


def mix(mode, models=MODELS):
    """Mixed pool: 51 or 52 answers sampled from each model's pool, then shuffled."""
    sources = {m: {p['index']: p['answers'] for p in read_jsonl(WORK / 'pools' / f'{m}_{mode}.jsonl')} for m in models}
    n = GEN['answers_per_pool']
    rows = []
    for q in questions():
        r = rng('mix', mode, q['index'])
        base, extra = divmod(n, len(models))
        start = int(r.integers(len(models)))
        answers = []
        for i, m in enumerate(models):
            k = base + int((i - start) % len(models) < extra)
            src = sources[m][q['index']]
            answers += [src[j] for j in r.choice(len(src), k, replace=False)]
        rows.append(dict(index=q['index'], answers=[answers[j] for j in r.permutation(n)]))
    write_jsonl(WORK / 'pools' / f'mixed_{mode}.jsonl', rows)
