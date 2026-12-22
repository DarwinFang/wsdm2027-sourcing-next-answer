"""Shared helpers: configuration, paths, file I/O and seeded random generators."""
import csv
import json
import zlib
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((REPO / 'config.yaml').read_text())
RAW = REPO / CONFIG['paths']['raw']
WORK = REPO / CONFIG['paths']['work']
DATASETS = CONFIG['datasets']
MODELS = list(CONFIG['models'])
MODES = ['independent', 'list']


def rng(*tag):
    """Generator seeded by the global seed and a tag, so every random step is reproducible."""
    key = '|'.join(map(str, tag)).encode()
    return np.random.default_rng([CONFIG['seed'], zlib.crc32(key)])


def condition(model, mode):
    return f'{model}_{mode}'


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def questions():
    return read_jsonl(WORK / 'questions.jsonl')


def pools(cond):
    """{question index: list of answer texts} for one pool condition."""
    return {p['index']: p['answers'] for p in read_jsonl(WORK / 'pools' / f'{cond}.jsonl')}
