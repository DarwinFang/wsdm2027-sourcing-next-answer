"""Load the four public datasets, keep questions with enough human answers, and clean the text.

Expected layout under data/raw (see data/README.md):
  protoqa-data/data/dev/dev.crowdsourced.jsonl
  crowdea/data/idea/<question>/idea.tsv
  hashtagwars/{trial_data,train_data,gold_data}/**/<topic>.tsv
  antique/antique-collection.txt, antique/antique-train-queries.txt
"""
import collections
import csv
import json
import re

from .utils import CONFIG, RAW, WORK, write_jsonl

CROWDEA_QUESTIONS = {
    'bike': '大学構内で自転車の無秩序な駐輪を減らすにはどうすればよいですか。',
    'cheat': '試験での学生のカンニングを効果的に防ぐにはどうすればよいですか。',
    'meeting': 'チームの会議への遅刻者を減らすにはどうすればよいですか。',
    'night': '夜間に一人で歩くとき、安全を確保するにはどうすればよいですか。',
    'visitor': '言葉の壁に直面する外国人観光客を支援するにはどうすればよいですか。',
}


def clean(text, q):
    """Normalize an answer. Tweets lose URLs, mentions and the hashtag of the topic itself."""
    if q['dataset'] == 'protoqa':
        return text
    if q['dataset'] == 'hashtagwars':
        text = re.sub(r'https?://\S+', ' ', text)
        text = re.sub(re.escape(q['question']) + r'\b', ' ', text, flags=re.I)
        text = re.sub(r'(?i)#pointsme\b|@\w+', ' ', text)
    return ' '.join(text.split())


def load_protoqa():
    path = RAW / 'protoqa-data/data/dev/dev.crowdsourced.jsonl'
    out = []
    for line in path.open():
        d = json.loads(line)
        if sum(c['count'] for c in d['answers']['clusters'].values()) < CONFIG['min_human_answers']:
            continue
        # every raw answer string is replayed as many times as people gave it
        human = [s for s, n in d['answers']['raw'].items() for _ in range(n)]
        out.append(dict(dataset='protoqa', qid=d['metadata']['id'], question=d['question']['original'], human=human))
    return out


def load_crowdea():
    out = []
    for qid, question in CROWDEA_QUESTIONS.items():
        seen = {}
        with (RAW / f'crowdea/data/idea/{qid}/idea.tsv').open() as f:
            for row in csv.DictReader(f, delimiter='\t'):
                seen.setdefault(row['idea_index'], row['idea'])
        out.append(dict(dataset='crowdea', qid=qid, question=question, human=list(seen.values())))
    return out


def load_hashtagwars():
    topics, seen = collections.defaultdict(list), set()
    for split in ['trial_data', 'train_data', 'gold_data']:
        for path in sorted((RAW / 'hashtagwars' / split).rglob('*.tsv')):
            with path.open(newline='') as f:
                for rid, text, _label in csv.reader(f, delimiter='\t', quoting=csv.QUOTE_NONE):
                    if rid not in seen:
                        seen.add(rid)
                        topics[path.stem].append(text)
    return [dict(dataset='hashtagwars', qid=t, question='#' + t.replace('_', ''), topic=t.replace('_', ' '), human=h)
            for t, h in topics.items()]


def load_antique():
    with (RAW / 'antique/antique-train-queries.txt').open() as f:
        queries = dict(line.rstrip('\n').split('\t', 1) for line in f if line.strip())
    answers = collections.defaultdict(list)
    with (RAW / 'antique/antique-collection.txt').open() as f:
        for line in f:
            doc, text = line.rstrip('\n').split('\t', 1)
            qid = doc.split('_')[0]           # answer ids are <question id>_<answer number>
            if qid in queries:
                answers[qid].append(text)
    return [dict(dataset='antique', qid=qid, question=queries[qid], human=h) for qid, h in answers.items()]


def build():
    rows = []
    for load in [load_protoqa, load_crowdea, load_hashtagwars, load_antique]:
        for q in load():
            q['human'] = [clean(t, q) for t in q['human']]
            if len(q['human']) >= CONFIG['min_human_answers']:
                rows.append(q)
    for i, q in enumerate(rows):
        q['index'] = i
    write_jsonl(WORK / 'questions.jsonl', rows)
    counts = collections.Counter(q['dataset'] for q in rows)
    print('questions', dict(counts), 'human answers', sum(len(q['human']) for q in rows))
    return rows
