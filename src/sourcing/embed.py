"""Embed every question and answer once with multilingual-e5-base; vectors are looked up by exact string."""
import json

import numpy as np

from .utils import CONFIG, WORK, questions, read_jsonl


def all_texts():
    texts = []
    for q in questions():
        texts += q['human']
        texts.append(q['question'])
    for path in sorted((WORK / 'pools').glob('*.jsonl')):
        for p in read_jsonl(path):
            texts += p['answers']
    return sorted(set(texts), key=lambda s: (len(s), s))


def encode(device='cuda', batch_size=32):
    import torch
    from transformers import AutoModel, AutoTokenizer
    name = CONFIG['encoder']
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(device).eval()
    texts = all_texts()
    vecs = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            # E5 expects a 'query: ' prefix; mean pooling over tokens
            inp = tok(['query: ' + t for t in batch], padding=True, truncation=True, max_length=512, return_tensors='pt').to(device)
            hidden = model(**inp).last_hidden_state
            mask = inp['attention_mask'].unsqueeze(-1)
            v = (hidden * mask).sum(1) / mask.sum(1)
            vecs.append(torch.nn.functional.normalize(v, dim=1).float().cpu().numpy())
    out = WORK / 'embeddings'
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'e5.npy', np.concatenate(vecs))
    (out / 'e5.json').write_text(json.dumps(texts, ensure_ascii=False))
    print('embedded', len(texts), 'strings')


class Bank:
    """Unit vectors, looked up by string."""

    def __init__(self):
        texts = json.loads((WORK / 'embeddings' / 'e5.json').read_text())
        self.index = {s: i for i, s in enumerate(texts)}
        v = np.load(WORK / 'embeddings' / 'e5.npy').astype(np.float64)
        self.v = v / np.linalg.norm(v, axis=1, keepdims=True)

    def __call__(self, texts):
        return self.v[[self.index[t] for t in texts]]
