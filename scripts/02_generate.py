"""Generate the answers of one LLM in one mode.

    python scripts/02_generate.py qwen independent
    python scripts/02_generate.py gpt list                      # needs OPENAI_API_KEY
"""
import argparse

import _path  # noqa: F401
from sourcing import generate
from sourcing.utils import MODELS, MODES

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('model', choices=MODELS)
    ap.add_argument('mode', choices=MODES)
    ap.add_argument('--datasets', nargs='*')
    a = ap.parse_args()
    generate.generate(a.model, a.mode, a.datasets)
