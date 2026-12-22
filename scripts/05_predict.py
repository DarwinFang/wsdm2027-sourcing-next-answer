"""RQ2 and RQ3 on the Qwen pools (and Pool on the Mixed List pools). LLMJudge needs DEEPSEEK_API_KEY."""
import argparse

import _path  # noqa: F401
from sourcing import features, llm_judge, predict

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-judge', action='store_true')
    a = ap.parse_args()
    for cond in ['qwen_independent', 'qwen_list', 'mixed_list']:
        features.build(cond)
        if not a.skip_judge:
            llm_judge.run(cond)
        predict.evaluate(cond)
