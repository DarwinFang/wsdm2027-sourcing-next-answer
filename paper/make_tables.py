"""Write the LaTeX rows of Tables 1-3 and print the numbers quoted in the text."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np  # noqa: E402

from sourcing.results import POOLS, exchange_ratio  # noqa: E402
from sourcing.utils import CONFIG, DATASETS, WORK, read_csv  # noqa: E402

NAMES = dict(protoqa='ProtoQA', crowdea='CrowDEA', hashtagwars='\\#HashtagWars', antique='ANTIQUE')
OUT = WORK / 'tables'


def table1():
    sizes = CONFIG['replay']['pool_sizes']
    ratios = {(p, mode, n): exchange_ratio(f'{p}_{mode}', n=n)
              for p in POOLS for mode in ['independent', 'list'] for n in sizes}
    sources = dict(qwen='Qwen', glm='GLM', gemma='Gemma', deepseek='DeepSeek', gpt='GPT', mixed=r'\textsc{Mixed}')
    lines = []
    for p in POOLS:
        for j, n in enumerate(sizes):
            first = f'\\multirow{{{len(sizes)}}}{{*}}{{{sources[p]}}}' if j == 0 else ''
            values = [f'{ratios[p, mode, n][d]["R"]:.2f}' for d in DATASETS for mode in ['independent', 'list']]
            lines.append(f'{first} & {n} & ' + ' & '.join(values) + ' \\\\')
    return '\n'.join(lines)


def table2():
    rows = {}
    for cond in ['qwen_independent', 'qwen_list']:
        for r in read_csv(WORK / 'results' / f'prediction_{cond}.csv'):
            rows[cond, r['dataset'], r['setting'], int(r['pilot']), r['method']] = float(r['spearman'])
        for r in read_csv(WORK / 'results' / f'budget_{cond}.csv'):
            rows[cond, r['dataset'], 'budget', 6, r['strategy']] = float(r['share_of_oracle_gain'])
    cells = [(c, d) for c in ['qwen_independent', 'qwen_list'] for d in ['protoqa', 'hashtagwars']]
    blocks = [('zero', 0, ['Random', 'Length', 'QueryEmb', 'LogDet', 'PairDist', 'StrEntropy', 'LLMJudge', 'Pool', 'Pool+']),
              ('pilot', 5, ['Pool+', 'Pilot', 'Pool+Pilot']),
              ('budget', 6, ['Select by Pool+', 'Pilot, then select'])]
    lines = []
    for setting, k, methods in blocks:
        for m in methods:
            lines.append(m + ' & ' + ' & '.join(f'{rows[c, d, setting, k, m]:.3f}' for c, d in cells) + ' \\\\')
        lines.append('\\midrule')
    return '\n'.join(lines[:-1])


def table3():
    return '\n'.join(f'{NAMES[r["dataset"]]} & {float(r["acceptable_human"]):.2f} & {float(r["acceptable_llm"]):.2f} & '
                     f'{float(r["R_all"]):.2f} & {float(r["R_filtered"]):.2f} \\\\' for r in read_csv(WORK / 'results' / 'quality.csv'))


def text_numbers():
    for n in CONFIG['replay']['pool_sizes']:
        print(f'Mixed List R, n={n}:', {d: round(v['R'], 2) for d, v in exchange_ratio('mixed_list', n=n).items()})
    mixed = exchange_ratio('mixed_list')
    print('Mixed List R:', {d: round(v['R'], 2) for d, v in mixed.items()})
    print('Mixed List lower quartile:', {d: round(v['lower_quartile'], 2) for d, v in mixed.items()})


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for name, make in [('table1', table1), ('table2', table2), ('table3', table3)]:
        try:
            (OUT / f'{name}.tex').write_text(make() + '\n')
            print('wrote', OUT / f'{name}.tex')
        except FileNotFoundError as e:
            print('skip', name, '(missing', Path(e.filename).name + ')')
    text_numbers()
