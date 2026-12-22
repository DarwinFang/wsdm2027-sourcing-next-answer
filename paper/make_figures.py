"""Figures 2 and 3, typeset with LaTeX in Linux Libertine to match the paper."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import matplotlib  # noqa: E402

matplotlib.use('pgf')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FormatStrFormatter, MaxNLocator  # noqa: E402

from sourcing.results import human_gain_curve, saturation  # noqa: E402
from sourcing.utils import DATASETS, WORK  # noqa: E402

PRE = r'\usepackage[T1]{fontenc}\usepackage[tt=false,type1=true]{libertine}\usepackage[libertine]{newtxmath}'
FS = 7
plt.rcParams.update({
    'text.usetex': True, 'pgf.texsystem': 'pdflatex', 'pgf.rcfonts': False, 'pgf.preamble': PRE, 'text.latex.preamble': PRE,
    'font.family': 'serif', 'font.size': FS, 'axes.titlesize': FS + 0.5, 'axes.labelsize': FS, 'xtick.labelsize': FS,
    'ytick.labelsize': FS, 'legend.fontsize': FS, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.major.pad': 2, 'ytick.major.pad': 2, 'axes.titlepad': 3,
    'lines.linewidth': 1.0})
WIDTH = 241.14749 / 72.27        # acmart column width in inches
NAMES = dict(protoqa='ProtoQA', crowdea='CrowDEA', hashtagwars=r'\#HashtagWars', antique='ANTIQUE')
GREEN = '#1b7837'
GRID = dict(alpha=.2, linewidth=0.5)
OUT = WORK / 'figures'


def panels(sharey, height):
    fig, axs = plt.subplots(2, 2, figsize=(WIDTH, height), sharex=True, sharey=sharey, layout='constrained')
    fig.get_layout_engine().set(h_pad=0.02, w_pad=0.02, hspace=0.02, wspace=0.03)
    return fig, axs


def legend(fig, ax, ncol):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc='outside upper center', ncol=ncol, frameon=False, handlelength=1.6, columnspacing=1.0,
               handletextpad=0.4, borderaxespad=0.2)


def saturation_figure():
    curves = {c: saturation(c) for c in ['qwen_independent', 'qwen_list', 'mixed_list']}
    fig, axs = panels(sharey=True, height=2.5)
    for ax, d in zip(axs.flat, DATASETS):
        for c, label, col in [('qwen_independent', r'Qwen \textsc{Ind}', '#2166ac'), ('qwen_list', r'Qwen \textsc{List}', '#d6604d'),
                              ('mixed_list', r'\textsc{Mixed} \textsc{List}', GREEN)]:
            y = curves[c][d]
            ax.plot(range(1, len(y) + 1), y, label=label, color=col)
        ax.axvline(192, color='#8c8c8c', linewidth=0.6, linestyle=':', zorder=0)
        ax.set_title(NAMES[d])
        ax.set_xticks([0, 100, 200])
        ax.set_yticks([0, 0.5, 1])
        ax.set_yticklabels(['0', '0.5', '1'])
        ax.set_ylim(0, 1.05)
        ax.tick_params(labelbottom=True)
        ax.grid(**GRID)
    fig.supxlabel(r'Number of LLM answers $n$', fontsize=FS)
    legend(fig, axs[0, 0], 3)
    fig.savefig(OUT / 'saturation.pdf')


def human_gain_figure():
    curves = human_gain_curve('mixed_list')
    fig, axs = panels(sharey=False, height=2.3)
    for ax, d in zip(axs.flat, DATASETS):
        c = curves[d]
        ax.plot(c['m'], c['gH'], 'o-', color='#7b3294', markersize=2.6, label=r'Next human answer, $g_H(192,m)$')
        ax.axhline(c['gL'], color=GREEN, linestyle='--', label=r'Next LLM answer, $g_L(192,0)$')
        ax.set_title(NAMES[d])
        ax.set_xticks([0, 10, 20])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.tick_params(labelbottom=True)
        ax.grid(**GRID)
    fig.supxlabel(r'Number of human answers $m$', fontsize=FS)
    legend(fig, axs[0, 0], 2)
    fig.savefig(OUT / 'human_gain.pdf')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    saturation_figure()
    human_gain_figure()
    print('wrote', OUT)
