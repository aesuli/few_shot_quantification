import argparse
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import friedmanchisquare, rankdata, studentized_range

from experiment_utils import dataset_group
from method_registry import METHOD_ORDER, method_supports_setting
from results_io import dataset_scores, load_run_rows


# Each dataset contributes a single observation: for each dataset and method, the errors are averaged
# across the test samples, the ten few-shot samples, and the few-shot sizes of the panel. The one-shot
# setup is analyzed separately, because only seven methods can be used when n=1.
PANELS = {
    'few_shot': ['few-2', 'few-3', 'few-5', 'few-10'],
    'one_shot': ['few-1'],
}
PANEL_LABELS = {'few_shot': r'2,3,5,10', 'one_shot': '1'}
GROUPS = [('uci_binary', 'Binary'), ('uci_multiclass', 'Multiclass')]
MEASURES = [('mae', 'MAE'), ('mrae', 'MRAE')]
FONT_SIZE = 7


def critical_difference(k_methods, n_tasks, alpha=0.05):
    """
    Nemenyi critical difference.

    CD = q_alpha * sqrt(k*(k+1)/(6*N))
    with q_alpha from the Studentized range distribution.
    """
    q_alpha = studentized_range.isf(alpha, k_methods, np.inf) / math.sqrt(2.0)
    return float(q_alpha * math.sqrt(k_methods * (k_methods + 1) / (6.0 * n_tasks)))


def non_significant_intervals(sorted_ranks, cd):
    """
    Build maximal contiguous intervals where rank span <= CD.

    sorted_ranks: list of (method, rank) sorted by rank ascending.
    """
    intervals = []
    n = len(sorted_ranks)
    for i in range(n):
        max_j = i
        for j in range(i + 1, n):
            if sorted_ranks[j][1] - sorted_ranks[i][1] <= cd:
                max_j = j
            else:
                break
        if max_j > i:
            intervals.append((i, max_j))

    maximal = []
    for interval in intervals:
        contained = False
        for other in intervals:
            if other == interval:
                continue
            if other[0] <= interval[0] and other[1] >= interval[1]:
                contained = True
                break
        if not contained:
            maximal.append(interval)

    return maximal


def build_matrix(scores, group, panel):
    """Rows are datasets, columns are the methods that can be used in the panel."""
    n_shots_names = PANELS[panel]
    n_classes = 2 if group == 'uci_binary' else 3
    min_class_support = 1 if panel == 'one_shot' else 2
    methods = [m for m in METHOD_ORDER if method_supports_setting(m, n_classes, min_class_support)]
    datasets = sorted({d for (d, _, _) in scores if dataset_group(d) == group})
    matrix = []
    for dataset in datasets:
        values = [[scores.get((dataset, n, m), {}).get('mean') for n in n_shots_names] for m in methods]
        if any(v is None for row in values for v in row):
            raise ValueError(f'{dataset}: missing results for the {panel} panel')
        matrix.append([float(np.mean(row)) for row in values])
    return datasets, methods, np.asarray(matrix, dtype=float)


def friedman_nemenyi(matrix, alpha):
    statistic, p_value = friedmanchisquare(*[matrix[:, i] for i in range(matrix.shape[1])])
    ranks = np.asarray([rankdata(row, method='average') for row in matrix])
    average_ranks = ranks.mean(axis=0)
    cd = critical_difference(matrix.shape[1], matrix.shape[0], alpha=alpha)
    pairs = 0
    if p_value <= alpha:
        k = len(average_ranks)
        pairs = sum(abs(average_ranks[i] - average_ranks[j]) > cd for i in range(k) for j in range(i + 1, k))
    return {
        'statistic': float(statistic),
        'p_value': float(p_value),
        'ranks': ranks,
        'average_ranks': average_ranks,
        'cd': cd,
        'pairs': int(pairs),
    }


def draw(ax, methods, avg_ranks, cd, title):
    pairs = sorted(zip(methods, avg_ranks), key=lambda x: x[1])
    k = len(pairs)
    x_min, x_max = 1.0, float(k)

    ax.hlines(0, x_min, x_max, color='black', lw=1.0)
    for r in range(1, k + 1):
        ax.vlines(r, -0.04, 0.04, color='black', lw=0.7)
        ax.text(r, -0.07, str(r), ha='center', va='top', fontsize=FONT_SIZE)

    cd_y = -0.32
    ax.hlines(cd_y, x_min, x_min + cd, color='black', lw=1.3)
    ax.vlines([x_min, x_min + cd], cd_y - 0.03, cd_y + 0.03, color='black', lw=0.9)
    ax.text(x_min + cd + 0.15, cd_y, f'CD = {cd:.2f}', ha='left', va='center', fontsize=FONT_SIZE)

    left = pairs[:(k + 1) // 2]
    right = pairs[(k + 1) // 2:]
    step, y_start = 0.12, 0.30
    pad = 0.06 * (k - 1)
    for i, (method, rank) in enumerate(left):
        y = y_start + i * step
        ax.vlines(rank, 0, y, color='black', lw=0.6)
        ax.hlines(y, x_min - pad, rank, color='black', lw=0.6)
        ax.text(x_min - pad * 1.1, y, f'{method} ({rank:.2f})', ha='right', va='center', fontsize=FONT_SIZE)
    for i, (method, rank) in enumerate(right):
        y = y_start + (len(right) - 1 - i) * step
        ax.vlines(rank, 0, y, color='black', lw=0.6)
        ax.hlines(y, rank, x_max + pad, color='black', lw=0.6)
        ax.text(x_max + pad * 1.1, y, f'{method} ({rank:.2f})', ha='left', va='center', fontsize=FONT_SIZE)

    for idx, (i0, i1) in enumerate(non_significant_intervals(pairs, cd)):
        ax.hlines(0.06 + idx * 0.035, pairs[i0][1] - 0.03, pairs[i1][1] + 0.03, color='black', lw=1.4)

    ax.set_title(title, fontsize=FONT_SIZE + 1)
    ax.set_xlim(x_min - 0.40 * (k - 1), x_max + 0.40 * (k - 1))
    ax.set_ylim(cd_y - 0.08, y_start + 5 * step + 0.06)
    ax.axis('off')


def cd_figures(results, output_dir):
    """One figure per measure: binary (left) and multiclass (right), n in {2,3,5,10} (top) and n=1 (bottom)."""
    for metric, _ in MEASURES:
        fig, axes = plt.subplots(2, 2, figsize=(8.0, 3.7))
        for row, panel in enumerate(['few_shot', 'one_shot']):
            for col, (group, label) in enumerate(GROUPS):
                r = results[(group, metric, panel)]
                n_label = r'$n\in\{2,3,5,10\}$' if panel == 'few_shot' else r'$n=1$'
                draw(axes[row, col], r['methods'], r['average_ranks'], r['cd'], f'{label}, {n_label}')
        fig.tight_layout(h_pad=1.2, w_pad=0.5)
        path = os.path.join(output_dir, f'cd_{metric}.pdf')
        fig.savefig(path, bbox_inches='tight')
        plt.close(fig)
        print(f'wrote {path}')


def rank_distribution_figure(results, output_dir):
    """Distribution across datasets of the rank of each method, n in {2,3,5,10}."""
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.4), sharey=True)
    panels = [(group, metric, f'({letter}) {glabel}, {mlabel}')
              for letter, ((group, glabel), (metric, mlabel)) in zip('abcd', [(g, m) for g in GROUPS for m in MEASURES])]
    for ax, (group, metric, title) in zip(axes.flat, panels):
        r = results[(group, metric, 'few_shot')]
        values = [r['ranks'][:, i] for i in range(len(r['methods']))]
        boxes = ax.boxplot(
            values,
            tick_labels=r['methods'],
            showfliers=False,
            patch_artist=True,
            medianprops={'color': '#C44E52', 'linewidth': 1.4},
            boxprops={'facecolor': '#F3F3F3', 'edgecolor': '#333333'},
            whiskerprops={'color': '#333333'},
            capprops={'color': '#333333'},
        )
        for box in boxes['boxes']:
            box.set_linewidth(1.0)
        for x, method_values in enumerate(values, start=1):
            jitter = np.linspace(-0.13, 0.13, len(method_values))
            ax.scatter(x + jitter, method_values, s=10, alpha=0.45, color='#2A6FAD', linewidths=0)
        ax.set_title(title, fontsize=11)
        ax.grid(axis='y', color='#D9D9D9', linewidth=0.6, alpha=0.75)
        ax.tick_params(axis='x', rotation=42, labelsize=8)
        ax.tick_params(axis='y', labelsize=8)
        ax.set_axisbelow(True)
        ax.set_ylim(0.5, len(METHOD_ORDER) + 0.5)
        ax.set_yticks(range(1, len(METHOD_ORDER) + 1))
    axes[0, 0].set_ylabel('Task rank (lower is better)', fontsize=9)
    axes[1, 0].set_ylabel('Task rank (lower is better)', fontsize=9)
    fig.tight_layout(h_pad=1.5, w_pad=1.0)
    path = os.path.join(output_dir, 'few_shot_rank_distributions.pdf')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {path}')


def latex_p_value(p):
    if p >= 0.001:
        return rf'\({p:.3f}\)'
    mantissa, exponent = f'{p:.2e}'.split('e')
    return rf'\({mantissa}\times10^{{{int(exponent)}}}\)'


def summary_table(results, alpha, output_dir):
    lines = [
        r'\begin{table}[t]',
        r'\centering',
        r'\caption{Friedman tests on the average ranks of the methods. The last column reports the number of '
        r'pairs of methods whose difference in average rank is larger than the Critical Difference '
        rf'(\(\alpha={alpha}\)).}}',
        r'\label{tab:statistical_summary}',
        r'\setlength{\tabcolsep}{4pt}',
        r'\begin{tabular}{lllrrrrrr}',
        r'\toprule',
        r'Datasets & Measure & \(n\) & Datasets & Methods & \(\chi^2_F\) & Friedman \(p\) & CD & Pairs \\',
        r'\midrule',
    ]
    for index, panel in enumerate(['few_shot', 'one_shot']):
        if index > 0:
            lines.append(r'\addlinespace')
        for group, glabel in GROUPS:
            for metric, mlabel in MEASURES:
                r = results[(group, metric, panel)]
                lines.append(
                    f"{glabel} & {mlabel} & \\({PANEL_LABELS[panel]}\\) & {r['n_datasets']} & {len(r['methods'])} & "
                    f"{r['statistic']:.2f} & {latex_p_value(r['p_value'])} & {r['cd']:.2f} & {r['pairs']} \\\\"
                )
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    path = os.path.join(output_dir, 'statistical_summary.tex')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f'wrote {path}')


def main():
    parser = argparse.ArgumentParser(
        description='Friedman tests and Critical Difference diagrams on the UCI datasets, for MAE and MRAE, '
                    'for n in {2,3,5,10} and for n=1, and distribution of the ranks of the methods.'
    )
    parser.add_argument('--results-dir', type=str, default='./results', help='Directory containing result subfolders.')
    parser.add_argument('--output-dir', type=str, default='./tables', help='Output directory for tables and figures.')
    parser.add_argument('--alpha', type=float, default=0.05, help='Alpha for Nemenyi critical difference.')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    scores = dataset_scores(load_run_rows(args.results_dir))

    results = {}
    for group, glabel in GROUPS:
        for metric, mlabel in MEASURES:
            for panel in PANELS:
                datasets, methods, matrix = build_matrix(scores[metric], group, panel)
                r = friedman_nemenyi(matrix, args.alpha)
                r.update({'methods': methods, 'n_datasets': len(datasets)})
                results[(group, metric, panel)] = r
                ranks = ', '.join(f'{m} {v:.2f}' for m, v in sorted(zip(methods, r['average_ranks']), key=lambda x: x[1]))
                print(
                    f"{glabel} {mlabel} n={PANEL_LABELS[panel]}: datasets={len(datasets)}, methods={len(methods)}, "
                    f"chi2={r['statistic']:.2f}, p={r['p_value']:.3g}, CD={r['cd']:.2f}, pairs={r['pairs']}\n  {ranks}"
                )

    summary_table(results, args.alpha, args.output_dir)
    cd_figures(results, args.output_dir)
    rank_distribution_figure(results, args.output_dir)


if __name__ == '__main__':
    main()
