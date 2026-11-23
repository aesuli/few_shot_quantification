import argparse
import os

import numpy as np

from experiment_utils import dataset_group
from method_registry import METHOD_ORDER
from results_io import N_SHOTS_NAMES, dataset_scores, dataset_times, load_run_rows


HEADER = (
    r'Method & \multicolumn{1}{c}{\(n=\)1} & \multicolumn{1}{c}{2} & '
    r'\multicolumn{1}{c}{3} & \multicolumn{1}{c}{5} & \multicolumn{1}{c}{10} & '
    r'\multicolumn{1}{c}{100} & \multicolumn{1}{c}{full} \\'
)
MEASURES = [('mrae', 'MRAE'), ('mae', 'MAE')]
GROUPS = [('uci_binary', 'binary'), ('uci_multiclass', 'multiclass')]
MISSING = r'\multicolumn{1}{c}{-}'

# Macros used by the tables (values are rounded by \num of the siunitx package, e.g., \sisetup{round-mode=places,round-precision=2})
MACROS = r'''\newcommand{\meanstdrank}[3]{%
  \ifnum#3=1
    \textbf{\num{#1}}%
  \else
    \num{#1}%
  \fi
  \(\pm\)\num{#2}\hspace{0.1em}\rlap{\(^{#3}\)}%
}
\newcommand{\timerank}[2]{#1\hspace{0.1em}\rlap{\(^{#2}\)}\hspace{0.5em}}
'''


def ranks_of(values):
    """Rank 1 is the lowest value; ties are broken by the order of the methods."""
    order = sorted(values, key=values.get)
    return {method: rank for rank, method in enumerate(order, 1)}


def method_rows(means, stds=None, columns=N_SHOTS_NAMES, bold=True):
    """
    Rows of a block of a table: means[(column, method)], stds[(column, method)].
    Cells report the average (and standard deviation), superscript is the rank within the column.
    """
    methods = [m for m in METHOD_ORDER if any((c, m) in means for c in columns)]
    cells = {method: [] for method in methods}
    for column in columns:
        values = {m: means[(column, m)] for m in methods if (column, m) in means}
        ranks = ranks_of(values)
        for method in methods:
            if method not in values:
                cells[method].append(MISSING)
            elif stds is None:
                value = rf'\num{{{values[method]:.6f}}}'
                if bold and ranks[method] == 1:
                    value = rf'\textbf{{{value}}}'
                cells[method].append(rf'\timerank{{{value}}}{{{ranks[method]}}}')
            else:
                cells[method].append(
                    rf'\meanstdrank{{{values[method]:.6f}}}{{{stds[(column, method)]:.6f}}}{{{ranks[method]}}}'
                )
    return [f'{method} & ' + ' & '.join(cells[method]) + r' \\' for method in methods]


def table(caption, label, blocks, header=HEADER, n_columns=8, font=r'\fontsize{6}{7}\selectfont', placement='!t'):
    lines = [
        rf'\begin{{table}}[{placement}]',
        r'\centering',
        rf'\caption{{{caption}}}',
        rf'\label{{{label}}}',
        r'\setlength{\tabcolsep}{0pt}',
    ]
    if font:
        lines.append(font)
    lines += [
        r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l' + 'r' * (n_columns - 1) + '}',
        r'\toprule',
        header,
    ]
    for title, rows in blocks:
        lines += [r'\midrule', rf'\multicolumn{{{n_columns}}}{{c}}{{{title}}}\\', r'\midrule']
        lines += rows
    lines += [r'\bottomrule', r'\end{tabular*}', r'\end{table}', '']
    return '\n'.join(lines)


def average_across_datasets(scores, datasets):
    """Average and standard deviation across datasets of the error of each method and few-shot size."""
    means, stds = {}, {}
    for n_shots_name in N_SHOTS_NAMES:
        for method in METHOD_ORDER:
            values = [scores[(d, n_shots_name, method)]['mean'] for d in datasets if (d, n_shots_name, method) in scores]
            if not values:
                continue
            if len(values) != len(datasets):
                raise ValueError(f'{method} {n_shots_name}: results on {len(values)} of {len(datasets)} datasets')
            means[(n_shots_name, method)] = float(np.mean(values))
            stds[(n_shots_name, method)] = float(np.std(values))
    return means, stds


def main_tables(scores, output_dir):
    """MRAE and MAE on the binary and on the multiclass UCI datasets (tab:binary-all, tab:multiclass-all)."""
    for group, setting in GROUPS:
        datasets = sorted({d for (d, _, _) in scores['mae'] if dataset_group(d) == group})
        if not datasets:
            continue
        blocks = []
        for metric, label in MEASURES:
            means, stds = average_across_datasets(scores[metric], datasets)
            blocks.append((label, method_rows(means, stds)))
        caption = (
            rf'Average MRAE and MAE on the {len(datasets)} {setting} UCI datasets across few-shot sizes '
            r'\(n\in\{1,2,3,5,10,100,\text{full}\}\). Lower is better. Cells report the average and standard '
            'deviation across datasets. Superscript is the rank within the column, the best value is in bold.'
        )
        path = os.path.join(output_dir, f'{setting}_all.tex')
        with open(path, 'w', encoding='utf-8') as f:
            f.write(table(caption, f'tab:{setting}-all', blocks))
        print(f'wrote {path}')


def times_table(times, output_dir):
    """Training time and prediction time for a single test sample, in ms, on the UCI datasets (tab:times)."""
    datasets = sorted({d for (d, _, _) in times if dataset_group(d) != 'text'})
    blocks = []
    for index, title in ((0, 'Training time (ms)'), (1, 'Prediction time for a single test sample (ms)')):
        means = {}
        for n_shots_name in N_SHOTS_NAMES:
            for method in METHOD_ORDER:
                values = [times[(d, n_shots_name, method)][index] for d in datasets if (d, n_shots_name, method) in times]
                if values:
                    means[(n_shots_name, method)] = 1000 * float(np.mean(values))
        blocks.append((title, method_rows(means, bold=False)))
    caption = (
        r'Average training time (ms) and average prediction time (ms) for a single test sample on the UCI '
        r'datasets across few-shot sizes \(n\in\{1,2,3,5,10,100,\text{full}\}\). Lower is better. '
        r'Superscript is the rank within the column, separately for training and prediction time.'
    )
    path = os.path.join(output_dir, 'times.tex')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(table(caption, 'tab:times', blocks, font=None))
    print(f'wrote {path}')


def latex_dataset_name(dataset):
    if dataset.startswith('uci_multiclass_'):
        name, prefix = dataset[len('uci_multiclass_'):], 'm'
    else:
        name, prefix = dataset[len('uci_'):], 'b'
    return f'uci$_{{{prefix}}}$:' + name.replace('_', r'\_')


CELL_NOTE = (
    'Lower is better. Cells report the average and standard deviation across the ten few-shot samples '
    '(the full setup has a single training set). Superscript is the rank within the column, the best value is in bold.'
)


def dataset_means(scores, dataset):
    means = {(n, m): v['mean'] for (d, n, m), v in scores.items() if d == dataset}
    stds = {(n, m): v['std'] for (d, n, m), v in scores.items() if d == dataset}
    return means, stds


def detailed_tables(scores, output_dir):
    """One table for each UCI dataset, with MRAE and MAE (supplementary material)."""
    for group, setting in GROUPS:
        datasets = sorted({d for (d, _, _) in scores['mae'] if dataset_group(d) == group})
        if not datasets:
            continue
        out = [rf'\subsection{{{setting.capitalize()} UCI datasets}}', '']
        for dataset in datasets:
            name = latex_dataset_name(dataset)
            blocks = [(label, method_rows(*dataset_means(scores[metric], dataset))) for metric, label in MEASURES]
            caption = (
                rf'MRAE and MAE on {name} across few-shot sizes '
                rf'\(n\in\{{1,2,3,5,10,100,\text{{full}}\}}\). ' + CELL_NOTE
            )
            out.append(table(caption, f'tab:{dataset}', blocks, font=r'\fontsize{7}{8.5}\selectfont', placement='!htbp'))
        out.append(r'\clearpage')
        path = os.path.join(output_dir, f'detailed_{setting}.tex')
        with open(path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(out))
        print(f'wrote {path}')


def write_macros(output_dir):
    path = os.path.join(output_dir, 'macros.tex')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(MACROS)
    print(f'wrote {path}')


def main():
    parser = argparse.ArgumentParser(
        description='Generate the LaTeX tables of the main experiments: MRAE and MAE on the binary and multiclass '
                    'UCI datasets, computation times, and detailed results on each dataset.'
    )
    parser.add_argument('--results-dir', type=str, default='./results')
    parser.add_argument('--output-dir', type=str, default='./tables')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    run_rows = load_run_rows(args.results_dir)
    scores = dataset_scores(run_rows)
    write_macros(args.output_dir)
    main_tables(scores, args.output_dir)
    times_table(dataset_times(run_rows), args.output_dir)
    detailed_tables(scores, args.output_dir)


if __name__ == '__main__':
    main()
