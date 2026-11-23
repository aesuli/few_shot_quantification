import argparse
import os

import numpy as np

from experiment_utils import TEXT_DATASETS, TEXT_REPRESENTATIONS, text_dataset_name
from generate_tables import MEASURES, method_rows, table, write_macros
from method_registry import METHOD_ORDER
from results_io import N_SHOTS_NAMES, dataset_scores, load_run_rows


DATASET_LABELS = {'kindle': 'Review Kindle', 'imdb': 'Review IMDb', 'tweeteval': 'TweetEval'}
SHORT_DATASET_LABELS = {'kindle': 'Kindle', 'imdb': 'IMDb', 'tweeteval': 'TweetEval'}
REPRESENTATION_LABELS = {
    'tfidf': 'TF-IDF',
    'bge-base-en-v1.5': 'BGE',
    'gte-modernbert-base': 'GTE',
    'qwen3-embedding-0.6b': 'Qwen',
}
METHODS_TABLE_N_SHOTS = ['few-2', 'few-3', 'few-5', 'few-10']
TOLERANCE = 5e-10


def score(scores, name, representation, n_shots_name, method):
    value = scores.get((text_dataset_name(name, representation), n_shots_name, method))
    return None if value is None else value['mean']


def methods_table(scores, output_dir):
    """Average MRAE and MAE of the methods on the text datasets for each representation (tab:text_methods)."""
    header = (
        'Method & '
        + ' & '.join(rf'\multicolumn{{1}}{{c}}{{{REPRESENTATION_LABELS[r]}}}' for r in TEXT_REPRESENTATIONS)
        + r' & \multicolumn{1}{c}{Avg.} \\'
    )
    columns = TEXT_REPRESENTATIONS + ['avg']
    blocks = []
    for metric, label in MEASURES:
        means = {}
        for method in METHOD_ORDER:
            per_representation = []
            for representation in TEXT_REPRESENTATIONS:
                values = [
                    score(scores[metric], name, representation, n_shots_name, method)
                    for name in TEXT_DATASETS for n_shots_name in METHODS_TABLE_N_SHOTS
                ]
                if any(v is None for v in values):
                    break
                means[(representation, method)] = float(np.mean(values))
                per_representation.append(means[(representation, method)])
            else:
                means[('avg', method)] = float(np.mean(per_representation))
        blocks.append((label, method_rows(means, columns=columns)))
    caption = (
        r'Average MRAE and MAE of the methods on the three text datasets, for each representation, across the '
        r'few-shot sizes \(n\in\{2,3,5,10\}\) (\(n=1\) is excluded because ACC, PACC, EMQ, DyS, and KDEyML require '
        r'at least two examples per class). Avg. is the average across the four representations. Lower is better. '
        r'Superscript is the rank within the column, the best value is in bold.'
    )
    path = os.path.join(output_dir, 'text_methods.tex')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(table(caption, 'tab:text_methods', blocks, header=header, n_columns=len(columns) + 1, font=None))
    print(f'wrote {path}')


def representations_table(scores, output_dir):
    """
    Comparison of the representations (tab:text_representation_results): average error on each dataset
    across the methods and the few-shot sizes, and percentage of the combinations of dataset, method, and
    few-shot size in which the representation obtains the lowest error.
    """
    columns = {}
    for metric, _ in MEASURES:
        combinations = []
        for name in TEXT_DATASETS:
            for n_shots_name in N_SHOTS_NAMES:
                for method in METHOD_ORDER:
                    values = [score(scores[metric], name, r, n_shots_name, method) for r in TEXT_REPRESENTATIONS]
                    if all(v is not None for v in values):
                        combinations.append((name, values))
        for index, representation in enumerate(TEXT_REPRESENTATIONS):
            per_dataset = [
                float(np.mean([values[index] for n, values in combinations if n == name])) for name in TEXT_DATASETS
            ]
            best = np.mean([abs(values[index] - min(values)) <= TOLERANCE for _, values in combinations])
            columns[(metric, representation)] = per_dataset + [float(np.mean(per_dataset)), 100 * float(best)]
        print(f'{metric.upper()}: {len(combinations)} combinations of dataset, method, and few-shot size')

    n_values = len(TEXT_DATASETS) + 2
    measures = [('mae', 'MAE'), ('mrae', 'MRAE')]
    column_names = ' & '.join([SHORT_DATASET_LABELS[n] for n in TEXT_DATASETS] + ['Avg', 'Best'])
    lines = [
        r'\begin{table}[!t]',
        r'\centering',
        r'\caption{Comparison of the text representations. '
        + ', '.join(SHORT_DATASET_LABELS[n] for n in TEXT_DATASETS)
        + r' are the average errors on each dataset across the methods and the few-shot sizes '
          r'\(n\in\{1,2,3,5,10,100,\text{full}\}\); Avg is the average across the three datasets. Best is the '
          r'percentage of the combinations of dataset, method, and few-shot size in which the representation '
          r'obtains the lowest error. The best value in each column is in bold.}',
        r'\label{tab:text_representation_results}',
        r'\setlength{\tabcolsep}{0pt}',
        r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l' + 'r' * (2 * n_values) + '}',
        r'\toprule',
        ' & ' + ' & '.join(rf'\multicolumn{{{n_values}}}{{c}}{{{label}}}' for _, label in measures) + r' \\',
        rf'\cmidrule(lr){{2-{n_values + 1}}}\cmidrule(lr){{{n_values + 2}-{2 * n_values + 1}}}',
        f'Representation & {column_names} & {column_names}' + r' \\',
        r'\midrule',
    ]
    for representation in TEXT_REPRESENTATIONS:
        cells = []
        for metric, _ in measures:
            for index, value in enumerate(columns[(metric, representation)]):
                column = [columns[(metric, r)][index] for r in TEXT_REPRESENTATIONS]
                is_best = value == (max(column) if index == n_values - 1 else min(column))
                cell = f'{value:.1f}\\%' if index == n_values - 1 else rf'\num{{{value:.6f}}}'
                cells.append(rf'\textbf{{{cell}}}' if is_best else cell)
        lines.append(f'{REPRESENTATION_LABELS[representation]} & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular*}', r'\end{table}', '']
    path = os.path.join(output_dir, 'text_representations.tex')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f'wrote {path}')


CELL_NOTE = (
    'Lower is better. Cells report the average and standard deviation across the ten few-shot samples '
    '(the full setup has a single training set). Superscript is the rank within the column, the best value is in bold.'
)


def detailed_tables(scores, output_dir):
    """Supplementary material: average across the text datasets, then one table for each dataset and measure."""
    out = [r'\subsection{Text datasets}', '']
    for metric, label in MEASURES:
        blocks = []
        for representation in TEXT_REPRESENTATIONS:
            means, stds = {}, {}
            for n_shots_name in N_SHOTS_NAMES:
                for method in METHOD_ORDER:
                    values = [score(scores[metric], name, representation, n_shots_name, method) for name in TEXT_DATASETS]
                    if all(v is not None for v in values):
                        means[(n_shots_name, method)] = float(np.mean(values))
                        stds[(n_shots_name, method)] = float(np.std(values))
            blocks.append((REPRESENTATION_LABELS[representation], method_rows(means, stds)))
        caption = (
            rf'Average {label} on the three text datasets across few-shot sizes '
            r'\(n\in\{1,2,3,5,10,100,\text{full}\}\). Lower is better. Cells report the average and standard '
            'deviation across datasets. Superscript is the rank within the column and the representation, '
            'the best value is in bold.'
        )
        out.append(table(caption, f'tab:text-{metric}', blocks, placement='!htbp'))
    for name in TEXT_DATASETS:
        for metric, label in MEASURES:
            blocks = []
            for representation in TEXT_REPRESENTATIONS:
                dataset = text_dataset_name(name, representation)
                means = {(n, m): v['mean'] for (d, n, m), v in scores[metric].items() if d == dataset}
                stds = {(n, m): v['std'] for (d, n, m), v in scores[metric].items() if d == dataset}
                if means:
                    blocks.append((REPRESENTATION_LABELS[representation], method_rows(means, stds)))
            caption = (
                rf'{label} on {DATASET_LABELS[name]} across few-shot sizes '
                rf'\(n\in\{{1,2,3,5,10,100,\text{{full}}\}}\), for each representation. ' + CELL_NOTE
            )
            out.append(table(caption, f'tab:{name}-{metric}', blocks, font=r'\fontsize{7}{8.5}\selectfont', placement='!htbp'))
    out.append(r'\clearpage')
    path = os.path.join(output_dir, 'detailed_text.tex')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(out))
    print(f'wrote {path}')


def main():
    parser = argparse.ArgumentParser(
        description='Generate the LaTeX tables of the text experiment (text_experiments.py).'
    )
    parser.add_argument('--results-dir', type=str, default='./results_text')
    parser.add_argument('--output-dir', type=str, default='./tables')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    scores = dataset_scores(load_run_rows(args.results_dir))
    write_macros(args.output_dir)
    methods_table(scores, args.output_dir)
    representations_table(scores, args.output_dir)
    detailed_tables(scores, args.output_dir)


if __name__ == '__main__':
    main()
