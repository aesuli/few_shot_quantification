import argparse
import math
import os
from collections import defaultdict

import numpy as np
import quapy as qp
import quapy.error as errors

from method_registry import (
    METHOD_ORDER as SUMMARY_METHOD_ORDER,
    OPTIMIZATION_REFERENCE_DATASETS,
    filter_methods_by_regex,
)
from results_io import discover_result_datasets, load_results_for_dataset
APP_SAMPLE_SIZE = 500


def compute_run_metrics(true_prev, estim_prev):
    true_prev = np.asarray(true_prev, dtype=float)
    estim_prev = np.asarray(estim_prev, dtype=float)

    return {
        'mae': float(errors.mae(true_prev, estim_prev)),
        'mrae': float(errors.mrae(true_prev, estim_prev)),
    }


def _inner_metric_dict():
    return {'mae': [], 'mrae': []}


def _run_dict():
    return defaultdict(_inner_metric_dict)


def _method_dict():
    return defaultdict(_run_dict)


def collect_observations(
    results_dir,
    include_opt_refs=False,
    include_pattern=None,
    exclude_pattern=None,
    optimization_metric='mrae',
):
    observations = defaultdict(_method_dict)

    if not os.path.exists(results_dir):
        return observations

    datasets = discover_result_datasets(results_dir)

    for dataset_name in sorted(datasets):
        if (not include_opt_refs) and dataset_name in OPTIMIZATION_REFERENCE_DATASETS:
            continue

        for result in load_results_for_dataset(
            dataset_name,
            results_dir=results_dir,
            optimization_metric=optimization_metric,
        ):
            method = result.get('method_name', '')
            if not method:
                continue

            if method not in SUMMARY_METHOD_ORDER:
                continue

            method_filtered = filter_methods_by_regex([method], include_pattern, exclude_pattern)
            if not method_filtered:
                continue

            n_shots_name = result.get('n_shots_name')
            sample = result.get('sample')
            true_prev = result.get('true_prev')
            estim_prev = result.get('estim_prev')

            if n_shots_name is None or sample is None or true_prev is None or estim_prev is None:
                continue

            run_metrics = compute_run_metrics(true_prev, estim_prev)
            key = (dataset_name, int(sample))

            observations[n_shots_name][method][key]['mae'].append(run_metrics['mae'])
            observations[n_shots_name][method][key]['mrae'].append(run_metrics['mrae'])

    return observations


def holm_adjust(p_values):
    m = len(p_values)
    if m == 0:
        return []

    order = np.argsort(p_values)
    p_sorted = np.array(p_values, dtype=float)[order]

    adjusted_sorted = np.empty(m, dtype=float)
    running_max = 0.0
    for i, p in enumerate(p_sorted):
        factor = m - i
        adj = min(1.0, factor * p)
        running_max = max(running_max, adj)
        adjusted_sorted[i] = running_max

    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adjusted_sorted
    return adjusted.tolist()


def _average_ranks(values):
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    tie_sizes = []
    i = 0

    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1

        avg_rank = (i + 1 + j) / 2.0
        tie_size = j - i
        if tie_size > 1:
            tie_sizes.append(tie_size)

        for k in range(i, j):
            original_index = indexed[k][0]
            ranks[original_index] = avg_rank

        i = j

    return np.asarray(ranks, dtype=float), tie_sizes


def wilcoxon_signed_rank_pvalue(x, y):
    """
    Two-sided Wilcoxon signed-rank test with Wilcox zero handling.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    diffs = x - y
    diffs = diffs[diffs != 0]

    n = len(diffs)
    if n == 0:
        return 1.0

    abs_diffs = np.abs(diffs)
    ranks, tie_sizes = _average_ranks(abs_diffs.tolist())

    w_plus = float(np.sum(ranks[diffs > 0]))
    mean_w = n * (n + 1) / 4.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0

    if tie_sizes:
        tie_correction = sum(t * (t * t - 1) for t in tie_sizes) / 48.0
        var_w -= tie_correction

    if var_w <= 0:
        return 1.0

    z = (abs(w_plus - mean_w) - 0.5) / math.sqrt(var_w)
    p_value = math.erfc(z / math.sqrt(2.0))
    return min(max(float(p_value), 0.0), 1.0)


def pvalue_to_symbol(p_value):
    if np.isnan(p_value):
        return ''
    if p_value <= 0.001:
        return '***'
    elif p_value <= 0.01:
        return '**'
    elif p_value <= 0.05:
        return '*'
    else:
        return 'ns'


def pairwise_test_matrix(observations_for_n, metric, methods, min_pairs=5):
    """
    Compute raw and Holm-adjusted pairwise p-value matrices for one n-shot budget.
    """
    raw = {m1: {m2: np.nan for m2 in methods} for m1 in methods}
    adj = {m1: {m2: np.nan for m2 in methods} for m1 in methods}
    sig_symbols = {m1: {m2: '' for m2 in methods} for m1 in methods}

    for m in methods:
        raw[m][m] = np.nan
        adj[m][m] = np.nan
        sig_symbols[m][m] = '--'

    tests = []
    pairs = []

    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            m1 = methods[i]
            m2 = methods[j]

            d1 = observations_for_n.get(m1, {})
            d2 = observations_for_n.get(m2, {})
            common_keys = sorted(set(d1.keys()) & set(d2.keys()))

            if len(common_keys) < min_pairs:
                continue

            x = []
            y = []
            for key in common_keys:
                v1 = [v for v in d1[key][metric] if not np.isnan(v)]
                v2 = [v for v in d2[key][metric] if not np.isnan(v)]
                if not v1 or not v2:
                    continue
                x.append(float(np.mean(v1)))
                y.append(float(np.mean(v2)))

            if len(x) < min_pairs:
                continue

            x = np.asarray(x, dtype=float)
            y = np.asarray(y, dtype=float)

            if np.allclose(x, y, rtol=0.0, atol=0.0):
                p_value = 1.0
            else:
                p_value = wilcoxon_signed_rank_pvalue(x, y)

            raw[m1][m2] = p_value
            raw[m2][m1] = p_value
            tests.append(p_value)
            pairs.append((m1, m2))

    adjusted = holm_adjust(tests)
    for (m1, m2), p_adj in zip(pairs, adjusted):
        adj[m1][m2] = p_adj
        adj[m2][m1] = p_adj
        symbol = pvalue_to_symbol(p_adj)
        sig_symbols[m1][m2] = symbol
        sig_symbols[m2][m1] = symbol

    return raw, adj, sig_symbols


def write_csv_matrix(path, matrix, methods):
    with open(path, 'w', encoding='utf-8') as f:
        f.write('method,' + ','.join(methods) + '\n')
        for r in methods:
            row = [r]
            for c in methods:
                value = matrix[r][c]
                if isinstance(value, float) and math.isnan(value):
                    row.append('')
                elif isinstance(value, (float, int, np.floating, np.integer)):
                    row.append(f'{float(value):.10g}')
                else:
                    row.append(str(value))
            f.write(','.join(row) + '\n')


def write_markdown_matrix(path, title, matrix, methods):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f'# {title}\n\n')
        f.write('| method | ' + ' | '.join(methods) + ' |\n')
        f.write('|' + '---|' * (len(methods) + 1) + '\n')
        for r in methods:
            row = [r]
            for c in methods:
                value = matrix[r][c]
                if isinstance(value, float) and math.isnan(value):
                    row.append('')
                elif isinstance(value, (float, np.floating)):
                    row.append(f'{float(value):.6g}')
                else:
                    row.append(str(value))
            f.write('| ' + ' | '.join(row) + ' |\n')


def _latex_escape(text):
    return str(text).replace('_', '\\_')


def write_latex_matrix(path, caption, label, matrix, methods, value_mode='float'):
    col_spec = 'l' + 'r' * len(methods)

    with open(path, 'w', encoding='utf-8') as f:
        f.write('\\begin{table}[t]\n')
        f.write('\\centering\n')
        f.write('\\scriptsize\n')
        f.write('\\setlength{\\tabcolsep}{3pt}\n')
        f.write(f'\\caption{{{_latex_escape(caption)}}}\n')
        f.write(f'\\label{{{_latex_escape(label)}}}\n')
        f.write('\\resizebox{\\textwidth}{!}{%\n')
        f.write(f'\\begin{{tabular}}{{{col_spec}}}\n')
        f.write('\\toprule\n')
        f.write('Method & ' + ' & '.join(methods) + ' \\\\\n')
        f.write('\\midrule\n')

        for r in methods:
            row = [r]
            for c in methods:
                value = matrix[r][c]
                if isinstance(value, float) and math.isnan(value):
                    row.append('--')
                elif value_mode == 'binary':
                    row.append(str(int(value)))
                elif value_mode == 'string':
                    row.append(str(value))
                elif isinstance(value, (float, int, np.floating, np.integer)):
                    row.append(f'{float(value):.3g}')
                else:
                    row.append(str(value))
            f.write(' & '.join(row) + ' \\\\\n')

        f.write('\\bottomrule\n')
        f.write('\\end{tabular}\n')
        f.write('}\n')
        f.write('\\end{table}\n')


def build_total_observations(observations):
    total = defaultdict(_run_dict)

    for n_shots_name, methods_data in observations.items():
        if n_shots_name in ('few-100', 'full'):
            continue
        
        for method, runs in methods_data.items():
            for key, metrics in runs.items():
                total_key = (n_shots_name, key[0], key[1])
                total[method][total_key]['mae'].extend(metrics['mae'])
                total[method][total_key]['mrae'].extend(metrics['mrae'])

    return total


def main():
    qp.environ['SAMPLE_SIZE'] = APP_SAMPLE_SIZE

    parser = argparse.ArgumentParser(description='Generate pairwise significance matrices for MAE and MRAE.')
    parser.add_argument('--results-dir', type=str, default='./results', help='Directory containing result subfolders.')
    parser.add_argument('--output-dir', type=str, default='./tables/significance', help='Output directory for significance matrices.')
    parser.add_argument('--min-pairs', type=int, default=5, help='Minimum number of paired observations for a test.')
    parser.add_argument('--include-opt-refs', action='store_true', help='Include optimization-reference datasets in significance analysis.')
    parser.add_argument('--include', type=str, default=None, help='Regex for methods to include.')
    parser.add_argument('--exclude', type=str, default=None, help='Regex for methods to exclude.')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    methods = filter_methods_by_regex(SUMMARY_METHOD_ORDER, args.include, args.exclude)

    for metric in ('mae', 'mrae'):
        print(f'Loading observations for metric: {metric.upper()}')
        observations = collect_observations(
            args.results_dir,
            include_opt_refs=args.include_opt_refs,
            include_pattern=args.include,
            exclude_pattern=args.exclude,
            optimization_metric=metric,
        )
        if not observations:
            print(f'No observations found for {metric.upper()}. Skipping.')
            continue

        print(f'Processing metric: {metric.upper()}')
        metric_dir = os.path.join(args.output_dir, metric)
        os.makedirs(metric_dir, exist_ok=True)

        observations_for_n = build_total_observations(observations)

        raw, adj, sig_symbols = pairwise_test_matrix(
            observations_for_n=observations_for_n,
            metric=metric,
            methods=methods,
            min_pairs=args.min_pairs,
        )

        basename = 'total'
        capname = 'across all few shot experiments'

        write_csv_matrix(os.path.join(metric_dir, f'{basename}_pvalues_raw.csv'), raw, methods)
        write_csv_matrix(os.path.join(metric_dir, f'{basename}_pvalues_holm.csv'), adj, methods)
        write_csv_matrix(os.path.join(metric_dir, f'{basename}_significant_symbols.csv'), sig_symbols, methods)

        title_prefix = f'{metric.upper()} - {capname}'
        write_markdown_matrix(
            os.path.join(metric_dir, f'{basename}_pvalues_raw.md'),
            f'{title_prefix} - Raw p-values (Wilcoxon signed-rank)',
            raw,
            methods,
        )
        write_markdown_matrix(
            os.path.join(metric_dir, f'{basename}_pvalues_holm.md'),
            f'{title_prefix} - Holm-adjusted p-values',
            adj,
            methods,
        )
        write_markdown_matrix(
            os.path.join(metric_dir, f'{basename}_significant_symbols.md'),
            f'{title_prefix} - Significance symbols (*** p≤0.001, ** p≤0.01, * p≤0.05, ns p>0.05)',
            sig_symbols,
            methods,
        )

        safe_metric = metric.replace('_', '-')
        safe_name = basename.replace('_', '-').replace('.', '-')
        write_latex_matrix(
            os.path.join(metric_dir, f'{basename}_pvalues_raw.tex'),
            f'{metric.upper()} {capname}: raw p-values (Wilcoxon signed-rank).',
            f'tab:significance-{safe_metric}-{safe_name}-raw',
            raw,
            methods,
            value_mode='float',
        )
        write_latex_matrix(
            os.path.join(metric_dir, f'{basename}_pvalues_holm.tex'),
            f'{metric.upper()} {capname}: Holm-adjusted p-values.',
            f'tab:significance-{safe_metric}-{safe_name}-holm',
            adj,
            methods,
            value_mode='float',
        )
        write_latex_matrix(
            os.path.join(metric_dir, f'{basename}_significant_symbols.tex'),
            f'{metric.upper()} {capname}, Wilcoxon signed-rank with Holm correction. Significance symbols: *** p$\\leq$0.001, $**$ p$\\leq$0.01, $*$ p$\\leq$0.05, ns p$>$0.05.',
            f'tab:significance-{safe_metric}-{safe_name}-symbols',
            sig_symbols,
            methods,
            value_mode='string',
        )

    print('Significance matrix generation complete!')


if __name__ == '__main__':
    main()
