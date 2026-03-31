import argparse
import math
import os
from collections import defaultdict
import quapy as qp

import matplotlib.pyplot as plt
import numpy as np
import quapy.error as errors
from scipy.stats import friedmanchisquare, rankdata, studentized_range

from method_registry import (
    METHOD_ORDER,
    OPTIMIZATION_REFERENCE_DATASETS,
    filter_methods_by_regex,
    method_sort_key,
)
from results_io import discover_result_datasets, load_results_for_dataset


def compute_run_metrics(true_prev, estim_prev):
    true_prev = np.asarray(true_prev, dtype=float)
    estim_prev = np.asarray(estim_prev, dtype=float)
    return {
        'mae': float(errors.mae(true_prev, estim_prev)),
        'mrae': float(errors.mrae(true_prev, estim_prev)),
    }


def collect_task_scores(
    results_dir,
    include_opt_refs=False,
    include_pattern=None,
    exclude_pattern=None,
    exclude_n_shots=None,
    optimization_metric='mrae',
):
    if exclude_n_shots is None:
        exclude_n_shots = set()

    per_metric = {
        'mae': defaultdict(lambda: defaultdict(list)),
        'mrae': defaultdict(lambda: defaultdict(list)),
    }

    if not os.path.exists(results_dir):
        return {'mae': {}, 'mrae': {}}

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
            if not method or method not in METHOD_ORDER:
                continue

            method_filtered = filter_methods_by_regex([method], include_pattern, exclude_pattern)
            if not method_filtered:
                continue

            n_shots_name = str(result.get('n_shots_name'))
            if n_shots_name in exclude_n_shots:
                continue

            sample = result.get('sample')
            true_prev = result.get('true_prev')
            estim_prev = result.get('estim_prev')

            if sample is None or true_prev is None or estim_prev is None:
                continue

            try:
                sample = int(sample)
            except Exception:
                continue

            task_key = (dataset_name, n_shots_name, sample)
            run_metrics = compute_run_metrics(true_prev, estim_prev)

            per_metric['mae'][method][task_key].append(run_metrics['mae'])
            per_metric['mrae'][method][task_key].append(run_metrics['mrae'])

    task_scores = {'mae': {}, 'mrae': {}}
    for metric in ('mae', 'mrae'):
        for method, scores_by_task in per_metric[metric].items():
            task_scores[metric][method] = {}
            for task_key, values in scores_by_task.items():
                valid = [v for v in values if not np.isnan(v)]
                if valid:
                    task_scores[metric][method][task_key] = float(np.mean(valid))

    return task_scores


def build_block_matrix(task_scores_for_metric, methods, min_tasks=10):
    methods_used = [m for m in methods if m in task_scores_for_metric]
    if len(methods_used) < 2:
        return [], [], np.empty((0, 0), dtype=float)

    task_sets = [set(task_scores_for_metric[m].keys()) for m in methods_used]
    common_tasks = sorted(set.intersection(*task_sets)) if task_sets else []

    if len(common_tasks) < min_tasks:
        return methods_used, common_tasks, np.empty((0, len(methods_used)), dtype=float)

    matrix = np.array(
        [[task_scores_for_metric[m][task_key] for m in methods_used] for task_key in common_tasks],
        dtype=float,
    )

    return methods_used, common_tasks, matrix


def compute_ranks(matrix):
    rank_matrix = np.array([rankdata(row, method='average') for row in matrix], dtype=float)
    avg_ranks = np.mean(rank_matrix, axis=0)
    return rank_matrix, avg_ranks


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

    # Keep only maximal intervals.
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


def draw_cd_diagram(
    avg_ranks,
    methods,
    cd,
    metric_name,
    n_tasks,
    friedman_p,
    alpha,
    output_path,
):
    pairs = sorted(zip(methods, avg_ranks), key=lambda x: x[1])

    k = len(pairs)
    x_min = 1.0
    x_max = float(k)

    fig, ax = plt.subplots(figsize=(12, 5))

    # Main rank axis
    axis_y = 1.0
    ax.hlines(axis_y, x_min, x_max, color='black', linewidth=1.5)
    for r in range(1, k + 1):
        ax.vlines(float(r), axis_y - 0.05, axis_y + 0.05, color='black', linewidth=1.0)
        ax.text(float(r), axis_y - 0.13, str(r), ha='center', va='top', fontsize=10)

    # CD bar
    cd_y = axis_y + 0.20
    cd_x0 = x_min + 0.5
    cd_x1 = min(x_max, cd_x0 + cd)
    ax.hlines(cd_y, cd_x0, cd_x1, color='black', linewidth=2.0)
    ax.vlines([cd_x0, cd_x1], cd_y - 0.04, cd_y + 0.04, color='black', linewidth=1.3)
    ax.text((cd_x0 + cd_x1) / 2.0, cd_y + 0.05, f'CD = {cd:.3f}', ha='center', va='bottom', fontsize=10)

    # Method labels and connectors
    left_count = (k + 1) // 2
    right_count = k - left_count

    left = pairs[:left_count]
    right = pairs[left_count:]

    left_y_start = axis_y + 0.40
    right_y_start = axis_y + 0.40
    row_step = 0.08

    left_x_text = x_min - 0.55
    right_x_text = x_max + 0.55

    for i, (method, rank) in enumerate(left):
        y = left_y_start + i * row_step
        ax.vlines(rank, axis_y, y, color='black', linewidth=0.9)
        ax.hlines(y, left_x_text + 0.03, rank, color='black', linewidth=0.9)
        ax.text(left_x_text, y, f'{method} ({rank:.3f})', ha='right', va='center', fontsize=10)

    for i, (method, rank) in enumerate(right):
        y = right_y_start + (right_count - 1 - i) * row_step
        ax.vlines(rank, axis_y, y, color='black', linewidth=0.9)
        ax.hlines(y, rank, right_x_text - 0.03, color='black', linewidth=0.9)
        ax.text(right_x_text, y, f'{method} ({rank:.3f})', ha='left', va='center', fontsize=10)

    # Non-significant groups
    intervals = non_significant_intervals(pairs, cd)
    group_y = axis_y + 0.08
    for idx, (i0, i1) in enumerate(intervals):
        x0 = pairs[i0][1]
        x1 = pairs[i1][1]
        y = group_y + idx * 0.05
        ax.hlines(y, x0, x1, color='black', linewidth=3.0)

    title = (
        f'Critical Difference Diagram ({metric_name.upper()}, α = {alpha:.2})\n'
        f'Friedman test: p = {friedman_p:.3g}'
    )
    ax.set_title(title, fontsize=12)

    y_top = max(
        cd_y + 0.35,
        left_y_start + max(0, left_count - 1) * row_step + 0.15,
        right_y_start + max(0, right_count - 1) * row_step + 0.15,
        group_y + max(0, len(intervals) - 1) * 0.08 + 0.2,
    )

    ax.set_xlim(x_min - 1.2, x_max + 1.2)
    ax.set_ylim(axis_y - 0.25, y_top)
    ax.axis('off')

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def write_ranks_csv(path, methods, avg_ranks):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pairs = sorted(zip(methods, avg_ranks), key=lambda x: x[1])

    with open(path, 'w', encoding='utf-8') as f:
        f.write('method,average_rank\n')
        for method, rank in pairs:
            f.write(f'{method},{rank:.10g}\n')


def run_metric(task_scores_for_metric, metric, output_dir, methods, alpha, min_tasks):
    methods_used, task_keys, matrix = build_block_matrix(task_scores_for_metric, methods, min_tasks=min_tasks)

    if matrix.size == 0:
        print(
            f'[{metric.upper()}] Not enough complete tasks for all methods '
            f'(common tasks={len(task_keys)}, min required={min_tasks}).'
        )
        return

    n_tasks, k_methods = matrix.shape

    if k_methods < 3:
        print(f'[{metric.upper()}] Need at least 3 methods for Friedman/Nemenyi (found {k_methods}).')
        return

    rank_matrix, avg_ranks = compute_ranks(matrix)
    _ = rank_matrix  # retained for potential downstream inspection

    stat, p_value = friedmanchisquare(*[matrix[:, i] for i in range(k_methods)])
    cd = critical_difference(k_methods, n_tasks, alpha=alpha)

    print(
        f'[{metric.upper()}] methods={k_methods}, tasks={n_tasks}, '
        f'Friedman chi2={stat:.4f}, p={p_value:.6g}, CD={cd:.4f}'
    )

    output_plot = os.path.join(output_dir, f'cd_diagram_{metric}.pdf')
    output_ranks = os.path.join(output_dir, f'cd_ranks_{metric}.csv')

    draw_cd_diagram(
        avg_ranks=avg_ranks,
        methods=methods_used,
        cd=cd,
        metric_name=metric,
        n_tasks=n_tasks,
        friedman_p=p_value,
        alpha=alpha,
        output_path=output_plot,
    )
    write_ranks_csv(output_ranks, methods_used, avg_ranks)


def parse_excluded_nshots(raw_value):
    if not raw_value:
        return set()
    return {token.strip() for token in raw_value.split(',') if token.strip()}


def main():
    parser = argparse.ArgumentParser(
        description='Generate CD diagrams for MAE and MRAE across all datasets/few-shot tasks.'
    )
    parser.add_argument('--results-dir', type=str, default='./results', help='Directory containing result subfolders.')
    parser.add_argument('--output-dir', type=str, default='./tables/cd', help='Output directory for diagrams and rank CSVs.')
    parser.add_argument('--alpha', type=float, default=0.01, help='Alpha for Nemenyi critical difference.')
    parser.add_argument('--min-tasks', type=int, default=10, help='Minimum number of common tasks required.')
    parser.add_argument('--include-opt-refs', action='store_true', help='Include optimization-reference datasets.')
    parser.add_argument('--include', type=str, default=None, help='Regex for methods to include.')
    parser.add_argument('--exclude', type=str, default=None, help='Regex for methods to exclude.')
    parser.add_argument(
        '--exclude-n-shots',
        type=str,
        default='few-100,full',
        help='Comma-separated n_shots_name values excluded from aggregation (default: 100,full).',
    )
    args = parser.parse_args()

    qp.environ['SAMPLE_SIZE'] = 500

    methods = filter_methods_by_regex(METHOD_ORDER, args.include, args.exclude)
    methods = sorted(methods, key=method_sort_key)

    if len(methods) < 3:
        print('Need at least 3 selected methods to build a CD diagram.')
        return

    exclude_n_shots = parse_excluded_nshots(args.exclude_n_shots)

    os.makedirs(args.output_dir, exist_ok=True)

    print('Collecting task scores for MAE...')
    task_scores_mae = collect_task_scores(
        results_dir=args.results_dir,
        include_opt_refs=args.include_opt_refs,
        include_pattern=args.include,
        exclude_pattern=args.exclude,
        exclude_n_shots=exclude_n_shots,
        optimization_metric='mae',
    )
    run_metric(
        task_scores_for_metric=task_scores_mae['mae'],
        metric='mae',
        output_dir=args.output_dir,
        methods=methods,
        alpha=args.alpha,
        min_tasks=args.min_tasks,
    )

    print('Collecting task scores for MRAE...')
    task_scores_mrae = collect_task_scores(
        results_dir=args.results_dir,
        include_opt_refs=args.include_opt_refs,
        include_pattern=args.include,
        exclude_pattern=args.exclude,
        exclude_n_shots=exclude_n_shots,
        optimization_metric='mrae',
    )
    run_metric(
        task_scores_for_metric=task_scores_mrae['mrae'],
        metric='mrae',
        output_dir=args.output_dir,
        methods=methods,
        alpha=args.alpha,
        min_tasks=args.min_tasks,
    )

    print('CD diagram generation complete.')


if __name__ == '__main__':
    main()
