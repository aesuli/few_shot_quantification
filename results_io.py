import glob
import json
import os
from collections import defaultdict

import numpy as np
import quapy.error as errors

from method_registry import normalize_method_name


METRIC_OPTIMIZED_METHODS = {'FSPL', 'FSMM', 'FSGMM', 'FSGPEM'}
METRICS = ('mae', 'mrae')
N_SHOTS_NAMES = ['few-1', 'few-2', 'few-3', 'few-5', 'few-10', 'few-100', 'full']

SAMPLE_SIZE = 500

NON_DATASET_DIRECTORIES = {'tuning_rankings', 'actual_dataset_tuning_rankings'}


def discover_subdirectories(base_dir):
    if not os.path.exists(base_dir):
        return []
    subdirs = [
        entry for entry in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, entry))
    ]
    return sorted(subdirs)


def discover_result_datasets(results_dir='./results'):
    return [name for name in discover_subdirectories(results_dir) if name not in NON_DATASET_DIRECTORIES]


def sort_n_shots_values(n_shots_list):
    def sort_key(value):
        if value == -1:
            return float('inf')
        return value

    return sorted(n_shots_list, key=sort_key)


def sort_n_shots_names(n_shots_names):
    def sort_key(name):
        if name == 'full':
            return (float('inf'), 0)
        parts = str(name).split('-')
        if len(parts) >= 2:
            try:
                return (0, int(parts[1]))
            except ValueError:
                return (1, name)
        return (1, name)

    return sorted(n_shots_names, key=sort_key)


def compute_errors(true_prev, estim_prev):
    """Average AE and RAE across the test samples."""
    true_prev = np.asarray(true_prev, dtype=float)
    estim_prev = np.asarray(estim_prev, dtype=float)
    return {
        'mae': float(errors.mae(true_prev, estim_prev)),
        'mrae': float(errors.mrae(true_prev, estim_prev, eps=1. / (2 * SAMPLE_SIZE))),
    }


def load_run_rows(results_dir='./results'):
    """
    One row for each result file (dataset, few-shot size, method, few-shot sample, and optimization
    measure), with the MAE and MRAE averaged across the test samples, the training time, and the
    prediction time for a single test sample.
    """
    rows = []
    for dataset_name in discover_result_datasets(results_dir):
        for result_file in sorted(glob.glob(os.path.join(results_dir, dataset_name, 'result_*.json'))):
            try:
                with open(result_file, 'r', encoding='utf-8') as f:
                    result = json.load(f)
            except Exception as exc:
                print(f"Error loading {result_file}: {exc}")
                continue
            n_test_samples = len(result['true_prev'])
            rows.append({
                'dataset': result.get('dataset', dataset_name),
                'n_shots_name': result['n_shots_name'],
                'method': normalize_method_name(result['method_name']),
                'method_name': result['method_name'],
                'sample': int(result['sample']),
                'optimization_metric': result.get('optimization_metric'),
                'test_samples': n_test_samples,
                'train_time': result.get('train_time'),
                'predict_time': result['predict_time'] / n_test_samples if result.get('predict_time') is not None else None,
                **compute_errors(result['true_prev'], result['estim_prev']),
            })
    return rows


def select_rows_for_metric(run_rows, metric):
    """
    The methods optimized for each evaluation measure (FSPL, FSMM, FSGMM, FSGPEM) are evaluated on
    MAE with the configuration selected for MAE, and on MRAE with the one selected for MRAE.
    """
    untuned_rows = []
    tuned_candidates = {}
    for row in run_rows:
        if row['method'] not in METRIC_OPTIMIZED_METHODS:
            untuned_rows.append(row)
            continue
        priority = 0 if (row['optimization_metric'] or 'mrae') == metric else 1
        key = (row['dataset'], row['n_shots_name'], row['sample'], row['method'])
        previous = tuned_candidates.get(key)
        if previous is None or priority < previous[0]:
            tuned_candidates[key] = (priority, row)
    return untuned_rows + [row for _, row in tuned_candidates.values()]


def dataset_scores(run_rows):
    """
    scores[metric][(dataset, n_shots_name, method)] = {'mean', 'std', 'samples'}: average and
    standard deviation of the error across the few-shot samples (the full setup has one sample).
    """
    scores = {}
    for metric in METRICS:
        values = defaultdict(list)
        for row in select_rows_for_metric(run_rows, metric):
            values[(row['dataset'], row['n_shots_name'], row['method'])].append(row[metric])
        scores[metric] = {
            key: {'mean': float(np.mean(v)), 'std': float(np.std(v)), 'samples': len(v)}
            for key, v in values.items()
        }
    return scores


def dataset_times(run_rows):
    """
    times[(dataset, n_shots_name, method)] = (training time, prediction time for a single test sample),
    averaged across the result files (few-shot samples, and both configurations of optimized methods).
    """
    values = defaultdict(list)
    for row in run_rows:
        if row['train_time'] is None or row['predict_time'] is None:
            continue
        values[(row['dataset'], row['n_shots_name'], row['method'])].append((row['train_time'], row['predict_time']))
    return {key: tuple(np.mean(v, axis=0)) for key, v in values.items()}
