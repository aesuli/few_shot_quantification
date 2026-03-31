import glob
import json
import os
from collections import defaultdict

import numpy as np

from method_registry import normalize_method_name


METRIC_OPTIMIZED_METHODS = {'FSPL', 'FSMM', 'FSGMM', 'FSGPEM'}


def discover_subdirectories(base_dir):
    if not os.path.exists(base_dir):
        return []
    subdirs = [
        entry for entry in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, entry))
    ]
    return sorted(subdirs)


def discover_result_datasets(results_dir='./results'):
    return [name for name in discover_subdirectories(results_dir) if name != 'tuning_rankings']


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


def latex_budget_label(n_shots_name, is_first=False):
    if n_shots_name == 'full':
        return 'full'
    if str(n_shots_name).startswith('few-'):
        parts = str(n_shots_name).split('-')
        if len(parts) >= 2:
            value = parts[1]
            return f'$n=${value}' if is_first else value
    return n_shots_name


def _normalized_optimization_metric(value):
    return str(value or 'mrae').strip().lower()


def _optimization_priority(recorded_metric, target_metric):
    recorded = _normalized_optimization_metric(recorded_metric)
    target = _normalized_optimization_metric(target_metric)

    if recorded == target:
        return 0
    if recorded == 'mrae':
        return 1
    return 2


def load_results_for_dataset(dataset_name, results_dir='./results', group_by_n_shots=False, optimization_metric='mrae'):
    dataset_dir = os.path.join(results_dir, dataset_name)
    result_files = sorted(glob.glob(os.path.join(dataset_dir, 'result_*.json')))
    untuned_rows = []
    tuned_candidates = {}

    for result_file in result_files:
        try:
            with open(result_file, 'r', encoding='utf-8') as f:
                result = json.load(f)

            raw_method_name = result.get('method_name', '')
            method_name = normalize_method_name(raw_method_name)
            optimization_tag = result.get('optimization_metric')

            row = {
                'dataset': result.get('dataset', dataset_name),
                'n_shots_name': result['n_shots_name'],
                'n_shots': result['n_shots'],
                'method_name': method_name,
                'sample': result['sample'],
                'optimization_metric': optimization_tag,
                'true_prev': np.array(result['true_prev']),
                'estim_prev': np.array(result['estim_prev']),
                'tr_prev': np.array(result['tr_prev']) if result.get('tr_prev') is not None else None,
                'train_time': result.get('train_time'),
                'predict_time': result.get('predict_time'),
                'elapsed_time': result.get('elapsed_time'),
            }

            if method_name in METRIC_OPTIMIZED_METHODS:
                selection_key = (
                    row['dataset'],
                    row['n_shots_name'],
                    row['n_shots'],
                    int(row['sample']),
                    method_name,
                )
                priority = _optimization_priority(optimization_tag, optimization_metric)
                previous = tuned_candidates.get(selection_key)
                if previous is None or priority < previous['priority']:
                    tuned_candidates[selection_key] = {'priority': priority, 'row': row}
            else:
                untuned_rows.append(row)
        except Exception as exc:
            print(f"Error loading {result_file}: {exc}")

    rows = untuned_rows + [entry['row'] for entry in tuned_candidates.values()]

    if group_by_n_shots:
        results = defaultdict(list)
        for row in rows:
            results[row['n_shots_name']].append(row)
        return results

    results = list(rows)
    return results
