import os
import json
import argparse
import numpy as np
import quapy as qp
import quapy.error as errors
from collections import defaultdict

from method_registry import (
    METHOD_ORDER as SUMMARY_METHOD_ORDER,
    OPTIMIZATION_REFERENCE_DATASETS,
    filter_methods_by_regex,
    sort_methods,
)
from results_io import (
    discover_result_datasets,
    latex_budget_label,
    load_results_for_dataset,
    sort_n_shots_names,
)


def compute_metrics_for_method(true_prevs, estim_prevs):
    # Compute per-sample errors
    mae_values = []
    mrae_values = []
    
    for true_prev, estim_prev in zip(true_prevs, estim_prevs):
        mae_val = errors.mae(true_prev, estim_prev)
        mae_values.append(mae_val)
        
        mrae_val = errors.mrae(true_prev, estim_prev)
        mrae_values.append(mrae_val)
    
    mae_values = np.array(mae_values)
    mrae_values = np.array(mrae_values)
    
    return {
        'mae_mean': np.mean(mae_values),
        'mae_std': np.std(mae_values),
        'mrae_mean': np.nanmean(mrae_values),
        'mrae_std': np.nanstd(mrae_values),
        'mae_values': mae_values,
        'mrae_values': mrae_values
    }


def organize_results_by_config(results):
    results_by_config = defaultdict(lambda: defaultdict(list))
    train_time_by_config = defaultdict(lambda: defaultdict(list))
    predict_time_by_config = defaultdict(lambda: defaultdict(list))
    elapsed_time_by_config = defaultdict(lambda: defaultdict(list))

    for result in results:
        n_shots_name = result['n_shots_name']
        method_name = result['method_name']
        results_by_config[n_shots_name][method_name].append({
            'true_prev': result['true_prev'],
            'estim_prev': result['estim_prev']
        })
        if result['train_time'] is not None:
            train_time_by_config[n_shots_name][method_name].append(result['train_time'])
        if result['predict_time'] is not None:
            predict_time_by_config[n_shots_name][method_name].append(result['predict_time'])
        if result['elapsed_time'] is not None:
            elapsed_time_by_config[n_shots_name][method_name].append(result['elapsed_time'])

    return results_by_config, train_time_by_config, predict_time_by_config, elapsed_time_by_config


def filter_grouped_by_method(grouped_by_config, include_pattern=None, exclude_pattern=None):
    filtered_grouped = defaultdict(dict)

    for n_shots_name, methods in grouped_by_config.items():
        all_method_names = sort_methods_for_summary(methods.keys())
        filtered_method_names = filter_methods_by_regex(all_method_names, include_pattern, exclude_pattern)

        if not filtered_method_names:
            print(f"  No methods found for {n_shots_name} after applying filters")
            continue

        for method_name in filtered_method_names:
            filtered_grouped[n_shots_name][method_name] = methods[method_name]

    return filtered_grouped


def compute_metrics_by_config(results_by_config):
    metrics_by_config = defaultdict(dict)

    for n_shots_name, methods in results_by_config.items():
        for method_name, method_results in methods.items():
            true_prevs = np.array([r['true_prev'] for r in method_results])
            estim_prevs = np.array([r['estim_prev'] for r in method_results])
            metrics_by_config[n_shots_name][method_name] = compute_metrics_for_method(true_prevs, estim_prevs)

    return metrics_by_config


def compute_time_metrics_by_config(time_values_by_config, prefix):
    metrics_by_config = defaultdict(dict)

    for n_shots_name, methods in time_values_by_config.items():
        for method_name, time_values in methods.items():
            time_array = np.array(time_values)
            metrics_by_config[n_shots_name][method_name] = {
                f'{prefix}_mean': np.mean(time_array),
                f'{prefix}_std': np.std(time_array)
            }

    return metrics_by_config


def merge_metric_views(mae_metrics_by_config, mrae_metrics_by_config):
    merged = defaultdict(dict)
    all_n_shots = set(mae_metrics_by_config.keys()) | set(mrae_metrics_by_config.keys())

    for n_shots_name in all_n_shots:
        all_methods = set(mae_metrics_by_config.get(n_shots_name, {}).keys()) | set(mrae_metrics_by_config.get(n_shots_name, {}).keys())
        for method_name in all_methods:
            entry = {}

            mae_metrics = mae_metrics_by_config.get(n_shots_name, {}).get(method_name)
            if mae_metrics is not None:
                entry['mae_mean'] = mae_metrics['mae_mean']
                entry['mae_std'] = mae_metrics['mae_std']
                entry['mae_values'] = mae_metrics.get('mae_values')

            mrae_metrics = mrae_metrics_by_config.get(n_shots_name, {}).get(method_name)
            if mrae_metrics is not None:
                entry['mrae_mean'] = mrae_metrics['mrae_mean']
                entry['mrae_std'] = mrae_metrics['mrae_std']
                entry['mrae_values'] = mrae_metrics.get('mrae_values')

            if entry:
                merged[n_shots_name][method_name] = entry

    return merged


def build_metric_and_time_views(results_mae, results_mrae, include_pattern=None, exclude_pattern=None):
    mae_results_by_config, _, _, _ = organize_results_by_config(results_mae)
    mrae_results_by_config, _, _, _ = organize_results_by_config(results_mrae)

    default_results = results_mrae or results_mae
    _, train_time_by_config, predict_time_by_config, elapsed_time_by_config = organize_results_by_config(default_results)

    filtered_mae_results = filter_grouped_by_method(
        mae_results_by_config,
        include_pattern=include_pattern,
        exclude_pattern=exclude_pattern,
    )
    filtered_mrae_results = filter_grouped_by_method(
        mrae_results_by_config,
        include_pattern=include_pattern,
        exclude_pattern=exclude_pattern,
    )
    filtered_train_times = filter_grouped_by_method(
        train_time_by_config,
        include_pattern=include_pattern,
        exclude_pattern=exclude_pattern,
    )
    filtered_predict_times = filter_grouped_by_method(
        predict_time_by_config,
        include_pattern=include_pattern,
        exclude_pattern=exclude_pattern,
    )
    filtered_elapsed_times = filter_grouped_by_method(
        elapsed_time_by_config,
        include_pattern=include_pattern,
        exclude_pattern=exclude_pattern,
    )

    mae_metrics = compute_metrics_by_config(filtered_mae_results)
    mrae_metrics = compute_metrics_by_config(filtered_mrae_results)
    merged_metrics = merge_metric_views(mae_metrics, mrae_metrics)

    return (
        merged_metrics,
        compute_time_metrics_by_config(filtered_train_times, 'train_time'),
        compute_time_metrics_by_config(filtered_predict_times, 'predict_time'),
        compute_time_metrics_by_config(filtered_elapsed_times, 'time'),
    )


def sort_methods_for_summary(method_names):
    return sort_methods(method_names, method_order=SUMMARY_METHOD_ORDER)


def is_few_shot_rank_case(n_shots_name):
    if not n_shots_name.startswith('few-'):
        return False
    parts = n_shots_name.split('-')
    if len(parts) < 2:
        return False
    try:
        value = int(parts[1])
    except ValueError:
        return False
    return 1 <= value <= 10


def prepare_latex_summary_data(metrics_by_config, metric_type='mae'):
    metric_key = f"{metric_type}_mean"
    metric_std_key = f"{metric_type}_std"

    n_shots_names = sort_n_shots_names(metrics_by_config.keys())

    all_methods = set()
    for n_shots_name in n_shots_names:
        all_methods.update(metrics_by_config[n_shots_name].keys())
    all_methods = sort_methods_for_summary(all_methods)

    ranks_by_config = {}
    metrics_data = defaultdict(dict)

    for n_shots_name in n_shots_names:
        methods = metrics_by_config[n_shots_name]
        valid_methods = [m for m in methods.keys() if not np.isnan(methods[m][metric_key])]

        if valid_methods:
            ranked = sorted(valid_methods, key=lambda m: methods[m][metric_key])
            ranks_by_config[n_shots_name] = {method: rank for rank, method in enumerate(ranked, 1)}
        else:
            ranks_by_config[n_shots_name] = {}

        for method in all_methods:
            if method in methods:
                metrics_data[method][n_shots_name] = {
                    'value': methods[method][metric_key],
                    'std': methods[method][metric_std_key],
                    'rank': ranks_by_config[n_shots_name].get(method, '')
                }

    mean_ranks = {}
    rank_shots_names = [n for n in n_shots_names if is_few_shot_rank_case(n)]

    for method in all_methods:
        ranks = [
            metrics_data[method][n_shots]['rank']
            for n_shots in rank_shots_names
            if n_shots in metrics_data[method] and isinstance(metrics_data[method][n_shots]['rank'], int)
        ]
        if ranks:
            mean_ranks[method] = np.mean(ranks)
        else:
            mean_ranks[method] = float('inf')

    return n_shots_names, all_methods, metrics_data, mean_ranks


def write_latex_compact_table(
    f,
    dataset_name,
    metrics_by_config,
    metric_type='mae',
    sort_by='method',
    caption_prefix=None,
    label_prefix='tab'
):
    metric_label_map = {
        'mae': 'MAE',
        'mrae': 'MRAE',
        'train_time': 'Training Time (s)',
        'predict_time': 'Prediction Time (s)',
        'time': 'Elapsed Time (s)'
    }
    metric_label = metric_label_map.get(metric_type, metric_type.upper())

    n_shots_names, all_methods, metrics_data, mean_ranks = prepare_latex_summary_data(metrics_by_config, metric_type)

    if sort_by == 'rank':
        sorted_methods = sorted(all_methods, key=lambda m: mean_ranks[m])
    else:
        sorted_methods = sort_methods_for_summary(all_methods)

    dataset_display = dataset_name.replace('_', ' ').title()
    if caption_prefix:
        caption = (
            f"{caption_prefix} {metric_label} across label budgets "
            "$n\\in\\{1,2,3,5,10,100,\\text{full}\\}$. "
            "Lower is better. Cells report the average and standard deviation. "
            "Superscript is the rank. Mean Rank is computed for $1\\leq n \\leq 10$."
        )
    else:
        caption = (
            f"{dataset_display}: {metric_label} across label budgets "
            "$n\\in\\{1,2,3,5,10,100,\\text{full}\\}$. "
            "Lower is better. Cells report the average and standard deviation. "
            "Superscript is the rank. Mean Rank is computed for $1\\leq n \\leq 10$."
        )

    safe_dataset = dataset_name.replace('_', '-')
    safe_metric = metric_type.replace('_', '-')
    label = f"{label_prefix}:{safe_dataset}-{safe_metric}"

    col_spec = 'l' + 'c' * (len(n_shots_names) + 1)

    f.write('\\begin{table}[t]\n')
    f.write('\\centering\n')
    f.write('\\small\n')
    f.write('\\setlength{\\tabcolsep}{4pt}\n')
    f.write(f'\\caption{{{caption}}}\n')
    f.write(f'\\label{{{label}}}\n')
    f.write('\\resizebox{\\textwidth}{!}{%\n')
    f.write(f'\\begin{{tabular}}{{{col_spec}}}\n')
    f.write('\\toprule\n')

    header_labels = [latex_budget_label(n, is_first=(i == 0)) for i, n in enumerate(n_shots_names)]
    f.write('Method & ' + ' & '.join(header_labels) + ' & Few-shot Mean Rank \\\\\n')
    f.write('\\midrule\n')

    for method in sorted_methods:
        f.write(f'{method} & ')
        cell_values = []

        for n_shots_name in n_shots_names:
            if n_shots_name in metrics_data[method]:
                data = metrics_data[method][n_shots_name]
                rank = data['rank']
                if isinstance(rank, int):
                    cell_values.append(
                        f"\\meanstdrank{{{data['value']:.6f}}}{{{data['std']:.6f}}}{{{rank}}}"
                    )
                else:
                    cell_values.append('-')
            else:
                cell_values.append('-')

        f.write(' & '.join(cell_values) + ' & ')

        mean_rank = mean_ranks[method]
        if mean_rank != float('inf'):
            f.write(f'{mean_rank:.2f} \\\\\n')
        else:
            f.write('- \\\\\n')

    f.write('\\bottomrule\n')
    f.write('\\end{tabular}\n')
    f.write('}\n')
    f.write('\\end{table}\n')


def generate_markdown_tables(dataset_name, results_by_config, train_time_by_config, predict_time_by_config, elapsed_time_by_config, sort_by='method', output_dir='./tables'):
    markdown_output_dir = os.path.join(output_dir, 'markdown')
    os.makedirs(markdown_output_dir, exist_ok=True)
    
    n_shots_names = sort_n_shots_names(results_by_config.keys())

    def write_metric_markdown(metric_type, source_by_config):
        metric_meta = {
            'mae': ('Mean Absolute Error (MAE)', 'MAE Mean', 'MAE Std', 'mae_mean', 'mae_std'),
            'mrae': ('Mean Relative Absolute Error (MRAE)', 'MRAE Mean', 'MRAE Std', 'mrae_mean', 'mrae_std'),
            'train_time': ('Training Time (seconds)', 'Training Time Mean', 'Training Time Std', 'train_time_mean', 'train_time_std'),
            'predict_time': ('Prediction Time (seconds)', 'Prediction Time Mean', 'Prediction Time Std', 'predict_time_mean', 'predict_time_std'),
            'time': ('Elapsed Time (seconds)', 'Elapsed Time Mean', 'Elapsed Time Std', 'time_mean', 'time_std'),
        }
        title, val_col, std_col, mean_key, std_key = metric_meta[metric_type]

        output_file = os.path.join(markdown_output_dir, f'{dataset_name}_{metric_type}.md')
        with open(output_file, 'w') as f:
            f.write(f'# {dataset_name.replace("_", " ").title()} - {title}\n\n')

            if not source_by_config:
                f.write('No metrics available.\n')
                print(f"Markdown table saved: {output_file}")
                return

            for n_shots_name in n_shots_names:
                if n_shots_name not in source_by_config:
                    continue

                methods = source_by_config[n_shots_name]
                f.write(f'## {n_shots_name}\n\n')
                f.write(f'| Rank | Method | {val_col} | {std_col} |\n')
                f.write('|------|--------|-----------|----------|\n')

                valid_methods = [m for m in methods.keys() if not np.isnan(methods[m][mean_key])]
                if valid_methods:
                    ranked_methods = sorted(valid_methods, key=lambda m: methods[m][mean_key])
                    rank_dict = {method: rank for rank, method in enumerate(ranked_methods, 1)}
                    best_value = methods[ranked_methods[0]][mean_key]
                else:
                    ranked_methods = []
                    rank_dict = {}
                    best_value = None

                if sort_by == 'rank':
                    sorted_methods = ranked_methods if valid_methods else sort_methods_for_summary(methods.keys())
                else:
                    sorted_methods = sort_methods_for_summary(methods.keys())

                for method_name in sorted_methods:
                    metrics = methods[method_name]
                    rank = rank_dict.get(method_name, '')
                    value = metrics[mean_key]
                    std = metrics[std_key]
                    if best_value is not None and value == best_value:
                        value_str = f'**{value:.6f}**'
                    else:
                        value_str = f'{value:.6f}'
                    f.write(f'| {rank} | {method_name} | {value_str} | {std:.6f} |\n')

                f.write('\n')

        print(f"Markdown table saved: {output_file}")

    write_metric_markdown('mae', results_by_config)
    write_metric_markdown('mrae', results_by_config)
    write_metric_markdown('train_time', train_time_by_config)
    write_metric_markdown('predict_time', predict_time_by_config)

    # Backward compatibility for legacy outputs that only contain elapsed time
    if elapsed_time_by_config:
        write_metric_markdown('time', elapsed_time_by_config)


def generate_latex_tables(dataset_name, results_by_config, train_time_by_config, predict_time_by_config, elapsed_time_by_config, sort_by='method', output_dir='./tables'):
    latex_output_dir = os.path.join(output_dir, 'latex')
    os.makedirs(latex_output_dir, exist_ok=True)
    
    def write_metric_latex(metric_type, source_by_config):
        output_file = os.path.join(latex_output_dir, f'{dataset_name}_{metric_type}.tex')
        with open(output_file, 'w') as f:
            f.write('\\renewcommand{\\meanstdrank}[3]{\\num{#1} $\\pm$ \\num{#2} $^{#3}$}\n\n')
            if not source_by_config:
                f.write(f'% No {metric_type.upper()} metrics available for {dataset_name}.\n')
                print(f"LaTeX table saved: {output_file}")
                return
            write_latex_compact_table(
                f,
                dataset_name,
                source_by_config,
                metric_type=metric_type,
                sort_by=sort_by,
                caption_prefix=f'{dataset_name.replace("_", " ").title()}:',
                label_prefix='tab'
            )
        print(f"LaTeX table saved: {output_file}")

    write_metric_latex('mae', results_by_config)
    write_metric_latex('mrae', results_by_config)
    write_metric_latex('train_time', train_time_by_config)
    write_metric_latex('predict_time', predict_time_by_config)

    # Backward compatibility for legacy outputs that only contain elapsed time
    if elapsed_time_by_config:
        write_metric_latex('time', elapsed_time_by_config)


def generate_tables_for_dataset(dataset_name, sort_by='method', include_pattern=None, exclude_pattern=None, output_dir='./tables'):
    print(f"\nProcessing {dataset_name}...")
    
    results_mae = load_results_for_dataset(dataset_name, optimization_metric='mae')
    results_mrae = load_results_for_dataset(dataset_name, optimization_metric='mrae')

    if not results_mae and not results_mrae:
        print(f"  No results found for {dataset_name}")
        return

    metrics_by_config, train_time_metrics_by_config, predict_time_metrics_by_config, elapsed_time_metrics_by_config = build_metric_and_time_views(
        results_mae,
        results_mrae,
        include_pattern=include_pattern,
        exclude_pattern=exclude_pattern,
    )

    for n_shots_name, methods in metrics_by_config.items():
        for method_name, metrics in methods.items():
            print(
                f"  {n_shots_name} - {method_name}: "
                f"MAE={metrics.get('mae_mean', np.nan):.6f}±{metrics.get('mae_std', np.nan):.6f}, "
                f"MRAE={metrics.get('mrae_mean', np.nan):.6f}±{metrics.get('mrae_std', np.nan):.6f}"
            )

    if not metrics_by_config:
        print(f"  No metrics available for {dataset_name} after applying filters")
        return

    generate_markdown_tables(
        dataset_name,
        metrics_by_config,
        train_time_metrics_by_config,
        predict_time_metrics_by_config,
        elapsed_time_metrics_by_config,
        sort_by=sort_by,
        output_dir=output_dir
    )
    generate_latex_tables(
        dataset_name,
        metrics_by_config,
        train_time_metrics_by_config,
        predict_time_metrics_by_config,
        elapsed_time_metrics_by_config,
        sort_by=sort_by,
        output_dir=output_dir
    )
    return

def generate_markdown_summary_tables(dataset_name, metrics_by_config, metric_type='mae', sort_by='method', output_dir='./tables'):
    markdown_output_dir = os.path.join(output_dir, 'markdown')
    os.makedirs(markdown_output_dir, exist_ok=True)
    
    metric_key = f"{metric_type}_mean"
    metric_std_key = f"{metric_type}_std"
    metric_label_map = {
        'mae': 'MAE',
        'mrae': 'MRAE',
        'train_time': 'Training Time (s)',
        'predict_time': 'Prediction Time (s)',
        'time': 'Elapsed Time (s)'
    }
    metric_label = metric_label_map.get(metric_type, metric_type.upper())
    output_file = os.path.join(markdown_output_dir, f'{dataset_name}_summary_{metric_type}.md')
    
    # Custom sort function for few-shot names
    def sort_key(x):
        if x == 'full':
            return (float('inf'), 0)
        parts = x.split('-')
        if len(parts) >= 2:
            try:
                return (0, int(parts[1]))
            except ValueError:
                return (1, x)
        return (1, x)
    
    # Sort n_shots_names
    n_shots_names = sorted(metrics_by_config.keys(), key=sort_key)
    
    # Collect all methods
    all_methods = set()
    for n_shots_name in n_shots_names:
        all_methods.update(metrics_by_config[n_shots_name].keys())
    all_methods = sort_methods_for_summary(all_methods)
    
    # Compute ranks for each configuration and collect metrics
    ranks_by_config = {}
    metrics_data = defaultdict(dict)
    
    for n_shots_name in n_shots_names:
        methods = metrics_by_config[n_shots_name]
        
        # Only consider methods with valid metric values
        valid_methods = [m for m in methods.keys() if not np.isnan(methods[m][metric_key])]
        
        # Rank methods by metric value
        if valid_methods:
            ranked = sorted(valid_methods, key=lambda m: methods[m][metric_key])
            ranks_by_config[n_shots_name] = {method: rank for rank, method in enumerate(ranked, 1)}
        else:
            ranks_by_config[n_shots_name] = {}
        
        # Store metrics
        for method in all_methods:
            if method in methods:
                metrics_data[method][n_shots_name] = {
                    'value': methods[method][metric_key],
                    'std': methods[method][metric_std_key],
                    'rank': ranks_by_config[n_shots_name].get(method, '')
                }
    
    # Compute mean rank for each method
    mean_ranks = {}
    rank_shots_names = [n for n in n_shots_names if is_few_shot_rank_case(n)]

    for method in all_methods:
        ranks = [
            metrics_data[method][n_shots]['rank']
            for n_shots in rank_shots_names
            if n_shots in metrics_data[method] and isinstance(metrics_data[method][n_shots]['rank'], int)
        ]
        if ranks:
            mean_ranks[method] = np.mean(ranks)
        else:
            mean_ranks[method] = float('inf')
    
    # Sort methods
    if sort_by == 'rank':
        sorted_methods = sorted(all_methods, key=lambda m: mean_ranks[m])
    else:  # sort_by == 'method'
        sorted_methods = sort_methods_for_summary(all_methods)
    
    with open(output_file, 'w') as f:
        f.write(f'# {dataset_name.replace("_", " ").title()} - {metric_label} Summary\n\n')
        
        # Write table header
        f.write('| Method | ')
        for n_shots_name in n_shots_names:
            f.write(f'{n_shots_name} | ')
        f.write('Mean Rank |\n')
        
        f.write('|--------|')
        for _ in n_shots_names:
            f.write('------|')
        f.write('----------|\n')
        
        # Write table rows
        for method in sorted_methods:
            f.write(f'| {method} | ')
            for n_shots_name in n_shots_names:
                if n_shots_name in metrics_data[method]:
                    data = metrics_data[method][n_shots_name]
                    value = data['value']
                    std = data['std']
                    rank = data['rank']
                    if isinstance(rank, int):
                        f.write(f'{value:.6f} ± {std:.6f} (#{rank}) | ')
                    else:
                        f.write(f'{value:.6f} ± {std:.6f} | ')
                else:
                    f.write('- | ')
            
            mean_rank = mean_ranks[method]
            if mean_rank != float('inf'):
                f.write(f'{mean_rank:.2f} |\n')
            else:
                f.write('- |\n')
    
    print(f"Markdown summary table saved: {output_file}")


def generate_latex_summary_tables(dataset_name, metrics_by_config, metric_type='mae', sort_by='method', output_dir='./tables'):
    latex_output_dir = os.path.join(output_dir, 'latex')
    os.makedirs(latex_output_dir, exist_ok=True)
    
    output_file = os.path.join(latex_output_dir, f'{dataset_name}_summary_{metric_type}.tex')

    with open(output_file, 'w') as f:
        f.write('\\renewcommand{\\meanstdrank}[3]{\\num{#1} $\\pm$ \\num{#2} $^{#3}$}\n\n')
        caption_prefix = 'Average' if dataset_name == 'all_datasets' else f'{dataset_name.replace("_", " ").title()}:'
        write_latex_compact_table(
            f,
            dataset_name,
            metrics_by_config,
            metric_type=metric_type,
            sort_by=sort_by,
            caption_prefix=caption_prefix,
            label_prefix='tab'
        )
    
    print(f"LaTeX summary table saved: {output_file}")


def generate_summary_tables_for_dataset(dataset_name, sort_by='method', include_pattern=None, exclude_pattern=None, output_dir='./tables'):
    print(f"\nProcessing summary tables for {dataset_name}...")
    
    results_mae = load_results_for_dataset(dataset_name, optimization_metric='mae')
    results_mrae = load_results_for_dataset(dataset_name, optimization_metric='mrae')

    if not results_mae and not results_mrae:
        print(f"  No results found for {dataset_name}")
        return

    metrics_by_config, train_time_metrics_by_config, predict_time_metrics_by_config, elapsed_time_metrics_by_config = build_metric_and_time_views(
        results_mae,
        results_mrae,
        include_pattern=include_pattern,
        exclude_pattern=exclude_pattern,
    )

    if not metrics_by_config:
        print(f"  No summary metrics available for {dataset_name} after applying filters")
        return

    generate_markdown_summary_tables(dataset_name, metrics_by_config, metric_type='mae', sort_by=sort_by, output_dir=output_dir)
    generate_markdown_summary_tables(dataset_name, metrics_by_config, metric_type='mrae', sort_by=sort_by, output_dir=output_dir)
    generate_markdown_summary_tables(dataset_name, train_time_metrics_by_config, metric_type='train_time', sort_by=sort_by, output_dir=output_dir)
    generate_markdown_summary_tables(dataset_name, predict_time_metrics_by_config, metric_type='predict_time', sort_by=sort_by, output_dir=output_dir)
    if elapsed_time_metrics_by_config:
        generate_markdown_summary_tables(dataset_name, elapsed_time_metrics_by_config, metric_type='time', sort_by=sort_by, output_dir=output_dir)
    generate_latex_summary_tables(dataset_name, metrics_by_config, metric_type='mae', sort_by=sort_by, output_dir=output_dir)
    generate_latex_summary_tables(dataset_name, metrics_by_config, metric_type='mrae', sort_by=sort_by, output_dir=output_dir)
    generate_latex_summary_tables(dataset_name, train_time_metrics_by_config, metric_type='train_time', sort_by=sort_by, output_dir=output_dir)
    generate_latex_summary_tables(dataset_name, predict_time_metrics_by_config, metric_type='predict_time', sort_by=sort_by, output_dir=output_dir)
    if elapsed_time_metrics_by_config:
        generate_latex_summary_tables(dataset_name, elapsed_time_metrics_by_config, metric_type='time', sort_by=sort_by, output_dir=output_dir)
    
def generate_summary_tables_across_datasets(datasets, sort_by='method', include_pattern=None, exclude_pattern=None, output_dir='./tables'):
    print("\nProcessing summary tables across all datasets...")

    pooled_results_mae = []
    pooled_results_mrae = []
    for dataset_name in datasets:
        pooled_results_mae.extend(load_results_for_dataset(dataset_name, optimization_metric='mae'))
        pooled_results_mrae.extend(load_results_for_dataset(dataset_name, optimization_metric='mrae'))

    if not pooled_results_mae and not pooled_results_mrae:
        print("  No pooled results available across datasets")
        return

    metrics_by_config, train_time_metrics_by_config, predict_time_metrics_by_config, elapsed_time_metrics_by_config = build_metric_and_time_views(
        pooled_results_mae,
        pooled_results_mrae,
        include_pattern=include_pattern,
        exclude_pattern=exclude_pattern,
    )

    for n_shots_name, methods in metrics_by_config.items():
        for method_name, metrics in methods.items():
            print(
                f"  {n_shots_name} - {method_name}: "
                f"MAE={metrics.get('mae_mean', np.nan):.6f}±{metrics.get('mae_std', np.nan):.6f}, "
                f"MRAE={metrics.get('mrae_mean', np.nan):.6f}±{metrics.get('mrae_std', np.nan):.6f}"
            )

    if not metrics_by_config:
        print("  No pooled summary metrics available across datasets after applying filters")
        return

    pooled_name = 'all_datasets'

    generate_markdown_summary_tables(pooled_name, metrics_by_config, metric_type='mae', sort_by=sort_by, output_dir=output_dir)
    generate_markdown_summary_tables(pooled_name, metrics_by_config, metric_type='mrae', sort_by=sort_by, output_dir=output_dir)
    generate_markdown_summary_tables(pooled_name, train_time_metrics_by_config, metric_type='train_time', sort_by=sort_by, output_dir=output_dir)
    generate_markdown_summary_tables(pooled_name, predict_time_metrics_by_config, metric_type='predict_time', sort_by=sort_by, output_dir=output_dir)
    if elapsed_time_metrics_by_config:
        generate_markdown_summary_tables(pooled_name, elapsed_time_metrics_by_config, metric_type='time', sort_by=sort_by, output_dir=output_dir)
    generate_latex_summary_tables(pooled_name, metrics_by_config, metric_type='mae', sort_by=sort_by, output_dir=output_dir)
    generate_latex_summary_tables(pooled_name, metrics_by_config, metric_type='mrae', sort_by=sort_by, output_dir=output_dir)
    generate_latex_summary_tables(pooled_name, train_time_metrics_by_config, metric_type='train_time', sort_by=sort_by, output_dir=output_dir)
    generate_latex_summary_tables(pooled_name, predict_time_metrics_by_config, metric_type='predict_time', sort_by=sort_by, output_dir=output_dir)
    if elapsed_time_metrics_by_config:
        generate_latex_summary_tables(pooled_name, elapsed_time_metrics_by_config, metric_type='time', sort_by=sort_by, output_dir=output_dir)

def generate_summary_tables_across_datasets_excluding_optimization_refs(
    datasets,
    sort_by='method',
    include_pattern=None,
    exclude_pattern=None,
    output_dir='./tables'
):
    filtered_datasets = [d for d in datasets if d not in OPTIMIZATION_REFERENCE_DATASETS]

    if not filtered_datasets:
        print(
            "\nSkipping no-opt summary tables: no datasets left after excluding "
            f"{sorted(OPTIMIZATION_REFERENCE_DATASETS)}"
        )
        return

    print(
        "\nProcessing summary tables across datasets excluding optimization references: "
        f"{', '.join(sorted(OPTIMIZATION_REFERENCE_DATASETS))}"
    )

    pooled_results_mae = []
    pooled_results_mrae = []
    for dataset_name in filtered_datasets:
        pooled_results_mae.extend(load_results_for_dataset(dataset_name, optimization_metric='mae'))
        pooled_results_mrae.extend(load_results_for_dataset(dataset_name, optimization_metric='mrae'))

    if not pooled_results_mae and not pooled_results_mrae:
        print("  No pooled results available for no-opt summary tables")
        return

    metrics_by_config, _, _, _ = build_metric_and_time_views(
        pooled_results_mae,
        pooled_results_mrae,
        include_pattern=include_pattern,
        exclude_pattern=exclude_pattern,
    )

    if not metrics_by_config:
        print("  No pooled MAE/MRAE metrics available for no-opt summary tables")
        return

    pooled_name = 'all_datasets_no_opt_refs'
    generate_markdown_summary_tables(pooled_name, metrics_by_config, metric_type='mae', sort_by=sort_by, output_dir=output_dir)
    generate_markdown_summary_tables(pooled_name, metrics_by_config, metric_type='mrae', sort_by=sort_by, output_dir=output_dir)
    generate_latex_summary_tables(pooled_name, metrics_by_config, metric_type='mae', sort_by=sort_by, output_dir=output_dir)
    generate_latex_summary_tables(pooled_name, metrics_by_config, metric_type='mrae', sort_by=sort_by, output_dir=output_dir)


if __name__ == '__main__':
    qp.environ['SAMPLE_SIZE'] = 500

    parser = argparse.ArgumentParser(description='Generate quantification result tables')
    parser.add_argument('--format', choices=['detailed', 'summary'], default='detailed',
                        help='Table format: detailed (default) or summary')
    parser.add_argument('--sort-by', choices=['method', 'rank'], default='method',
                        help='Sort rows by method name (default) or rank')
    parser.add_argument('--include', type=str, default=None,
                        help='Regex pattern for methods to include (if set, only matching methods are included)')
    parser.add_argument('--exclude', type=str, default=None,
                        help='Regex pattern for methods to exclude (matching methods are excluded)')
    parser.add_argument('--output-dir', type=str, default='./tables',
                        help='Base output directory for tables (default: ./tables)')
    args = parser.parse_args()

    # Discover datasets from results folder
    results_dir = './results'
    if not os.path.exists(results_dir):
        print(f"Results directory '{results_dir}' not found")
        datasets = []
    else:
        datasets = discover_result_datasets(results_dir)
    
    print(f"Generating {args.format} tables sorted by: {args.sort_by}")
    for dataset_name in datasets:
        if args.format == 'summary':
            generate_summary_tables_for_dataset(
                dataset_name,
                sort_by=args.sort_by,
                include_pattern=args.include,
                exclude_pattern=args.exclude,
                output_dir=args.output_dir
            )
        else:
            generate_tables_for_dataset(
                dataset_name,
                sort_by=args.sort_by,
                include_pattern=args.include,
                exclude_pattern=args.exclude,
                output_dir=args.output_dir
            )

    generate_summary_tables_across_datasets(
        datasets,
        sort_by=args.sort_by,
        include_pattern=args.include,
        exclude_pattern=args.exclude,
        output_dir=args.output_dir
    )

    generate_summary_tables_across_datasets_excluding_optimization_refs(
        datasets,
        sort_by=args.sort_by,
        include_pattern=args.include,
        exclude_pattern=args.exclude,
        output_dir=args.output_dir
    )
    
    print("\nTable generation complete!")
