import os
import quapy as qp
import numpy as np
import time
import argparse

from quapy.protocol import APP
import json

from experiment_utils import (
    build_aggregative_quantifier,
    build_few_shot_model,
    build_fspl_quantifier,
    iter_benchmark_datasets,
    sample_few_shot,
)
from method_registry import normalize_method_name

TUNING_RANKINGS_FILE = './results/tuning_rankings/all_rankings.json'
_TUNING_INDEX = None
OPTIMIZED_FEW_SHOT_METHODS = {'FSPL', 'FSMM', 'FSGMM', 'FSGPEM'}
SUPPORTED_OPTIMIZATION_METRICS = {'mrae', 'mae', 'both'}
SUPPORTED_METHOD_FILTERS = {
    'CC_LR',
    'ACC_LR',
    'PCC_LR',
    'PACC_LR',
    'EMQ_LR',
    'DYS_LR',
    'KDEYML_LR',
    'FSPL',
    'FSMM',
    'FSNN',
    'FSGMM',
    'FSGPEM',
}


def dataset_main_type(dataset_name):
    if dataset_name.startswith('uci_'):
        return 'uci'
    if dataset_name.startswith('review_') or dataset_name.startswith('twitter_'):
        return 'review'
    return None


def tuning_dataset_main_type(dataset_name):
    if dataset_name in {'hp', 'kindle', 'imdb', 'semeval16'}:
        return 'review'
    return 'uci'


def load_tuning_index(path=TUNING_RANKINGS_FILE):
    global _TUNING_INDEX
    if _TUNING_INDEX is not None:
        return _TUNING_INDEX

    best_by_key = {}
    available_shots = {}

    try:
        with open(path, 'r', encoding='utf-8') as f:
            rows = json.load(f)
    except FileNotFoundError:
        _TUNING_INDEX = {'best_by_key': {}, 'available_shots': {}}
        return _TUNING_INDEX

    for row in rows:
        metric = str(row.get('metric', 'mrae')).lower()
        method = row.get('method')
        n_shots = row.get('n_shots')
        config = row.get('config')
        rank = row.get('rank', np.inf)
        tuning_dataset = row.get('dataset', '')
        main_type = tuning_dataset_main_type(tuning_dataset)

        if method is None or n_shots is None:
            continue

        key = (metric, main_type, method, int(n_shots))
        prev = best_by_key.get(key)
        if prev is None or rank < prev['rank']:
            best_by_key[key] = {'rank': rank, 'config': config}

        available_shots.setdefault((metric, main_type, method), set()).add(int(n_shots))

    _TUNING_INDEX = {'best_by_key': best_by_key, 'available_shots': available_shots}
    return _TUNING_INDEX


def get_best_tuned_config(dataset_name, method, n_shots, optimization_metric='mrae'):
    tuning_index = load_tuning_index()
    main_type = dataset_main_type(dataset_name)
    if main_type is None:
        return None

    optimization_metric = str(optimization_metric or 'mrae').lower()
    shot_key = (optimization_metric, main_type, method)
    shots = sorted(tuning_index['available_shots'].get(shot_key, []))
    if not shots:
        return None

    target = max(shots) if n_shots == -1 else int(n_shots)
    closest_shot = min(shots, key=lambda s: (abs(s - target), s))
    selected = tuning_index['best_by_key'].get((optimization_metric, main_type, method, closest_shot))
    if selected is None:
        return None
    return selected['config']


def _selected_optimization_metrics(raw_value):
    value = str(raw_value or 'both').strip().lower()
    if value == 'both':
        return ['mrae', 'mae']
    return [value]


def _is_metric_tuned_method(method_name):
    return normalize_method_name(method_name) in OPTIMIZED_FEW_SHOT_METHODS


def _result_filename(dataset_name, n_shots_name, method_name, sample_idx, optimization_metric=None):
    metric_suffix = ''
    if _is_metric_tuned_method(method_name) and optimization_metric == 'mae':
        metric_suffix = '_opt-mae'
    return f'./results/{dataset_name}/result_{n_shots_name}_{method_name}{metric_suffix}_sample{sample_idx}.json'


def models(train_size, dataset_name, n_shots, method_filter=None, optimization_metric='both'):
    method_filter = (method_filter or '').strip().upper()
    optimization_metrics = _selected_optimization_metrics(optimization_metric)

    def _include(method_tag, method_name):
        if not method_filter:
            return True
        return method_filter in {method_tag.upper(), method_name.upper()}

    baseline_methods = [
        ('CC_LR', 'CC'),
        ('ACC_LR', 'ACC'),
        ('PCC_LR', 'PCC'),
        ('PACC_LR', 'PACC'),
        ('EMQ_LR', 'EMQ'),
        ('DyS_LR', 'DyS'),
        ('KDEyML_LR', 'KDEyML'),
    ]
    for method_label, quantifier_name in baseline_methods:
        if _include(method_label, method_label):
            yield method_label, build_aggregative_quantifier(quantifier_name, train_size=train_size), None

    if _include('FSPL', 'FSPL'):
        for target_metric in optimization_metrics:
            fspl_cfg = get_best_tuned_config(dataset_name, 'FSPL', n_shots, optimization_metric=target_metric) or {}
            fspl_sampling = fspl_cfg.get('sampling', 'MC')
            fspl_n_pseudo_labels = int(fspl_cfg.get('n_pseudo_labels', 10))
            fspl_quant_name, _ = build_fspl_quantifier(
                fspl_cfg.get('quantifier', 'CC'),
                train_size=train_size,
            )

            fspl_method_name = f'FSPL-{fspl_sampling}-{fspl_n_pseudo_labels}_{fspl_quant_name}_LR'
            if not _include('FSPL', fspl_method_name):
                continue

            model, _ = build_few_shot_model(
                'FSPL',
                cfg={
                    'sampling': fspl_sampling,
                    'n_pseudo_labels': fspl_n_pseudo_labels,
                    'quantifier': fspl_quant_name,
                },
                train_size=train_size,
            )
            yield fspl_method_name, model, target_metric

    if _include('FSMM', 'FSMM'):
        for target_metric in optimization_metrics:
            cfg = get_best_tuned_config(dataset_name, 'FSMM', n_shots, optimization_metric=target_metric) or {}
            yield 'FSMM', build_few_shot_model('FSMM', cfg=cfg), target_metric
    if _include('FSNN', 'FSNN'):
        yield 'FSNN', build_few_shot_model('FSNN'), None

    for target_metric in optimization_metrics:
        fsgmm_cfg = get_best_tuned_config(dataset_name, 'FSGMM', n_shots, optimization_metric=target_metric) or {}
        fsgmm_components = int(fsgmm_cfg.get('n_components', 2))
        fsgmm_method_name = f'FSGMM-{fsgmm_components}'
        if _include('FSGMM', fsgmm_method_name):
            yield fsgmm_method_name, build_few_shot_model('FSGMM', cfg=fsgmm_cfg), target_metric

    if _include('FSGPEM', 'FSGPEM'):
        for target_metric in optimization_metrics:
            fsgpem_cfg = get_best_tuned_config(dataset_name, 'FSGPEM', n_shots, optimization_metric=target_metric) or {}
            yield 'FSGPEM', build_few_shot_model('FSGPEM', cfg=fsgpem_cfg), target_metric


def run_dataset_experiments(dataset_name, train, test, n_shots=10, few_shots_repeats=5, protocol_repeats=100, random_state=0, overwrite=False, method_filter=None, optimization_metric='both'):
    np.random.seed(random_state)

    if n_shots==-1:
        few_shots_repeats = 1
        n_shots_name = 'full'
    else:
        n_shots_name = f'few-{n_shots}'

    os.makedirs(f'./results/{dataset_name}', exist_ok=True)

    for few_shots_counter in range(few_shots_repeats):
        # Sample few-shot training set
        if n_shots!=-1:
            exp_train = sample_few_shot(train, n_shots)
            print(f"Few-shots sample #{few_shots_counter}: original training size: {len(train)}, few-shot training size: {len(exp_train)}")
        else:
            exp_train = train
            print(f"Training size: {len(exp_train)}")

        for method_name, model, run_optimization_metric in models(
            len(exp_train),
            dataset_name,
            n_shots,
            method_filter=method_filter,
            optimization_metric=optimization_metric,
        ):
            # Generate output filename for this specific method on this dataset
            result_filename = _result_filename(
                dataset_name,
                n_shots_name,
                method_name,
                few_shots_counter,
                optimization_metric=run_optimization_metric,
            )
            
            # Check if result already exists
            if os.path.exists(result_filename) and not overwrite:
                print(
                    f'n_shots={n_shots}, dataset={dataset_name}, method={method_name}, '
                    f'opt_metric={run_optimization_metric or "shared"}, '
                    f'sample={few_shots_counter}/{few_shots_repeats} - SKIPPED (file exists)'
                )
                continue
            
            print(
                f'n_shots={n_shots}, dataset={dataset_name}, method={method_name}, '
                f'opt_metric={run_optimization_metric or "shared"}, sample={few_shots_counter}/{few_shots_repeats}'
            )
            
            # Start timing
            start_time = time.time()

            try:
                model.fit(*exp_train.Xy)
            except Exception as e:
                with open(f'./results/failed_experiments.txt',mode='+at',encoding='utf-8') as output_file:
                    print(
                        f'{dataset_name}, {method_name}, {n_shots}, opt_metric={run_optimization_metric or "shared"}, '
                        f'sample{few_shots_counter}, "{str(e).replace('"','\"')}"',
                        file=output_file,
                    )
                continue
            train_time = time.time()
            true_prev, estim_prev = qp.evaluation.prediction(model, APP(test, repeats=protocol_repeats, random_state=random_state))
            
            # End timing
            end_time = time.time()
            predict_time = end_time - train_time
            train_time = train_time - start_time

            # Save result for this specific model on this dataset
            result = {
                'dataset': dataset_name,
                'n_shots': n_shots,
                'n_shots_name': n_shots_name,
                'method_name': method_name,
                'sample': few_shots_counter,
                'optimization_metric': run_optimization_metric,
                'true_prev': true_prev.tolist(),
                'estim_prev': estim_prev.tolist(),
                'tr_prev': exp_train.prevalence().tolist(),
                'train_time': train_time,
                'predict_time': predict_time
            }
            
            with open(result_filename, 'w') as f:
                json.dump(result, f, indent=2)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Run few-shot quantification experiments.')
    parser.add_argument(
        '--method',
        type=str,
        default='',
        help='Run only one method (e.g., FSPL, FSMM, FSNN, FSGMM, FSGPEM, CC_LR, ACC_LR, PCC_LR, PACC_LR, EMQ_LR, DyS_LR, KDEyML_LR).',
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Overwrite existing result files instead of skipping them.',
    )
    parser.add_argument(
        '--optimization-metric',
        type=str,
        default='both',
        help='Which tuned-parameter objective to use for optimized few-shot methods: mrae, mae, or both.',
    )
    args = parser.parse_args()

    method_filter = args.method.strip().upper()
    if method_filter and method_filter not in SUPPORTED_METHOD_FILTERS:
        raise ValueError(
            f"Unknown method '{args.method}'. Expected one of: {', '.join(sorted(SUPPORTED_METHOD_FILTERS))}."
        )
    optimization_metric = args.optimization_metric.strip().lower()
    if optimization_metric not in SUPPORTED_OPTIMIZATION_METRICS:
        raise ValueError(
            f"Unknown optimization metric '{args.optimization_metric}'. "
            f"Expected one of: {', '.join(sorted(SUPPORTED_OPTIMIZATION_METRICS))}."
        )

    os.makedirs('./results',exist_ok=True)
    try:
        os.remove('./results/failed_experiments.txt')
    except FileNotFoundError:
        pass

    few_shots_repeats = 5
    protocol_repeats = 100
    random_state = 42
    overwrite = args.overwrite
    qp.environ['N_JOBS']=10
    qp.environ['SAMPLE_SIZE'] = 500

    if method_filter:
        print(f'[INFO] Running only method: {method_filter}')
    if overwrite:
        print('[INFO] Overwrite mode enabled: existing results will be replaced.')
    print(f'[INFO] Tuned few-shot methods will use optimization metric: {optimization_metric}')

    for dataset_name, (train, test) in iter_benchmark_datasets():
        n_shots_values = [1,2,3,5,10,100,-1]
        for n_shots in n_shots_values:
            run_dataset_experiments(
                dataset_name,
                train,
                test,
                n_shots,
                few_shots_repeats,
                protocol_repeats,
                random_state,
                overwrite,
                method_filter,
                optimization_metric,
            )
