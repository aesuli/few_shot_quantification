import os
import quapy as qp
import numpy as np
import time
import argparse

import json

from experiment_utils import (
    build_aggregative_quantifier,
    build_few_shot_model,
    build_fspl_quantifier,
    dataset_group,
    evaluation_protocol,
    benchmark_dataset_loaders,
    few_shot_seed,
    iter_datasets,
    sample_few_shot,
)
from method_registry import method_supports_setting, normalize_method_name
from optimization import selected_configurations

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
N_SHOTS_VALUES = [1, 2, 3, 5, 10, 100, -1]


def load_tuning_index(path=TUNING_RANKINGS_FILE):
    """
    Configurations selected by the optimization procedure (optimization.py), for each evaluation
    measure, group of datasets (uci_binary, uci_multiclass, text), method, and few-shot size.
    """
    global _TUNING_INDEX
    if _TUNING_INDEX is not None:
        return _TUNING_INDEX

    try:
        with open(path, 'r', encoding='utf-8') as f:
            rows = json.load(f)
    except FileNotFoundError:
        print(f'[WARN] {path} not found: the default configurations will be used. Run optimization.py first.')
        rows = []

    best_by_key = {}
    available_shots = {}
    for (metric, group, method, n_shots), selection in selected_configurations(rows).items():
        best_by_key[(metric, group, method, n_shots)] = selection['config']
        available_shots.setdefault((metric, group, method), set()).add(n_shots)

    _TUNING_INDEX = {'best_by_key': best_by_key, 'available_shots': available_shots}
    return _TUNING_INDEX


def get_best_tuned_config(dataset_name, method, n_shots, optimization_metric='mrae'):
    tuning_index = load_tuning_index()
    group = dataset_group(dataset_name)

    optimization_metric = str(optimization_metric or 'mrae').lower()
    shot_key = (optimization_metric, group, method)
    shots = sorted(tuning_index['available_shots'].get(shot_key, []))
    if not shots:
        return None

    target = max(shots) if n_shots == -1 else int(n_shots)
    closest_shot = min(shots, key=lambda s: (abs(s - target), s))
    return tuning_index['best_by_key'].get((optimization_metric, group, method, closest_shot))


def _selected_optimization_metrics(raw_value):
    value = str(raw_value or 'both').strip().lower()
    if value == 'both':
        return ['mrae', 'mae']
    return [value]


def _is_metric_tuned_method(method_name):
    return normalize_method_name(method_name) in OPTIMIZED_FEW_SHOT_METHODS


def _result_filename(dataset_name, n_shots_name, method_name, sample_idx, optimization_metric=None, results_dir='./results'):
    metric_suffix = ''
    if _is_metric_tuned_method(method_name) and optimization_metric == 'mae':
        metric_suffix = '_opt-mae'
    return os.path.join(results_dir, dataset_name, f'result_{n_shots_name}_{method_name}{metric_suffix}_sample{sample_idx}.json')


def fspl_method_name(cfg, quantifier_name):
    sampling = cfg.get('sampling', 'MC')
    if sampling == 'CT':
        threshold = str(float(cfg['confidence_threshold'])).replace('.', 'p')
        cap = cfg.get('max_pseudo_labels_per_class')
        cap = 'none' if cap is None else str(int(cap))
        return f'FSPL-CT-t{threshold}-cap{cap}_{quantifier_name}_LR'
    return f'FSPL-{sampling}-{int(cfg.get("n_pseudo_labels", 10))}_{quantifier_name}_LR'


def models(train_size, dataset_name, n_shots, method_filter=None, optimization_metric='both',
           n_classes=2, min_class_support=None, random_state=None):
    method_filter = (method_filter or '').strip().upper()
    optimization_metrics = _selected_optimization_metrics(optimization_metric)
    if min_class_support is None:
        min_class_support = train_size // n_classes

    def _include(method_tag, method_name):
        if not method_filter:
            return True
        return method_filter in {method_tag.upper(), method_name.upper()}

    def _compatible(method_name):
        return method_supports_setting(method_name, n_classes, min_class_support)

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
        if _include(method_label, method_label) and _compatible(quantifier_name):
            yield method_label, build_aggregative_quantifier(
                quantifier_name,
                train_size=train_size,
                random_state=random_state,
                min_class_support=min_class_support,
            ), None

    if _include('FSPL', 'FSPL'):
        for target_metric in optimization_metrics:
            fspl_cfg = get_best_tuned_config(dataset_name, 'FSPL', n_shots, optimization_metric=target_metric) or {}
            fspl_quant_name, _ = build_fspl_quantifier(
                fspl_cfg.get('quantifier', 'CC'),
                train_size=train_size,
            )
            model, _ = build_few_shot_model(
                'FSPL',
                cfg={**fspl_cfg, 'quantifier': fspl_quant_name},
                train_size=train_size,
                random_state=random_state,
            )
            yield fspl_method_name(fspl_cfg, fspl_quant_name), model, target_metric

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
            yield fsgmm_method_name, build_few_shot_model('FSGMM', cfg=fsgmm_cfg, random_state=random_state), target_metric

    if _include('FSGPEM', 'FSGPEM'):
        for target_metric in optimization_metrics:
            fsgpem_cfg = get_best_tuned_config(dataset_name, 'FSGPEM', n_shots, optimization_metric=target_metric) or {}
            yield 'FSGPEM', build_few_shot_model('FSGPEM', cfg=fsgpem_cfg, random_state=random_state), target_metric


def run_dataset_experiments(dataset_name, train, test, n_shots=10, few_shots_repeats=10, protocol_repeats=100, random_state=42, overwrite=False, method_filter=None, optimization_metric='both', results_dir='./results'):
    if n_shots==-1:
        few_shots_repeats = 1
        n_shots_name = 'full'
    else:
        n_shots_name = f'few-{n_shots}'

    os.makedirs(os.path.join(results_dir, dataset_name), exist_ok=True)

    for few_shots_counter in range(few_shots_repeats):
        seed = few_shot_seed(random_state, few_shots_counter, n_shots)

        if n_shots!=-1:
            exp_train = sample_few_shot(train, n_shots, seed)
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
            n_classes=exp_train.n_classes,
            min_class_support=int(exp_train.counts().min()),
            random_state=seed,
        ):
            result_filename = _result_filename(
                dataset_name,
                n_shots_name,
                method_name,
                few_shots_counter,
                optimization_metric=run_optimization_metric,
                results_dir=results_dir,
            )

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

            np.random.seed(seed)
            start_time = time.time()

            try:
                model.fit(*exp_train.Xy)
            except Exception as e:
                with open(os.path.join(results_dir, 'failed_experiments.txt'),mode='+at',encoding='utf-8') as output_file:
                    print(
                        f'{dataset_name}, {method_name}, {n_shots}, opt_metric={run_optimization_metric or "shared"}, '
                        f'sample{few_shots_counter}, "{str(e).replace('"','\"')}"',
                        file=output_file,
                    )
                continue
            train_time = time.time()
            protocol = evaluation_protocol(test, repeats=protocol_repeats, random_state=seed)
            true_prev, estim_prev = qp.evaluation.prediction(model, protocol, aggr_speedup=False)

            end_time = time.time()
            predict_time = end_time - train_time
            train_time = train_time - start_time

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


def build_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        '--method',
        type=str,
        default='',
        help='Run only one method (e.g., FSPL, FSMM, FSNN, FSGMM, FSGPEM, CC_LR, ACC_LR, PCC_LR, PACC_LR, EMQ_LR, DyS_LR, KDEyML_LR).',
    )
    parser.add_argument(
        '--dataset',
        type=str,
        default='',
        help='Run only one dataset (e.g., uci_spambase, uci_multiclass_letter).',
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
    return parser


def run_experiments(dataset_loaders, args, results_dir):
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

    os.makedirs(results_dir,exist_ok=True)
    try:
        os.remove(os.path.join(results_dir, 'failed_experiments.txt'))
    except FileNotFoundError:
        pass

    few_shots_repeats = 10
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

    for dataset_name, (train, test) in iter_datasets(dataset_loaders, args.dataset.strip()):
        for n_shots in N_SHOTS_VALUES:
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
                results_dir,
            )


if __name__=='__main__':
    parser = build_parser(
        'Run the main few-shot quantification experiments on the 27 binary and 20 multiclass UCI datasets.'
    )
    args = parser.parse_args()
    run_experiments(benchmark_dataset_loaders(), args, './results')
