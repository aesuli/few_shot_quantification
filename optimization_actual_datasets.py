import argparse
import json
import os

import quapy as qp

from experiment_utils import iter_benchmark_datasets
from method_registry import OPTIMIZATION_REFERENCE_DATASETS
from optimization import (
    evaluate_config,
    fsgmm_grid,
    fsgpem_grid,
    fsmm_grid,
    fspl_grid,
    parse_float_list,
    parse_int_list,
    save_csv,
    save_failure_log,
    save_markdown,
    sort_rows_by_metric,
)


def get_actual_optimization_datasets():
    return {
        dataset_name: train_test
        for dataset_name, train_test in iter_benchmark_datasets()
        if dataset_name not in OPTIMIZATION_REFERENCE_DATASETS
    }


def ranking_output_paths(output_dir, dataset_key, method_name, n_shots):
    paths = []
    for metric in ("mae", "mrae"):
        base = f"{dataset_key}_{method_name.lower()}_few-{n_shots}_ranking_by_{metric}"
        paths.append(os.path.join(output_dir, base + ".csv"))
        paths.append(os.path.join(output_dir, base + ".md"))
    return paths


def ranking_outputs_exist(output_dir, dataset_key, method_name, n_shots):
    return all(os.path.exists(path) for path in ranking_output_paths(output_dir, dataset_key, method_name, n_shots))


def ranking_row_key(row):
    return (
        row.get("dataset"),
        row.get("method"),
        int(row.get("n_shots", -1)),
        int(row.get("config_id", -1)),
        row.get("metric"),
    )


def failure_row_key(row):
    return (
        row.get("dataset"),
        row.get("method"),
        int(row.get("n_shots", -1)),
        int(row.get("config_id", -1)),
        int(row.get("repeat", -1)),
        int(row.get("run_seed", -1)),
        row.get("error_type"),
        row.get("error_message"),
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Tune FSMM, FSGMM, FSGPEM, and FSPL on the benchmark datasets excluded "
            "from the reference optimization, and rank tested configs by MAE and MRAE "
            "for each few-shot value."
        )
    )
    parser.add_argument(
        "--method",
        type=str,
        default="",
        help="Run only one method: FSNN, FSMM, FSGMM, FSGPEM, or FSPL",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="",
        help="Run only one dataset key from the actual optimization datasets.",
    )
    parser.add_argument("--n-shots", type=str, default="1,2,3,5,10,100")
    parser.add_argument("--few-shot-repeats", type=int, default=4)
    parser.add_argument("--protocol-repeats", type=int, default=20)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--n-jobs", type=int, default=50)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./results/actual_dataset_tuning_rankings",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Force rerun and overwrite ranking outputs even when per-ranking files already exist.",
    )

    parser.add_argument("--fsmm-shrinkages", type=str, default="0.0,0.1,0.2")
    parser.add_argument("--fsgmm-components", type=str, default="2,4,8,16,32,64,128")

    parser.add_argument("--fsgpem-mean-shrinkages", type=str, default="0.0,0.1,0.2")
    parser.add_argument("--fsgpem-var-shrinks", type=str, default="0.0,0.1,0.2")
    parser.add_argument("--fsgpem-alphas", type=str, default="1.0,1.2")

    parser.add_argument("--fspl-samplings", type=str, default="MC,CS,RS")
    parser.add_argument("--fspl-n-pseudo-labels", type=str, default="10,20,50,100")
    parser.add_argument("--fspl-quantifiers", type=str, default="CC,ACC,PCC,PACC,EMQ")

    args = parser.parse_args()

    qp.environ["SAMPLE_SIZE"] = args.sample_size
    qp.environ["N_JOBS"] = args.n_jobs

    n_shots_values = parse_int_list(args.n_shots)

    fsmm_cfgs = fsmm_grid(parse_float_list(args.fsmm_shrinkages))
    fsgmm_cfgs = fsgmm_grid(parse_int_list(args.fsgmm_components))
    fsgpem_cfgs = fsgpem_grid(
        parse_float_list(args.fsgpem_mean_shrinkages),
        parse_float_list(args.fsgpem_var_shrinks),
        parse_float_list(args.fsgpem_alphas),
    )
    fspl_cfgs = fspl_grid(
        [x.strip() for x in args.fspl_samplings.split(",") if x.strip()],
        parse_int_list(args.fspl_n_pseudo_labels),
        [x.strip() for x in args.fspl_quantifiers.split(",") if x.strip()],
    )

    datasets = get_actual_optimization_datasets()
    requested_dataset = args.dataset.strip() if args.dataset else ""
    if requested_dataset:
        if requested_dataset not in datasets:
            raise ValueError(
                f"Unknown dataset '{args.dataset}'. Expected one of: {', '.join(sorted(datasets.keys()))}."
            )
        datasets = {requested_dataset: datasets[requested_dataset]}
        print(f"[INFO] Running only dataset: {requested_dataset}")
    else:
        print(
            "[INFO] Tuning on benchmark datasets excluding reference datasets: "
            f"{', '.join(sorted(datasets))}"
        )

    methods_all = {
        "FSMM": fsmm_cfgs,
        "FSGMM": fsgmm_cfgs,
        "FSGPEM": fsgpem_cfgs,
        "FSPL": fspl_cfgs,
    }

    requested_method = args.method.strip().upper() if args.method else ""
    if requested_method:
        if requested_method not in methods_all:
            raise ValueError(
                f"Unknown method '{args.method}'. Expected one of: {', '.join(methods_all.keys())}."
            )
        methods = {requested_method: methods_all[requested_method]}
        print(f"[INFO] Running only method: {requested_method}")
    else:
        methods = methods_all

    all_rows = []
    all_failures = []

    for dataset_key, (train, test) in datasets.items():
        print(f"\n=== Dataset: {dataset_key} | n_shots={n_shots_values} ===")

        for method_name, cfgs in methods.items():
            print(f"\n--- Method: {method_name} | configs={len(cfgs)} ---")
            rows_by_shot = {n_shots: [] for n_shots in n_shots_values}
            n_shots_to_run = []

            for n_shots in n_shots_values:
                if args.overwrite or not ranking_outputs_exist(args.output_dir, dataset_key, method_name, n_shots):
                    n_shots_to_run.append(n_shots)
                else:
                    print(
                        f"[INFO] Skipping {dataset_key}/{method_name}/few-{n_shots}: "
                        "per-ranking output files already exist. Use --overwrite to force rerun."
                    )

            if not n_shots_to_run:
                print(f"[INFO] Nothing to run for {dataset_key}/{method_name}; all ranking outputs exist.")
                continue

            for config_id, cfg in enumerate(cfgs, 1):
                print(f"Evaluating {method_name} cfg {config_id}/{len(cfgs)}: {cfg}")
                for n_shots in n_shots_to_run:
                    print(f"{n_shots} ", end="")
                    stats = evaluate_config(
                        method_name=method_name,
                        cfg=cfg,
                        train=train,
                        test=test,
                        n_shots=n_shots,
                        few_shot_repeats=args.few_shot_repeats,
                        protocol_repeats=args.protocol_repeats,
                        random_state=args.random_state,
                    )
                    failure_records = stats.pop("failures")
                    row = {
                        "dataset": dataset_key,
                        "method": method_name,
                        "n_shots": int(n_shots),
                        "config_id": config_id,
                        "config": cfg,
                        **stats,
                    }
                    rows_by_shot[n_shots].append(row)
                    for failure in failure_records:
                        all_failures.append(
                            {
                                "dataset": dataset_key,
                                "method": method_name,
                                "n_shots": int(n_shots),
                                "config_id": config_id,
                                "config": cfg,
                                **failure,
                            }
                        )
                print()

            for n_shots in n_shots_to_run:
                rows_to_rank = [
                    r
                    for r in rows_by_shot[n_shots]
                    if (
                        r["run_failures"] == 0
                        and r["valid_metric_count_mae"] > 0
                        and r["valid_metric_count_mrae"] > 0
                    )
                ]
                excluded = len(rows_by_shot[n_shots]) - len(rows_to_rank)
                if excluded > 0:
                    print(
                        f"[INFO] Excluding {excluded} failed/invalid evaluations from ranking "
                        f"({dataset_key}/{method_name}/few-{n_shots})."
                    )

                for metric in ("mae", "mrae"):
                    rows = []
                    for row in sort_rows_by_metric([dict(r) for r in rows_to_rank], metric):
                        row["metric"] = metric
                        rows.append(row)
                    all_rows.extend(rows)

                    base = f"{dataset_key}_{method_name.lower()}_few-{n_shots}_ranking_by_{metric}"
                    csv_path = os.path.join(args.output_dir, base + ".csv")
                    md_path = os.path.join(args.output_dir, base + ".md")
                    save_csv(csv_path, rows)
                    save_markdown(
                        md_path,
                        rows,
                        title=f"{dataset_key} - {method_name} (few-{n_shots}) ranking by {metric.upper()}",
                    )

                    print(f"Saved ranking: {csv_path}")
                    print(f"Saved ranking: {md_path}")
                    if rows:
                        best = rows[0]
                        print(
                            f"Best config ({dataset_key}/{method_name}/few-{n_shots}/{metric.upper()}): "
                            f"rank#1, {metric.upper()}={best[f'{metric}_mean']:.6f}, cfg={best['config']}"
                        )

    summary_json = os.path.join(args.output_dir, "all_rankings.json")
    os.makedirs(args.output_dir, exist_ok=True)

    summary_rows = all_rows
    if os.path.exists(summary_json):
        try:
            with open(summary_json, "r", encoding="utf-8") as f:
                existing_rows = json.load(f)

            if isinstance(existing_rows, list):
                if requested_method:
                    kept_rows = [
                        r
                        for r in existing_rows
                        if not (isinstance(r, dict) and r.get("method") == requested_method)
                    ]
                    summary_rows = kept_rows + all_rows
                    print(
                        f"[INFO] Updated existing summary by replacing method {requested_method} rows "
                        f"({len(existing_rows)} -> {len(summary_rows)} rows)."
                    )
                else:
                    new_keys = {ranking_row_key(r) for r in all_rows if isinstance(r, dict)}
                    kept_rows = [
                        r
                        for r in existing_rows
                        if not (isinstance(r, dict) and ranking_row_key(r) in new_keys)
                    ]
                    summary_rows = kept_rows + all_rows
                    print(
                        f"[INFO] Merged existing summary with current run rows "
                        f"({len(existing_rows)} -> {len(summary_rows)} rows)."
                    )
            else:
                print(
                    f"[WARN] Existing summary at {summary_json} is not a list. "
                    "Overwriting with current run results."
                )
        except Exception as exc:
            print(
                f"[WARN] Could not load existing summary at {summary_json} ({exc}). "
                "Overwriting with current run results."
            )

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)
    print(f"\nSaved global summary: {summary_json}")

    failures_json = os.path.join(args.output_dir, "failed_experiments.json")
    merged_failures = all_failures
    if os.path.exists(failures_json):
        try:
            with open(failures_json, "r", encoding="utf-8") as f:
                existing_failures = json.load(f)

            if isinstance(existing_failures, list):
                if requested_method:
                    kept_failures = [
                        r
                        for r in existing_failures
                        if not (isinstance(r, dict) and r.get("method") == requested_method)
                    ]
                    merged_failures = kept_failures + all_failures
                else:
                    new_keys = {failure_row_key(r) for r in all_failures if isinstance(r, dict)}
                    kept_failures = [
                        r
                        for r in existing_failures
                        if not (isinstance(r, dict) and failure_row_key(r) in new_keys)
                    ]
                    merged_failures = kept_failures + all_failures
            else:
                print(
                    f"[WARN] Existing failures at {failures_json} is not a list. "
                    "Overwriting with current run failures."
                )
        except Exception as exc:
            print(
                f"[WARN] Could not load existing failures at {failures_json} ({exc}). "
                "Overwriting with current run failures."
            )

    save_failure_log(failures_json, merged_failures)
    print(f"Saved failure log: {failures_json}")


if __name__ == "__main__":
    main()
