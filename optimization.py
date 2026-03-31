import os
import csv
import json
import argparse
import itertools
import traceback
import numpy as np
import quapy as qp
import quapy.error as qerr

from quapy.protocol import APP
from experiment_utils import build_few_shot_model, get_tuning_datasets, sample_few_shot


def parse_int_list(s):
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def parse_float_list(s):
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def safe_mrae(true_prev, estim_prev):
    try:
        return float(qerr.mrae(true_prev.reshape(1, -1), estim_prev.reshape(1, -1)))
    except Exception:
        return np.nan


def safe_mae(true_prev, estim_prev):
    try:
        return float(qerr.mae(true_prev.reshape(1, -1), estim_prev.reshape(1, -1)))
    except Exception:
        return np.nan


def fsmm_grid(shrinkages):
    return [{"shrinkage": s} for s in shrinkages]


def fsgmm_grid(components):
    return [{"n_components": int(c)} for c in components]


def fsgpem_grid(mean_shrinkages, var_shrinks, alphas):
    return [
        {
            "mean_shrinkage": ms,
            "var_shrink": vs,
            "dirichlet_alpha": a,
        }
        for ms, vs, a in itertools.product(mean_shrinkages, var_shrinks, alphas)
    ]


def fspl_grid(samplings, n_pseudo_labels, quantifiers):
    return [
        {
            "sampling": s,
            "n_pseudo_labels": int(npl),
            "quantifier": q,
        }
        for s, npl, q in itertools.product(samplings, n_pseudo_labels, quantifiers)
    ]


def build_model(method_name, cfg, seed, n_shots):
    if method_name == "FSPL":
        model, _ = build_few_shot_model(
            method_name,
            cfg=cfg,
            train_size=int(n_shots),
            random_state=seed,
        )
        return model
    return build_few_shot_model(
        method_name,
        cfg=cfg,
        train_size=int(n_shots),
        random_state=seed,
    )


def evaluate_config(
    method_name,
    cfg,
    train,
    test,
    n_shots,
    few_shot_repeats,
    protocol_repeats,
    random_state,
):
    mae_values = []
    mrae_values = []
    run_failures = 0
    runs = 0
    failures = []

    for rep in range(few_shot_repeats):
        run_seed = random_state + 100000 * rep + 1000 * n_shots + 7
        runs += 1
        try:
            exp_train = sample_few_shot(train, n_shots, run_seed)
            np.random.seed(run_seed)
            model = build_model(method_name, cfg, run_seed, n_shots)
            model.fit(*exp_train.Xy)

            protocol = APP(
                test,
                repeats=protocol_repeats,
                random_state=run_seed
            )
            true_prev, estim_prev = qp.evaluation.prediction(model, protocol)

            for tp, ep in zip(true_prev, estim_prev):
                mae_values.append(safe_mae(np.asarray(tp), np.asarray(ep)))
                mrae_values.append(safe_mrae(np.asarray(tp), np.asarray(ep)))
        except Exception as exc:
            run_failures += 1
            failures.append(
                {
                    "repeat": int(rep),
                    "run_seed": int(run_seed),
                    "error_type": exc.__class__.__name__,
                    "error_message": str(exc),
                    "traceback": traceback.format_exc(),
                }
            )

    mae_values = np.asarray(mae_values, dtype=float)
    mrae_values = np.asarray(mrae_values, dtype=float)
    mae_valid_mask = ~np.isnan(mae_values)
    valid_mask = ~np.isnan(mrae_values)
    mae_valid_count = int(mae_valid_mask.sum())
    valid_count = int(valid_mask.sum())

    return {
        "mae_mean": float(np.nanmean(mae_values)) if mae_valid_count > 0 else np.nan,
        "mae_std": float(np.nanstd(mae_values)) if mae_valid_count > 0 else np.nan,
        "mrae_mean": float(np.nanmean(mrae_values)) if valid_count > 0 else np.nan,
        "mrae_std": float(np.nanstd(mrae_values)) if valid_count > 0 else np.nan,
        "valid_metric_count_mae": mae_valid_count,
        "valid_metric_count_mrae": valid_count,
        "metric_count": int(max(len(mae_values), len(mrae_values))),
        "run_failures": int(run_failures),
        "runs": int(runs),
        "failures": failures,
    }


def sort_rows_by_metric(rows, metric):
    metric_key = f"{metric}_mean"

    def key_fn(r):
        val = r[metric_key]
        return (np.inf if np.isnan(val) else val, r["config_id"])

    rows_sorted = sorted(rows, key=key_fn)
    for rank, row in enumerate(rows_sorted, 1):
        row["rank"] = rank
    return rows_sorted


def save_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        return
    fields = [
        "metric",
        "rank",
        "dataset",
        "method",
        "n_shots",
        "config_id",
        "mae_mean",
        "mae_std",
        "mrae_mean",
        "mrae_std",
        "valid_metric_count_mae",
        "valid_metric_count_mrae",
        "metric_count",
        "run_failures",
        "runs",
        "config",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            out = dict(r)
            out["config"] = json.dumps(r["config"], sort_keys=True)
            w.writerow(out)


def save_markdown(path, rows, title):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n")
        f.write("| Rank | Config ID | MAE Mean | MAE Std | MRAE Mean | MRAE Std | Valid MAE | Valid MRAE | Failures | Config |\n")
        f.write("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|\n")
        for r in rows:
            cfg_str = json.dumps(r["config"], sort_keys=True)
            f.write(
                f"| {r['rank']} | {r['config_id']} | {r['mae_mean']:.6f} | {r['mae_std']:.6f} | "
                f"{r['mrae_mean']:.6f} | {r['mrae_std']:.6f} | "
                f"{r['valid_metric_count_mae']}/{r['metric_count']} | "
                f"{r['valid_metric_count_mrae']}/{r['metric_count']} | "
                f"{r['run_failures']}/{r['runs']} | {cfg_str} |\n"
            )


def save_failure_log(path, failures):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(failures, f, indent=2)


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
        description="Tune FSMM, FSGMM, FSGPEM, and FSPL on hp and ctg.1 and rank tested configs by MAE and MRAE for each few-shot value."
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
        help="Run only one dataset key from the tuning datasets.",
    )
    parser.add_argument("--n-shots", type=str, default="1,2,3,5,10,100")
    parser.add_argument("--few-shot-repeats", type=int, default=4)
    parser.add_argument("--protocol-repeats", type=int, default=20)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--n-jobs", type=int, default=50)
    parser.add_argument("--output-dir", type=str, default="./results/tuning_rankings")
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
    fsgmm_cfgs = fsgmm_grid(
        parse_int_list(args.fsgmm_components),
    )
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

    datasets = get_tuning_datasets()
    requested_dataset = args.dataset.strip() if args.dataset else ""
    if requested_dataset:
        if requested_dataset not in datasets:
            raise ValueError(
                f"Unknown dataset '{args.dataset}'. Expected one of: {', '.join(sorted(datasets.keys()))}."
            )
        datasets = {requested_dataset: datasets[requested_dataset]}
        print(f"[INFO] Running only dataset: {requested_dataset}")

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
                    print(f'{n_shots} ',end='')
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
