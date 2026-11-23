from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from experiment_utils import dataset_group, iter_datasets, benchmark_dataset_loaders
from method_registry import OPTIMIZED_METHODS
from optimization import load_ranking_rows, rank_configurations, selected_configurations

DEFAULT_ACTUAL_RANKINGS_DIR = Path("results/actual_dataset_tuning_rankings")
DEFAULT_REFERENCE_RANKINGS_DIR = Path("results/tuning_rankings")
DEFAULT_OUTPUT_DIR = Path("tables")
SHOTS = [1, 2, 3, 5, 10, 100]
METRICS = [("mrae", "MRAE"), ("mae", "MAE")]
GROUPS = [("uci_binary", "Binary"), ("uci_multiclass", "Multiclass")]
DEFAULT_CONFIG_ID = 1


def improvement_rows(actual_rows, selected):
    """
    For each evaluation dataset, method, few-shot size, and measure: M is the error of the configuration
    selected by the optimization procedure, M_best the error of the best configuration, M_avg the average
    error of all the explored configurations, and I = (M - M_avg) / (M_best - M_avg).
    M_def is the error of the default configuration.
    """
    errors = defaultdict(dict)
    for row in actual_rows:
        errors[(row["dataset"], row["method"], row["n_shots"], row["metric"])][row["config_id"]] = row[f"{row['metric']}_mean"]

    rows = []
    for (dataset, method, n_shots, metric), by_config in sorted(errors.items()):
        group = dataset_group(dataset)
        chosen = selected.get((metric, group, method, n_shots))
        if chosen is None or chosen["config_id"] not in by_config:
            print(f"[WARN] no selected configuration for {dataset} {method} few-{n_shots} {metric}")
            continue
        values = np.asarray(list(by_config.values()))
        m = by_config[chosen["config_id"]]
        best, avg = float(values.min()), float(values.mean())
        default = by_config.get(DEFAULT_CONFIG_ID, np.nan)
        rows.append({
            "dataset": dataset,
            "group": group,
            "method": method,
            "n_shots": n_shots,
            "metric": metric,
            "configurations": len(values),
            "selected_config_id": chosen["config_id"],
            "M": m,
            "M_best": best,
            "M_avg": avg,
            "I": (m - avg) / (best - avg) if best != avg else np.nan,
            "best_selected": m == best,
            "M_def": default,
            "default_ok": bool(m <= default or np.isclose(m, default, rtol=1e-9, atol=0)),
        })
    return rows


def signed(value):
    """Full value in \\num{} (rounded by siunitx), with a phantom minus sign to align non-negative values."""
    sign = "-" if round(value, 2) < 0 else r"\phantom{-}"
    return rf"${sign}\num{{{abs(value):.6f}}}$"


def mean_of(rows, key, **conditions):
    values = [r[key] for r in rows if all(r[k] == v for k, v in conditions.items())]
    return float(np.nanmean(values))


def improvement_table(rows, output_dir):
    """Average improvement I across datasets (tab:opt_eff)."""
    lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Effectiveness of the optimization procedure for MRAE and MAE on the UCI datasets (excluding those "
        r"used for the optimization of parameters). Cells report the average of the improvement \(I\) across datasets. "
        r"Higher is better.}",
        r"\label{tab:opt_eff}",
        r"\setlength{\tabcolsep}{0pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llccccccc}",
        r"\toprule",
        r"Datasets & Method & $n=1$ & $2$ & $3$ & $5$ & $10$ & $100$ & Avg. \\",
    ]
    for metric, label in METRICS:
        lines += [r"\midrule", rf"\multicolumn{{9}}{{c}}{{{label}}}\\"]
        for group, glabel in GROUPS:
            group_rows = [r for r in rows if r["metric"] == metric and r["group"] == group]
            if not group_rows:
                continue
            count = len({r["dataset"] for r in group_rows})
            lines.append(r"\midrule")
            title = rf"\multirow{{{len(OPTIMIZED_METHODS) + 1}}}{{*}}{{{glabel} ({count})}}"
            for i, method in enumerate(OPTIMIZED_METHODS):
                cells = [signed(mean_of(group_rows, "I", method=method, n_shots=n)) for n in SHOTS]
                cells.append(signed(mean_of(group_rows, "I", method=method)))
                lines.append((title if i == 0 else "") + f" & {method} & " + " & ".join(cells) + r" \\")
            cells = [signed(mean_of(group_rows, "I", n_shots=n)) for n in SHOTS] + [signed(mean_of(group_rows, "I"))]
            lines.append(r" & Avg. & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular*}", r"\end{table}", ""]
    path = output_dir / "optimization_effectiveness.tex"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {path}")


def percentage_table(values, caption, label, path):
    """values[(method, metric, group)] in [0, 1]; the best value of each column is in bold."""
    columns = [(metric, group) for group, _ in GROUPS for metric in ("mae", "mrae")]
    lines = [
        r"\begin{table}[!t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Binary} & \multicolumn{2}{c}{Multiclass} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Method & MAE & MRAE & MAE & MRAE \\",
        r"\midrule",
    ]
    for method in OPTIMIZED_METHODS + ["All"]:
        if method == "All":
            lines.append(r"\midrule")
        cells = []
        for metric, group in columns:
            cell = f"{100 * values[(method, metric, group)]:.1f}"
            best = max(f"{100 * values[(m, metric, group)]:.1f}" for m in OPTIMIZED_METHODS)
            cell_text = cell + r"\%"
            if method != "All" and float(cell) == float(best):
                cell_text = rf"\textbf{{{cell_text}}}"
            cells.append(cell_text)
        lines.append(f"{method} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {path}")


def default_table(rows, output_dir):
    """Percentage of cases in which the selected configuration is better than, or equal to, the default one."""
    values = {}
    for group, _ in GROUPS:
        for metric, _ in METRICS:
            x = [r for r in rows if r["group"] == group and r["metric"] == metric]
            for method in OPTIMIZED_METHODS:
                values[(method, metric, group)] = np.mean([r["default_ok"] for r in x if r["method"] == method])
            values[("All", metric, group)] = np.mean([r["default_ok"] for r in x])
    percentage_table(
        values,
        "Percentage of cases (across all datasets and few-shot sizes) in which the configuration selected by the "
        "optimization procedure performs better than, or equal to, the default configuration on the test UCI datasets.",
        "tab:opt_default",
        output_dir / "optimization_default.tex",
    )


def stability_table(reference_rows, output_dir):
    """
    The optimization procedure is repeated removing one of the three optimization datasets at a time: percentage
    of cases (six few-shot sizes, three removed datasets) in which the same configuration is selected.
    """
    by_case = defaultdict(list)
    for row in reference_rows:
        by_case[(dataset_group(row["dataset"]), row["method"], row["n_shots"])].append(row)

    matches = defaultdict(list)
    for (group, method, n_shots), rows in by_case.items():
        if group == "text":
            continue
        datasets = sorted({r["dataset"] for r in rows})
        for metric, _ in METRICS:
            selected = rank_configurations(rows, metric, datasets)[0][0]
            for removed in datasets:
                remaining = [d for d in datasets if d != removed]
                selected_without = rank_configurations(rows, metric, remaining)[0][0]
                matches[(method, metric, group)].append(selected_without == selected)
                matches[("All", metric, group)].append(selected_without == selected)

    values = {key: float(np.mean(v)) for key, v in matches.items()}
    count = len(SHOTS) * 3
    percentage_table(
        values,
        f"Percentage of cases, out of {count}, in which the optimization procedure selects the same configuration "
        "after removing one of the three optimization datasets. Higher values indicate a more stable selection.",
        "tab:optimization_stability",
        output_dir / "optimization_stability.tex",
    )


def print_summary(rows):
    for metric, label in METRICS:
        x = [r for r in rows if r["metric"] == metric]
        print(
            f"{label}: average I {np.nanmean([r['I'] for r in x]):.3f}; "
            f"best configuration selected {sum(r['best_selected'] for r in x)}/{len(x)} "
            f"({100 * np.mean([r['best_selected'] for r in x]):.1f}%); "
            f"I>0 {sum(r['I'] > 0 for r in x)}/{len(x)} ({100 * np.mean([r['I'] > 0 for r in x]):.1f}%); "
            f"better than or equal to the default {sum(r['default_ok'] for r in x)}/{len(x)} "
            f"({100 * np.mean([r['default_ok'] for r in x]):.1f}%)"
        )
    print("Sensitivity to the parameters, (M_avg - M_best) / M_avg averaged across datasets and few-shot sizes:")
    for method in OPTIMIZED_METHODS:
        cells = []
        for group, glabel in GROUPS:
            for metric, label in METRICS:
                x = [(r["M_avg"] - r["M_best"]) / r["M_avg"] for r in rows
                     if r["method"] == method and r["group"] == group and r["metric"] == metric]
                cells.append(f"{glabel} {label} {np.mean(x):.3f}")
        print(f"  {method}: " + ", ".join(cells))


def print_fspl_correlation(rows):
    """Spearman correlation between the improvement I of FSPL, averaged across few-shot sizes, and
    the size of the training set or the ratio between training examples and features."""
    descriptors = {}
    for dataset, (train, _) in iter_datasets(benchmark_dataset_loaders()):
        descriptors[dataset] = (len(train), len(train) / train.X.shape[1])
    print("FSPL: Spearman correlation between I (average across few-shot sizes) and the training set size, "
          "or the ratio between the number of training examples and the number of features:")
    for group, glabel in GROUPS:
        for metric, label in METRICS:
            by_dataset = defaultdict(list)
            for r in rows:
                if r["method"] == "FSPL" and r["group"] == group and r["metric"] == metric:
                    by_dataset[r["dataset"]].append(r["I"])
            datasets = sorted(by_dataset)
            improvement = [np.nanmean(by_dataset[d]) for d in datasets]
            rho_size = spearmanr(improvement, [descriptors[d][0] for d in datasets])[0]
            rho_ratio = spearmanr(improvement, [descriptors[d][1] for d in datasets])[0]
            print(f"  {glabel} {label}: training size rho={rho_size:.3f}, examples/features rho={rho_ratio:.3f}")


def save_csv(rows, path):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Validate the optimization procedure: improvement I of the selected configurations with respect to the "
            "best and the average of all the configurations on the UCI evaluation datasets, comparison with the default "
            "configurations, stability of the selection, and sensitivity of the methods to their parameters."
        )
    )
    parser.add_argument("--actual-rankings-dir", type=Path, default=DEFAULT_ACTUAL_RANKINGS_DIR)
    parser.add_argument("--reference-rankings-dir", type=Path, default=DEFAULT_REFERENCE_RANKINGS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--fspl-correlation",
        action="store_true",
        help="Also compute the correlation between the improvement of FSPL and the properties of the datasets (loads all the datasets).",
    )
    args = parser.parse_args()

    reference_rows = load_ranking_rows(args.reference_rankings_dir)
    actual_rows = load_ranking_rows(args.actual_rankings_dir)
    if not reference_rows or not actual_rows:
        raise ValueError("Ranking files not found: run optimization.py and optimization_actual_datasets.py first.")

    rows = improvement_rows(actual_rows, selected_configurations(reference_rows))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(rows, args.output_dir / "optimization_improvement.csv")
    improvement_table(rows, args.output_dir)
    default_table(rows, args.output_dir)
    stability_table(reference_rows, args.output_dir)
    print_summary(rows)
    if args.fspl_correlation:
        print_fspl_correlation(rows)


if __name__ == "__main__":
    main()
