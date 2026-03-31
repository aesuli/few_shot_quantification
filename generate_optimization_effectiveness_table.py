from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from few_shot_experiments import dataset_main_type, tuning_dataset_main_type


DEFAULT_ACTUAL_RANKINGS_DIR = Path("results/actual_dataset_tuning_rankings")
DEFAULT_REFERENCE_RANKINGS_DIR = Path("results/tuning_rankings")
DEFAULT_OUTPUT = Path("tables/latex/optimization_effectiveness.tex")

SHOTS = [1, 2, 3, 5, 10, 100]
METHODS = ["FSMM", "FSPL", "FSGMM", "FSGPEM"]
METRICS = ("mrae", "mae")


def _load_rows(rankings_dir: Path):
    rows = []
    for csv_path in sorted(rankings_dir.glob("*_ranking_by_*.csv")):
        with csv_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                row["rank"] = int(row["rank"])
                row["n_shots"] = int(row["n_shots"])
                row["config_id"] = int(row["config_id"])
                row["mae_mean"] = float(row["mae_mean"])
                row["mrae_mean"] = float(row["mrae_mean"])
                row["config"] = json.loads(row["config"])
                rows.append(row)

    if not rows:
        raise ValueError(f"No ranking CSV files found in {rankings_dir}")
    return rows


def _dataset_label(dataset: str):
    labels = {
        "review_kindle": "Review Kindle",
        "review_imdb": "Review IMDb",
        "twitter_semeval16": "Twitter SemEval16",
        "uci_pageblocks.5": "UCI Pageblocks.5",
        "uci_spambase": "UCI Spambase",
        "uci_wine-q-white": "UCI Wine-q-white",
        "review_hp": "Review HP",
        "uci_ctg.1": "UCI CTG.1",
    }
    return labels.get(dataset, dataset.replace("_", " ").title())


def _dataset_sort_key(dataset: str):
    main_type = dataset_main_type(dataset)
    return (0 if main_type == "review" else 1, _dataset_label(dataset))


def _build_reference_index(rows):
    best_by_key = {}
    available_shots = defaultdict(set)

    for row in rows:
        metric = str(row.get("metric", "mrae")).lower()
        method = row.get("method")
        n_shots = row.get("n_shots")
        config = row.get("config")
        rank = row.get("rank", float("inf"))
        tuning_dataset = str(row.get("dataset", ""))
        main_type = tuning_dataset_main_type(tuning_dataset)

        if metric not in METRICS:
            continue
        if method not in METHODS:
            continue
        if n_shots not in SHOTS:
            continue
        if not isinstance(config, dict):
            continue

        key = (metric, main_type, method, int(n_shots))
        previous = best_by_key.get(key)
        if previous is None or rank < previous["rank"]:
            best_by_key[key] = {"rank": rank, "config": config}

        available_shots[(metric, main_type, method)].add(int(n_shots))

    return {
        "best_by_key": best_by_key,
        "available_shots": available_shots,
    }


def _select_reference_config(reference_index, dataset: str, method: str, n_shots: int, metric: str):
    main_type = dataset_main_type(dataset)
    if main_type is None:
        return None

    shot_key = (metric, main_type, method)
    shots = sorted(reference_index["available_shots"].get(shot_key, []))
    if not shots:
        return None

    target = int(n_shots)
    closest_shot = min(shots, key=lambda shot: (abs(shot - target), shot))
    selected = reference_index["best_by_key"].get((metric, main_type, method, closest_shot))
    if selected is None:
        return None
    return selected["config"]


def _group_actual_rows(rows):
    grouped = defaultdict(list)

    for row in rows:
        dataset = row.get("dataset")
        method = row.get("method")
        metric = str(row.get("metric", "")).lower()
        n_shots = row.get("n_shots")
        config = row.get("config")

        if not isinstance(dataset, str):
            continue
        if method not in METHODS:
            continue
        if metric not in METRICS:
            continue
        if n_shots not in SHOTS:
            continue
        if not isinstance(config, dict):
            continue

        grouped[(dataset, method, int(n_shots), metric)].append(row)

    return grouped


def _mean(values):
    return sum(values) / len(values)


def _mean_or_none(values):
    usable = [value for value in values if value is not None]
    if not usable:
        return None
    return _mean(usable)


def _compute_effectiveness(actual_groups, reference_index):
    datasets = sorted({dataset for dataset, _, _, _ in actual_groups}, key=_dataset_sort_key)
    if not datasets:
        raise ValueError("No usable actual-dataset tuning rows found in the provided rankings file.")
    scores = {metric: {} for metric in METRICS}
    warnings = []

    for metric in METRICS:
        value_key = f"{metric}_mean"
        for method in METHODS:
            for dataset in datasets:
                for shot in SHOTS:
                    rows = actual_groups.get((dataset, method, shot, metric), [])
                    if not rows:
                        warnings.append(
                            f"Missing actual-dataset tuning rows for dataset={dataset}, "
                            f"method={method}, n_shots={shot}, metric={metric}"
                        )
                        scores[metric][(method, dataset, shot)] = None
                        continue

                    values = [float(row[value_key]) for row in rows]
                    avg_value = _mean(values)
                    best_value = min(values)

                    reference_config = _select_reference_config(
                        reference_index,
                        dataset=dataset,
                        method=method,
                        n_shots=shot,
                        metric=metric,
                    )
                    if reference_config is None:
                        warnings.append(
                            f"Could not resolve transferred config for dataset={dataset}, "
                            f"method={method}, n_shots={shot}, metric={metric}"
                        )
                        scores[metric][(method, dataset, shot)] = None
                        continue

                    opt_row = next((row for row in rows if row.get("config") == reference_config), None)
                    if opt_row is None:
                        warnings.append(
                            f"Transferred config not found among actual tuning rows for dataset={dataset}, "
                            f"method={method}, n_shots={shot}, metric={metric}, config={reference_config}"
                        )
                        scores[metric][(method, dataset, shot)] = None
                        continue

                    opt_value = float(opt_row[value_key])
                    denominator = best_value - avg_value
                    if abs(denominator) < 1e-12:
                        score = None
                    else:
                        score = (opt_value - avg_value) / denominator

                    scores[metric][(method, dataset, shot)] = score

    return scores, datasets, warnings


def _format_score(value):
    if value is None:
        return "N/A"
    formatted = f"{value:.2f}"
    if value >= 0:
        formatted = f"\\phantom{{-}}{formatted}"
    return f"${formatted}$"

def _build_metric_block(scores, datasets, metric):
    metric_title = metric.upper()
    lines = []
    lines.append("\\begin{tabular}{llccccccc}")
    lines.append("\\toprule")
    lines.append(
        f"\\multicolumn{{9}}{{c}}{{\\textbf{{Optimization effectiveness for {metric_title}}}}} \\\\"
    )
    lines.append("\\cmidrule(lr){1-9}")
    lines.append(
        "\\textbf{Method} & \\textbf{Dataset} & $n=1$ & $2$ & $3$ & $5$ & $10$ & $100$ & \\textbf{Avg.} \\\\"
    )
    lines.append("\\midrule")

    row_values = []
    for method_idx, method in enumerate(METHODS):
        for dataset_idx, dataset in enumerate(datasets):
            method_col = ""
            if dataset_idx == 0:
                method_col = f"\\multirow{{{len(datasets)}}}{{*}}{{\\textbf{{{method}}}}}"

            numeric_values = [scores[metric][(method, dataset, shot)] for shot in SHOTS]
            row_avg = _mean_or_none(numeric_values)
            row_values.append(numeric_values)
            values = " & ".join(_format_score(value) for value in numeric_values + [row_avg])
            lines.append(
                f"{method_col} & \\textbf{{{_dataset_label(dataset)}}} & {values} \\\\"
            )

        if method_idx < len(METHODS) - 1:
            lines.append("\\midrule")

    column_averages = []
    for shot_idx in range(len(SHOTS)):
        column_averages.append(_mean_or_none([values[shot_idx] for values in row_values]))
    overall_average = _mean_or_none(column_averages)

    lines.append("\\midrule")
    avg_cells = " & ".join(_format_score(value) for value in column_averages + [overall_average])
    lines.append(f"\\multicolumn{{2}}{{l}}{{\\textbf{{Avg.}}}} & {avg_cells} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    return lines


def build_table_tex(scores, datasets):
    lines = []
    lines.append("\\begin{table}[ht]")
    lines.append("\\centering")
    lines.extend(_build_metric_block(scores, datasets, "mrae"))
    lines.append("\\vspace{0.75em}")
    lines.extend(_build_metric_block(scores, datasets, "mae"))
    lines.append(
        "\\caption{Effectiveness of the transferred optimization on the non-reference datasets. "
        "For each dataset, method, label budget, and target metric, effectiveness is computed as "
        "$\\left(E_{\\mathrm{opt}}-E_{\\mathrm{avg}}\\right) / "
        "\\left(E_{\\mathrm{best}}-E_{\\mathrm{avg}}\\right)$, where $E_{\\mathrm{avg}}$ is the "
        "average across all tested configurations on that dataset, $E_{\\mathrm{best}}$ is the "
        "dataset-specific optimum, and $E_{\\mathrm{opt}}$ is the configuration selected by the "
        "reference-dataset optimization procedure. Higher is better. Cells with \\texttt{--} "
        "indicate that all tested configurations achieved the same score.}"
    )
    lines.append("\\label{tab:optimization-effectiveness}")
    lines.append("\\end{table}")
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Generate a LaTeX table for optimization effectiveness from ranking CSV files."
    )
    parser.add_argument("--actual-rankings-dir", type=Path, default=DEFAULT_ACTUAL_RANKINGS_DIR)
    parser.add_argument("--reference-rankings-dir", type=Path, default=DEFAULT_REFERENCE_RANKINGS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    actual_rows = _load_rows(args.actual_rankings_dir)
    reference_rows = _load_rows(args.reference_rankings_dir)

    actual_groups = _group_actual_rows(actual_rows)
    reference_index = _build_reference_index(reference_rows)
    scores, datasets, warnings = _compute_effectiveness(actual_groups, reference_index)
    table_tex = build_table_tex(scores, datasets)

    for warning in warnings:
        print(f"[WARN] {warning}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(table_tex, encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
