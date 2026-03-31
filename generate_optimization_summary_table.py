from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


DEFAULT_RANKINGS_DIR = Path("results/tuning_rankings")
DEFAULT_OUTPUT = Path("tables/latex/optmization_summary.tex")
SHOTS = [1, 2, 3, 5, 10, 100]

METHOD_BLOCKS = ["FSMM", "FSPL", "FSGMM", "FSGPEM"]

PARAMETERS = {
    "FSMM": [
        ("$\\gamma$", "shrinkage", "float1"),
    ],
    "FSPL": [
        ("$s$", "sampling", "str"),
        ("$m$", "n_pseudo_labels", "int"),
        ("$q$", "quantifier", "str"),
    ],
    "FSGMM": [
        ("$K$", "n_components", "int"),
    ],
    "FSGPEM": [
        ("$\\mu$", "mean_shrinkage", "float1"),
        ("$\\alpha$", "dirichlet_alpha", "float1"),
        ("$\\nu$", "var_shrink", "float1"),
    ],
}


def _format_value(value, fmt):
    if fmt == "float1":
        return f"${float(value):.1f}$"
    if fmt == "int":
        return f"${int(value)}$"
    if fmt == "sci":
        numeric = float(value)
        if numeric == 0.0:
            return "$0$"
        exp = int(f"{numeric:.0e}".split("e")[1])
        return f"$10^{{{exp}}}$"
    return str(value)


def _dataset_sort_key(dataset):
    if dataset in {"hp", "kindle", "imdb"}:
        return (0, dataset)
    return (1, dataset)


def _dataset_label(dataset):
    if dataset in {"hp", "kindle", "imdb"}:
        return f"Review {dataset.upper()}"
    return f"UCI {dataset.upper()}"


def _load_rows(rankings_dir: Path):
    rows = []
    for csv_path in sorted(rankings_dir.glob("*_ranking_by_*.csv")):
        with csv_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                row["rank"] = int(row["rank"])
                row["n_shots"] = int(row["n_shots"])
                row["config_id"] = int(row["config_id"])
                row["config"] = json.loads(row["config"])
                rows.append(row)

    if not rows:
        raise ValueError(f"No ranking CSV files found in {rankings_dir}")
    return rows


def _load_best_configs(rows, metric):
    best = {}
    available_datasets = set()
    for row in rows:
        row_metric = str(row.get("metric", "mrae")).lower()
        method = row.get("method")
        dataset = row.get("dataset")
        n_shots = row.get("n_shots")
        rank = row.get("rank")
        config = row.get("config")

        if row_metric != metric:
            continue
        if method not in PARAMETERS:
            continue
        if not isinstance(dataset, str):
            continue
        if n_shots not in SHOTS:
            continue
        if rank != 1:
            continue
        if not isinstance(config, dict):
            continue

        available_datasets.add(dataset)
        best[(method, dataset, n_shots)] = config
    return best, sorted(available_datasets, key=_dataset_sort_key)


def _dataset_rows(method, dataset, best):
    params = PARAMETERS[method]
    rows = []
    for latex_name, key, fmt in params:
        values = []
        for shot in SHOTS:
            cfg = best.get((method, dataset, shot))
            if cfg is None or key not in cfg:
                raise ValueError(
                    f"Missing rank-1 config for method={method}, dataset={dataset}, n_shots={shot}, key={key}"
                )
            values.append(_format_value(cfg[key], fmt))
        rows.append((latex_name, values))
    return rows


def _resolve_datasets(datasets_by_metric):
    metrics = sorted(datasets_by_metric)
    dataset_sets = {metric: tuple(datasets_by_metric[metric]) for metric in metrics}
    first_metric = metrics[0]
    reference = dataset_sets[first_metric]

    for metric in metrics[1:]:
        if dataset_sets[metric] != reference:
            raise ValueError(
                f"Expected the same datasets for all metrics, found {datasets_by_metric}"
            )

    return list(reference)


def build_table_tex(best_by_metric, datasets):
    if len(datasets) != 2:
        raise ValueError(
            f"Expected exactly 2 datasets for this table format, found {len(datasets)}: {datasets}"
        )

    lines = []
    lines.append("\\begin{table}[ht]")
    lines.append("\\centering")
    lines.append("\\begin{tabular}{lllcccccccccccc}")
    lines.append("\\toprule")
    lines.append(
        "\\multirow{2}{*}{\\textbf{Method}} & \\multirow{2}{*}{\\textbf{Dataset}} & "
        "\\multirow{2}{*}{\\textbf{Param.}} & "
        "\\multicolumn{6}{c}{\\textbf{Best for MRAE}} & "
        "\\multicolumn{6}{c}{\\textbf{Best for MAE}} \\\\"
    )
    lines.append("\\cmidrule(lr){4-9} \\cmidrule(lr){10-15}")
    lines.append(
        "& & & $n=1$ & $2$ & $3$ & $5$ & $10$ & $100$ & "
        "$n=1$ & $2$ & $3$ & $5$ & $10$ & $100$ \\\\"
    )
    lines.append("\\midrule")

    for m_idx, method in enumerate(METHOD_BLOCKS):
        first_dataset, second_dataset = datasets
        first_rows_mrae = _dataset_rows(method, first_dataset, best_by_metric["mrae"])
        first_rows_mae = _dataset_rows(method, first_dataset, best_by_metric["mae"])
        second_rows_mrae = _dataset_rows(method, second_dataset, best_by_metric["mrae"])
        second_rows_mae = _dataset_rows(method, second_dataset, best_by_metric["mae"])

        total_rows = len(first_rows_mrae) + len(second_rows_mrae)
        first_label = _dataset_label(first_dataset)
        second_label = _dataset_label(second_dataset)

        for row_idx, ((param_latex, mrae_values), (_, mae_values)) in enumerate(zip(first_rows_mrae, first_rows_mae)):
            method_col = f"\\multirow{{{total_rows}}}{{*}}{{\\textbf{{{method}}}}}" if row_idx == 0 else ""
            dataset_col = f"\\multirow{{{len(first_rows_mrae)}}}{{*}}{{\\textbf{{{first_label}}}}}" if row_idx == 0 else ""
            values_str = " & ".join(mrae_values + mae_values)
            lines.append(f"{method_col} & {dataset_col} & {param_latex} & {values_str} \\\\")

        lines.append("\\cmidrule(lr){2-15}")

        for row_idx, ((param_latex, mrae_values), (_, mae_values)) in enumerate(zip(second_rows_mrae, second_rows_mae)):
            method_col = ""
            dataset_col = f"\\multirow{{{len(second_rows_mrae)}}}{{*}}{{\\textbf{{{second_label}}}}}" if row_idx == 0 else ""
            values_str = " & ".join(mrae_values + mae_values)
            lines.append(f"{method_col} & {dataset_col} & {param_latex} & {values_str} \\\\")

        if m_idx < len(METHOD_BLOCKS) - 1:
            lines.append("\\midrule")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append(
        "\\caption{Optimized parameters for the few-shot methods on the reference datasets. "
        "The left block reports configurations selected by MRAE, and the right block reports configurations selected by MAE.}"
    )
    lines.append("\\label{tab:optimization}")
    lines.append("\\end{table}")
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Generate LaTeX optimization summary table from ranking CSV files."
    )
    parser.add_argument("--rankings-dir", type=Path, default=DEFAULT_RANKINGS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    rows = _load_rows(args.rankings_dir)
    best_by_metric = {}
    datasets_by_metric = {}
    for metric in ("mrae", "mae"):
        best_by_metric[metric], datasets_by_metric[metric] = _load_best_configs(rows, metric=metric)

    datasets = _resolve_datasets(datasets_by_metric)
    table_tex = build_table_tex(best_by_metric, datasets)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(table_tex, encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
