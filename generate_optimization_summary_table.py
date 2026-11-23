from __future__ import annotations

import argparse
from pathlib import Path

from method_registry import OPTIMIZED_METHODS
from optimization import load_ranking_rows, selected_configurations

DEFAULT_RANKINGS_DIR = Path("results/tuning_rankings")
DEFAULT_OUTPUT = Path("tables/optimization_summary.tex")
SHOTS = [1, 2, 3, 5, 10, 100]
GROUPS = [("uci_binary", "Binary"), ("uci_multiclass", "Multiclass"), ("text", "Text")]
PARAMETERS = {
    "FSMM": [
        ("$\\gamma$", "shrinkage", "float1"),
    ],
    "FSPL": [
        ("variant", None, "fspl"),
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


def _format_value(cfg, key, fmt):
    if fmt == "fspl":
        if cfg["sampling"] == "CT":
            cap = cfg.get("max_pseudo_labels_per_class")
            return f"CT-{cfg['confidence_threshold']}" + ("" if cap is None else f"-{cap}")
        return f"{cfg['sampling']}-{cfg['n_pseudo_labels']}\\_{cfg['quantifier']}"
    if fmt == "float1":
        return f"${float(cfg[key]):.1f}$"
    if fmt == "int":
        return f"${int(cfg[key])}$"
    return str(cfg[key])


def build_table_tex(selected):
    groups = [(group, label) for group, label in GROUPS if any(k[1] == group for k in selected)]
    lines = [
        "\\begin{table}[ht]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{lllcccccccccccc}",
        "\\toprule",
        "\\multirow{2}{*}{Method} & \\multirow{2}{*}{Datasets} & \\multirow{2}{*}{Param.} & "
        "\\multicolumn{6}{c}{Selected for MRAE} & \\multicolumn{6}{c}{Selected for MAE} \\\\",
        "\\cmidrule(lr){4-9} \\cmidrule(lr){10-15}",
        "& & & $n=1$ & $2$ & $3$ & $5$ & $10$ & $100$ & $n=1$ & $2$ & $3$ & $5$ & $10$ & $100$ \\\\",
    ]
    for method in OPTIMIZED_METHODS:
        lines.append("\\midrule")
        params = PARAMETERS[method]
        for g_idx, (group, label) in enumerate(groups):
            if g_idx > 0:
                lines.append("\\cmidrule(lr){2-15}")
            for p_idx, (param_latex, key, fmt) in enumerate(params):
                values = []
                for metric in ("mrae", "mae"):
                    for shot in SHOTS:
                        selection = selected.get((metric, group, method, shot))
                        values.append("-" if selection is None else _format_value(selection["config"], key, fmt))
                method_col = f"\\multirow{{{len(params) * len(groups)}}}{{*}}{{{method}}}" if g_idx == 0 and p_idx == 0 else ""
                group_col = f"\\multirow{{{len(params)}}}{{*}}{{{label}}}" if p_idx == 0 else ""
                lines.append(f"{method_col} & {group_col} & {param_latex} & " + " & ".join(values) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{Configurations selected by the optimization procedure for each group of datasets. "
        "The left block reports the configurations selected for MRAE, the right block those selected for MAE.}",
        "\\label{tab:optimization}",
        "\\end{table}",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Generate the LaTeX table of the configurations selected by the optimization procedure."
    )
    parser.add_argument("--rankings-dir", type=Path, default=DEFAULT_RANKINGS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    rows = load_ranking_rows(args.rankings_dir)
    if not rows:
        raise ValueError(f"No ranking CSV files found in {args.rankings_dir}")
    table_tex = build_table_tex(selected_configurations(rows))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(table_tex, encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
