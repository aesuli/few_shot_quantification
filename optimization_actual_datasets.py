import argparse

import quapy as qp

from experiment_utils import benchmark_dataset_loaders, iter_datasets
from optimization import (
    add_common_arguments,
    build_grids,
    run_optimization,
    select_methods,
)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Test all the configurations of FSMM, FSGMM, FSGPEM, and FSPL on the UCI evaluation datasets, and rank "
            "them by MAE and MRAE for each few-shot size. This breaks the few-shot assumption and is used only to "
            "validate the optimization procedure, by comparing the selected configurations with the best and the "
            "average of all the configurations (generate_optimization_effectiveness_table.py)."
        )
    )
    add_common_arguments(parser, "./results/actual_dataset_tuning_rankings")
    args = parser.parse_args()

    qp.environ["SAMPLE_SIZE"] = args.sample_size
    qp.environ["N_JOBS"] = args.n_jobs

    methods = select_methods(build_grids(args), args.method)
    datasets = iter_datasets(benchmark_dataset_loaders(), args.dataset.strip())
    run_optimization(datasets, methods, args)


if __name__ == "__main__":
    main()
