from experiment_utils import TEXT_REPRESENTATIONS, text_dataset_loaders
from few_shot_experiments import build_parser, run_experiments


if __name__ == '__main__':
    parser = build_parser(
        'Run the text experiment: Review Kindle, Review IMDb, and TweetEval, each with a TF-IDF representation '
        'and three dense representations produced by embedding models. The parameters of FSMM, FSPL, FSGMM, '
        'and FSGPEM are those selected on Review HP with TF-IDF (optimization.py).'
    )
    parser.add_argument(
        '--representation',
        type=str,
        default='',
        help=f'Run only one representation: {", ".join(TEXT_REPRESENTATIONS)}.',
    )
    args = parser.parse_args()

    representations = TEXT_REPRESENTATIONS
    if args.representation:
        if args.representation not in TEXT_REPRESENTATIONS:
            raise ValueError(
                f"Unknown representation '{args.representation}'. Expected one of: {', '.join(TEXT_REPRESENTATIONS)}."
            )
        representations = [args.representation]

    run_experiments(text_dataset_loaders(representations), args, './results_text')
