"""CLI entry point for tensorboard-reducer."""

from __future__ import annotations

from argparse import ArgumentParser, ArgumentTypeError
from importlib.metadata import version

from tensorboard_reducer.load import load_tb_events
from tensorboard_reducer.reduce import REDUCE_OPS, reduce_events
from tensorboard_reducer.write import data_file_ext, write_data_file, write_tb_events


def _comma_list(text: str) -> list[str]:
    items = [item.strip() for item in text.split(",")]
    if not all(items):
        raise ArgumentTypeError(f"empty item in comma-separated list {text!r}")
    return items


def main(argv: list[str] | None = None) -> int:
    """Run the tb-reducer CLI.

    Args:
        argv (list[str], optional): Command line arguments. Defaults to sys.argv.

    Returns:
        int: 0 on success.
    """
    parser = ArgumentParser(
        "tb-reducer",
        description="Compute statistics (mean, std, min, max, median, etc.) across "
        "multiple TensorBoard runs.",
    )
    parser.add_argument(
        "input_dirs",
        nargs="+",
        help="Run directories to reduce. Use shell globs like runs/my_model/* to pass "
        "many.",
    )
    parser.add_argument(
        "-o",
        "--outpath",
        required=True,
        help="Where to save the reduction. Paths ending in .csv, .json or .xlsx (also "
        "compressed, e.g. .csv.gz) write one file with a (tag, reduce op) column "
        "header. Any other path writes one TensorBoard run per reduce op, suffixed by "
        "the op's name, e.g. 'outpath-mean', 'outpath-max'.",
    )
    parser.add_argument(
        "-r",
        "--reduce-ops",
        type=_comma_list,
        default=["mean"],
        help="Comma-separated names of reductions (mean, std, min, max, median, ...). "
        "Default: mean.",
    )
    parser.add_argument(
        "-f",
        "--overwrite",
        action="store_true",
        help="Overwrite existing output runs or files.",
    )
    parser.add_argument(
        "-t",
        "--tags",
        type=_comma_list,
        help="Comma-separated scalar tags to reduce, e.g. train/loss,val/loss. "
        "Default: all.",
    )
    parser.add_argument(
        "--lax-tags",
        action="store_true",
        help="Don't error if different runs have different sets of tags.",
    )
    parser.add_argument(
        "--lax-steps",
        action="store_true",
        help="Don't error if runs recorded a tag at different steps.",
    )
    parser.add_argument(
        "--handle-dup-steps",
        choices=("keep-first", "keep-last", "mean"),
        help="How to handle several values logged for the same tag and step in one "
        "run: keep the first or last, or take their mean. Default: raise an error.",
    )
    parser.add_argument(
        "--min-runs-per-step",
        type=int,
        help="With --lax-steps or --interpolate-steps, keep steps recorded by "
        "at least this many runs instead of only steps recorded by all runs. Warning: "
        "reductions then use a varying number of runs, e.g. a mean's sample size drops "
        "mid-curve when some runs trained longer than others.",
    )
    parser.add_argument(
        "--interpolate-steps",
        action="store_true",
        help="For runs that log at different steps: fill in steps recorded only by "
        "other runs by linear interpolation. Never extrapolates.",
    )
    parser.add_argument(
        "--n-procs",
        type=int,
        default=1,
        help="Number of processes to load runs with. Default: 1.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print progress.")
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=f"%(prog)s v{version('tensorboard-reducer')}",
    )
    args = parser.parse_args(argv)
    # fail before loading, which can take minutes
    if unknown_ops := [op for op in args.reduce_ops if op not in REDUCE_OPS]:
        parser.error(f"unknown reduce ops {unknown_ops}, choose from {REDUCE_OPS}")

    events_dict = load_tb_events(
        args.input_dirs,
        tags=args.tags,
        strict_tags=not args.lax_tags,
        strict_steps=not args.lax_steps,
        handle_dup_steps=args.handle_dup_steps,
        min_runs_per_step=args.min_runs_per_step,
        interpolate_steps=args.interpolate_steps,
        n_procs=args.n_procs,
        verbose=args.verbose,
    )
    reduced_events = reduce_events(events_dict, args.reduce_ops, verbose=args.verbose)
    is_data_file = data_file_ext(args.outpath) is not None
    write = write_data_file if is_data_file else write_tb_events
    write(reduced_events, args.outpath, overwrite=args.overwrite, verbose=args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
