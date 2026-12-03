"""Load TensorBoard event files into DataFrames keyed by scalar tag."""

from __future__ import annotations

import os
from collections import defaultdict
from glob import escape, glob
from typing import Literal, get_args

import pandas as pd
from tensorboard.backend.event_processing.event_file_loader import (
    LegacyEventFileLoader,
)
from tqdm import tqdm

HandleDupSteps = Literal["keep-first", "keep-last", "mean", None]  # noqa: PYI061


def _read_scalars(
    run_path: str, handle_dup_steps: HandleDupSteps
) -> dict[str, pd.Series]:
    """Read all scalars in a run directory (or single event file), keyed by tag.

    Reads every event instead of TensorBoard's EventAccumulator, which skips
    histograms and images only after parsing them and subsamples tags with more than
    10,000 steps.
    """
    paths = (
        [run_path]
        if os.path.isfile(run_path)
        else sorted(glob(f"{escape(run_path)}/*tfevents*"))
    )
    steps: dict[str, list[int]] = defaultdict(list)
    values: dict[str, list[float]] = defaultdict(list)
    for path in paths:
        for event in LegacyEventFileLoader(path).Load():
            for value in event.summary.value:
                if value.HasField("simple_value"):
                    steps[value.tag].append(event.step)
                    values[value.tag].append(value.simple_value)

    scalars = {}
    for tag, tag_steps in steps.items():
        series = pd.Series(
            values[tag], index=pd.Index(tag_steps, name="step"), name=run_path
        )
        if not series.index.is_unique:
            if handle_dup_steps is None:
                raise ValueError(
                    f"Tag '{tag}' from run '{run_path}' contains duplicate steps. If "
                    "expected, pass --handle-dup-steps to the CLI or handle_dup_steps="
                    "'keep-first'|'keep-last'|'mean' to the Python API to keep the "
                    "first/last value of each step or their mean."
                )
            if handle_dup_steps == "mean":
                series = series.groupby(level=0).mean()
            else:
                keep = "first" if handle_dup_steps == "keep-first" else "last"
                series = series[~series.index.duplicated(keep=keep)]
        scalars[tag] = series
    return scalars


def load_tb_events(  # noqa: PLR0913
    input_dirs: list[str],
    *,
    strict_tags: bool = True,
    strict_steps: bool = True,
    handle_dup_steps: HandleDupSteps = None,
    min_runs_per_step: int | None = None,
    verbose: bool = False,
) -> dict[str, pd.DataFrame]:
    """Read scalar data from all TensorBoard event files found in input_dirs.

    Args:
        input_dirs (list[str]): Run directories (or single event files) to read.
        strict_tags (bool, optional): If true, raise if different runs have different
            sets of tags. Defaults to True.
        strict_steps (bool, optional): If true, raise if equal tags across different
            runs have unequal numbers of steps. Defaults to True.
        handle_dup_steps (str|None, optional): How to handle multiple values recorded
            for the same tag and step in a single run (e.g. from several event files
            in one run directory). 'keep-first' and 'keep-last' keep the first/last
            value, 'mean' averages them. Defaults to None which raises on duplicate
            steps.
        min_runs_per_step (int|None, optional): Keep steps recorded by at least this
            many runs (instead of only steps recorded by all runs). Only matters if
            strict_steps=False. **Warning**: reductions then use a varying number of
            runs, so e.g. the sample size of a mean can drop mid-curve when some runs
            trained for longer than others.
        verbose (bool, optional): If true, print progress. Defaults to False.

    Returns:
        dict[str, pd.DataFrame]: Map from scalar tags (e.g. 'train/loss') to
            DataFrames of shape (n_steps, n_runs) indexed by step, with one column
            per run named after its input path.
    """
    if not input_dirs:
        raise ValueError(
            f"Expected non-empty list of input directories, got {input_dirs!r}"
        )
    if handle_dup_steps not in (valid_dup_handlers := get_args(HandleDupSteps)):
        raise ValueError(
            f"unexpected {handle_dup_steps=}, must be one of {valid_dup_handlers}"
        )
    if min_runs_per_step is not None and (
        not isinstance(min_runs_per_step, int) or min_runs_per_step < 1
    ):
        raise ValueError(f"Expected positive integer or None, got {min_runs_per_step=}")

    runs = [
        _read_scalars(run_dir, handle_dup_steps)
        for run_dir in tqdm(input_dirs, disable=not verbose, desc="Loading runs")
    ]

    # tags in order of first appearance
    all_tags = list(dict.fromkeys(tag for run in runs for tag in run))
    if strict_tags and (
        missing_report := "".join(
            f"- {run_dir} missing tags: {', '.join(sorted(set(all_tags) - set(run)))}\n"
            for run_dir, run in zip(input_dirs, runs, strict=True)
            if set(all_tags) - set(run)
        )
    ):
        raise ValueError(
            f"Some tags are in some logs but not others:\n{missing_report}"
            "\nIf intentional, pass CLI flag --lax-tags or strict_tags=False to the "
            "Python API. Each tag reduction then uses as many runs as have that tag, "
            "even if that's just one, so tags can end up with different statistics."
        )
    if not all_tags:
        raise FileNotFoundError(
            f"Got {len(input_dirs)} input directories but no TensorBoard event files "
            "with scalars inside them."
        )

    events_dict: dict[str, pd.DataFrame] = {}
    for tag in all_tags:
        tag_runs = [run[tag] for run in runs if tag in run]
        n_steps_per_run = [len(series) for series in tag_runs]
        if strict_steps and len(set(n_steps_per_run)) > 1:
            raise ValueError(
                f"Unequal number of steps {n_steps_per_run} for different runs for the "
                f"same tag '{tag}'. If intentional, pass CLI flag --lax-steps or "
                "strict_steps=False to the Python API. Reductions then only use steps "
                "recorded by all runs (or by --min-runs-per-step runs)."
            )
        # inner join keeps steps recorded by all runs, outer join any run's steps
        join = "inner" if min_runs_per_step is None else "outer"
        df_tag = pd.concat(tag_runs, axis=1, join=join)
        if min_runs_per_step is not None:
            df_tag = df_tag[df_tag.count(axis=1) >= min_runs_per_step]
        events_dict[tag] = df_tag

    if verbose:
        print(f"Loaded {len(input_dirs)} TensorBoard runs with {len(events_dict)} tags")
    return events_dict
