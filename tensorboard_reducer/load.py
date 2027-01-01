"""Load TensorBoard event files into DataFrames keyed by scalar tag."""

from __future__ import annotations

import os
import struct
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from glob import escape, glob
from typing import TYPE_CHECKING, Literal, get_args

import pandas as pd
from tensorboard.compat.proto.event_pb2 import Event  # ty: ignore[missing-module-member]
from tensorboard.compat.tensorflow_stub.pywrap_tensorflow import masked_crc32c
from tqdm import tqdm

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

RECORD_HEADER = struct.Struct("<QI")  # record length and its checksum
CHECKSUM_SIZE = 4

HandleDupSteps = Literal["keep-first", "keep-last", "mean", None]  # noqa: PYI061


def _read_events(path: str) -> Iterator[Event]:
    """Yield all events in an event file.

    Checks only the checksums of record lengths, not those of record contents like
    TensorBoard's own loaders. They compute them in pure Python, which takes most of
    their loading time, especially for large records like histograms and images.
    """
    with open(path, "rb") as file:
        # incomplete records end runs that crashed or are still being written
        while len(header := file.read(RECORD_HEADER.size)) == RECORD_HEADER.size:
            n_bytes, checksum = RECORD_HEADER.unpack(header)
            if masked_crc32c(header[:-CHECKSUM_SIZE]) != checksum:
                raise ValueError(f"Corrupted event file '{path}'")
            event = file.read(n_bytes)
            if len(event) < n_bytes or len(file.read(CHECKSUM_SIZE)) < CHECKSUM_SIZE:
                return
            yield Event.FromString(event)


def _read_scalars(
    run_path: str, handle_dup_steps: HandleDupSteps, tags: Sequence[str] | None
) -> dict[str, pd.Series]:
    """Read scalars in a run directory (or single event file), keyed by tag.

    Reads every event instead of TensorBoard's EventAccumulator, which subsamples tags
    with more than 10,000 steps. Only keeps the given tags unless None.
    """
    paths = (
        [run_path]
        if os.path.isfile(run_path)
        else sorted(glob(f"{escape(run_path)}/*tfevents*"))
    )
    steps: dict[str, list[int]] = defaultdict(list)
    values: dict[str, list[float]] = defaultdict(list)
    for path in paths:
        for event in _read_events(path):
            for value in event.summary.value:
                if value.HasField("simple_value") and (
                    tags is None or value.tag in tags
                ):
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


def _join_steps(
    tag_runs: list[pd.Series],
    min_runs_per_step: int | None,
    *,
    interpolate_steps: bool,
) -> pd.DataFrame:
    """Combine one tag's runs into a DataFrame, keeping steps enough runs have."""
    if min_runs_per_step is None and not interpolate_steps:
        return pd.concat(tag_runs, axis=1, join="inner").sort_index()
    df_tag = pd.concat(tag_runs, axis=1, join="outer").sort_index()
    if interpolate_steps:
        df_tag = df_tag.interpolate(method="index", limit_area="inside")
    return df_tag[df_tag.count(axis=1) >= (min_runs_per_step or len(tag_runs))]


def load_tb_events(  # noqa: C901, PLR0912, PLR0913
    input_dirs: list[str],
    *,
    tags: str | Sequence[str] | None = None,
    strict_tags: bool = True,
    strict_steps: bool = True,
    handle_dup_steps: HandleDupSteps = None,
    min_runs_per_step: int | None = None,
    interpolate_steps: bool = False,
    n_procs: int = 1,
    verbose: bool = False,
) -> dict[str, pd.DataFrame]:
    """Read scalar data from all TensorBoard event files found in input_dirs.

    Args:
        input_dirs (list[str]): Run directories (or single event files) to read.
        tags (str | Sequence[str] | None, optional): Scalar tags to load, e.g.
            'train/loss'. Defaults to None which loads all.
        strict_tags (bool, optional): If true, raise if different runs have different
            sets of tags. Defaults to True.
        strict_steps (bool, optional): If true, raise if equal tags across different
            runs have unequal numbers of steps. Has no effect if
            interpolate_steps=True. Defaults to True.
        handle_dup_steps (str|None, optional): How to handle multiple values recorded
            for the same tag and step in a single run (e.g. from several event files
            in one run directory). 'keep-first' and 'keep-last' keep the first/last
            value, 'mean' averages them. Defaults to None which raises on duplicate
            steps.
        min_runs_per_step (int|None, optional): Keep steps recorded by at least this
            many runs (instead of only steps recorded by all runs). Only matters if
            strict_steps=False or interpolate_steps=True. **Warning**: reductions then
            use a varying number of runs, so e.g. the sample size of a mean can drop
            mid-curve when some runs trained for longer than others.
        interpolate_steps (bool, optional): If true, fill in steps recorded only by
            other runs (and NaN values) by linear interpolation between a run's
            neighboring steps. Use for runs that log at different steps. Never
            extrapolates, so the result covers the steps all runs (or
            min_runs_per_step runs) span. Defaults to False.
        n_procs (int, optional): Number of processes to load runs with. Scripts that
            set this need an `if __name__ == "__main__":` guard. Defaults to 1.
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
    if n_procs < 1:
        raise ValueError(f"Expected positive integer, got {n_procs=}")
    if isinstance(tags, str):
        tags = [tags]

    read_run = partial(_read_scalars, handle_dup_steps=handle_dup_steps, tags=tags)
    progress = partial(
        tqdm, total=len(input_dirs), disable=not verbose, desc="Loading runs"
    )
    if n_procs == 1:
        runs = list(progress(map(read_run, input_dirs)))
    else:
        with ProcessPoolExecutor(min(n_procs, len(input_dirs))) as pool:
            runs = list(progress(pool.map(read_run, input_dirs)))

    # tags in order of first appearance
    found_tags = dict.fromkeys(tag for run in runs for tag in run)
    if tags is not None and (unknown_tags := [t for t in tags if t not in found_tags]):
        raise ValueError(f"Tags not found in any run: {', '.join(unknown_tags)}")
    all_tags = list(found_tags if tags is None else dict.fromkeys(tags))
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
        if strict_steps and not interpolate_steps and len(set(n_steps_per_run)) > 1:
            raise ValueError(
                f"Unequal number of steps {n_steps_per_run} for different runs for the "
                f"same tag '{tag}'. If intentional, pass CLI flag --lax-steps or "
                "strict_steps=False to the Python API. Reductions then only use steps "
                "recorded by all runs (or by --min-runs-per-step runs). If runs log at "
                "different steps, pass --interpolate-steps or interpolate_steps=True "
                "instead."
            )
        events_dict[tag] = _join_steps(
            tag_runs, min_runs_per_step, interpolate_steps=interpolate_steps
        )

    if verbose:
        print(f"Loaded {len(input_dirs)} TensorBoard runs with {len(events_dict)} tags")
    return events_dict
