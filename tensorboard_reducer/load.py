"""Load TensorBoard event files into DataFrames keyed by scalar tag."""

from __future__ import annotations

import os
import struct
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from glob import escape, glob
from multiprocessing import get_context
from typing import TYPE_CHECKING, Literal, get_args

import pandas as pd
from tensorboard.compat.proto.event_pb2 import Event  # ty: ignore[missing-module-member]
from tensorboard.compat.tensorflow_stub.pywrap_tensorflow import masked_crc32c
from tensorboard.util.tensor_util import make_ndarray
from tqdm import tqdm

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Sequence

RECORD_HEADER = struct.Struct("<QI")  # record length and its checksum
CHECKSUM = struct.Struct("<I")
MAX_CHECKED_SIZE = 1024  # bytes, larger than events with scalars

HandleDupSteps = Literal["keep-first", "keep-last", "mean", None]  # noqa: PYI061


def _read_events(path: str) -> Iterator[Event]:
    """Yield all events in an event file.

    Unlike TensorBoard's own loaders, doesn't verify the contents of large records like
    histograms and images. The checksum is computed in pure Python, so that would take
    most of the loading time.

    Raises:
        ValueError: If a checksum doesn't match.
    """
    corrupted = f"Corrupted event file '{path}'"
    with open(path, "rb") as file:
        # runs that crashed or are still being written can end in an incomplete record
        # or in zeros
        while len(header := file.read(RECORD_HEADER.size)) == RECORD_HEADER.size:
            if not any(header):
                return
            n_bytes, length_checksum = RECORD_HEADER.unpack(header)
            if masked_crc32c(header[: -CHECKSUM.size]) != length_checksum:
                raise ValueError(corrupted)
            event = file.read(n_bytes)
            if len(checksum := file.read(CHECKSUM.size)) < CHECKSUM.size:
                return
            if n_bytes <= MAX_CHECKED_SIZE and (
                CHECKSUM.unpack(checksum) != (masked_crc32c(event),)
            ):
                raise ValueError(corrupted)
            yield Event.FromString(event)


def _iter_scalars(
    paths: list[str], tags: Collection[str] | None
) -> Iterator[tuple[str, int, float]]:
    """Yield tag, step and value of all scalars in a run's event files."""
    tensor_tags: set[str] = set()  # TF1 marks only a tag's first value as scalar
    for path in paths:
        for event in _read_events(path):
            for value in event.summary.value:
                if tags is not None and value.tag not in tags:
                    continue
                if value.metadata.plugin_data.plugin_name == "scalars":
                    tensor_tags.add(value.tag)
                if value.HasField("simple_value"):
                    yield value.tag, event.step, value.simple_value
                elif value.HasField("tensor") and value.tag in tensor_tags:
                    yield value.tag, event.step, make_ndarray(value.tensor).item()


def _read_scalars(
    run_path: str, handle_dup_steps: HandleDupSteps, tags: Collection[str] | None
) -> dict[str, pd.Series]:
    """Read scalars in a run directory (or single event file), keyed by tag.

    Reads every event instead of TensorBoard's EventAccumulator, which subsamples tags
    with more than 10,000 steps. Only keeps the given tags unless None.

    Raises:
        FileNotFoundError: If run_path holds no event files, e.g. because of a typo.
    """
    paths = (
        [run_path]
        if os.path.isfile(run_path)
        else sorted(glob(f"{escape(run_path)}/*tfevents*"))
    )
    if not paths:
        raise FileNotFoundError(
            f"No TensorBoard event files directly in '{run_path}'. Subdirectories "
            "aren't searched, pass them instead."
        )
    steps: dict[str, list[int]] = defaultdict(list)
    values: dict[str, list[float]] = defaultdict(list)
    for tag, step, value in _iter_scalars(paths, tags):
        steps[tag].append(step)
        values[tag].append(value)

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
        scalars[tag] = series.sort_index()
    return scalars


def _read_runs(
    input_dirs: Sequence[str],
    handle_dup_steps: HandleDupSteps,
    tags: Collection[str] | None,
    n_procs: int,
    *,
    verbose: bool,
) -> list[dict[str, pd.Series]]:
    """Read the scalars of all runs, in parallel if n_procs > 1."""
    read_run = partial(_read_scalars, handle_dup_steps=handle_dup_steps, tags=tags)
    progress = partial(
        tqdm, total=len(input_dirs), disable=not verbose, desc="Loading runs"
    )
    n_procs = min(n_procs, len(input_dirs), 61)  # Windows allows at most 61
    if n_procs == 1:
        return list(progress(map(read_run, input_dirs)))
    # forking, Linux's default before Python 3.14, can deadlock if there are threads
    with ProcessPoolExecutor(n_procs, mp_context=get_context("spawn")) as pool:
        return list(progress(pool.map(read_run, input_dirs)))


def _raise_on_missing_tags(
    input_dirs: Sequence[str], runs: list[dict[str, pd.Series]], tags: list[str]
) -> None:
    missing_report = "".join(
        f"- {run_dir} missing tags: {', '.join(missing)}\n"
        for run_dir, run in zip(input_dirs, runs, strict=True)
        if (missing := sorted(set(tags) - set(run)))
    )
    if missing_report:
        raise ValueError(
            f"Some tags are in some logs but not others:\n{missing_report}"
            "\nIf intentional, pass CLI flag --lax-tags or strict_tags=False to the "
            "Python API. Each tag reduction then uses as many runs as have that tag, "
            "even if that's just one, so tags can end up with different statistics."
        )


def _join_steps(
    tag: str,
    tag_runs: list[pd.Series],
    min_runs: int,
    *,
    strict_steps: bool,
    interpolate_steps: bool,
) -> pd.DataFrame:
    """Combine a tag's runs into a DataFrame, keeping steps at least min_runs have."""
    if (
        strict_steps
        and not interpolate_steps
        and any(not run.index.equals(tag_runs[0].index) for run in tag_runs)
    ):
        raise ValueError(
            f"Runs recorded tag '{tag}' at different steps (numbers of steps: "
            f"{[len(run) for run in tag_runs]}). If intentional, pass --lax-steps or "
            "strict_steps=False to the Python API to only use steps recorded by all "
            "runs (or by --min-runs-per-step runs), or --interpolate-steps or "
            "interpolate_steps=True to fill in missing steps."
        )
    df_tag = pd.concat(tag_runs, axis=1, sort=True)
    # not the same as df_tag.notna(), runs can log NaN
    is_logged = pd.concat([run.isna() for run in tag_runs], axis=1, sort=True).notna()
    n_runs = is_logged.sum(axis=1)
    if interpolate_steps:
        filled = df_tag.interpolate(method="index", limit_area="inside")
        df_tag = df_tag.where(is_logged, filled)
        # runs have all steps from their first to their last
        n_runs = (is_logged.cummax() & is_logged[::-1].cummax()[::-1]).sum(axis=1)
    if not (n_runs >= min_runs).any():
        raise ValueError(
            f"Not a single step of tag '{tag}' was recorded by at least {min_runs} "
            "runs. If runs log at different steps, pass --interpolate-steps or "
            "interpolate_steps=True to the Python API."
        )
    return df_tag[n_runs >= min_runs]


def load_tb_events(  # noqa: C901, PLR0912, PLR0913
    input_dirs: str | Sequence[str],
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
        input_dirs (str | Sequence[str]): Run directories (or single event files) to
            read.
        tags (str | Sequence[str] | None, optional): Scalar tags to load, e.g.
            'train/loss'. Defaults to None which loads all.
        strict_tags (bool, optional): If true, raise if different runs have different
            sets of tags. Defaults to True.
        strict_steps (bool, optional): If true, raise if equal tags across different
            runs were recorded at different steps. Has no effect if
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
            mid-curve when some runs trained for longer than others. Tags recorded by
            fewer runs are dropped.
        interpolate_steps (bool, optional): If true, fill in steps recorded only by
            other runs by linear interpolation between a run's neighboring steps. Use
            for runs that log at different steps. Never extrapolates, so the result
            covers the steps all runs (or min_runs_per_step runs) span. Defaults to
            False.
        n_procs (int, optional): Number of processes to load runs with. Scripts that
            set this need an `if __name__ == "__main__":` guard. Defaults to 1.
        verbose (bool, optional): If true, print progress. Defaults to False.

    Returns:
        dict[str, pd.DataFrame]: Map from scalar tags (e.g. 'train/loss') to
            DataFrames of shape (n_steps, n_runs) indexed by step, with one column
            per run named after its input path.
    """
    if isinstance(input_dirs, str):
        input_dirs = [input_dirs]
    if not input_dirs:
        raise ValueError(
            f"Expected non-empty list of input directories, got {input_dirs!r}"
        )
    if handle_dup_steps not in (valid_dup_handlers := get_args(HandleDupSteps)):
        raise ValueError(
            f"unexpected {handle_dup_steps=}, must be one of {valid_dup_handlers}"
        )
    min_runs = 1 if min_runs_per_step is None else min_runs_per_step
    for name, value in (("min_runs_per_step", min_runs), ("n_procs", n_procs)):
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"Expected positive integer, got {name}={value!r}")
    if isinstance(tags, str):
        tags = [tags]

    runs = _read_runs(
        input_dirs,
        handle_dup_steps,
        None if tags is None else frozenset(tags),
        n_procs,
        verbose=verbose,
    )

    # tags in order of first appearance
    found_tags = dict.fromkeys(tag for run in runs for tag in run)
    if tags is not None and (unknown_tags := [t for t in tags if t not in found_tags]):
        raise ValueError(f"Tags not found in any run: {', '.join(unknown_tags)}")
    all_tags = list(found_tags if tags is None else dict.fromkeys(tags))
    if strict_tags:
        _raise_on_missing_tags(input_dirs, runs, all_tags)
    if not all_tags:
        raise FileNotFoundError(
            f"Got {len(input_dirs)} input directories but no scalars in their "
            "TensorBoard event files."
        )

    events_dict: dict[str, pd.DataFrame] = {}
    for tag in all_tags:
        tag_runs = [run[tag] for run in runs if tag in run]
        min_runs = min_runs_per_step or len(tag_runs)
        if len(tag_runs) < min_runs:
            continue
        events_dict[tag] = _join_steps(
            tag,
            tag_runs,
            min_runs,
            strict_steps=strict_steps,
            interpolate_steps=interpolate_steps,
        )
    if not events_dict:
        raise ValueError(f"No tag was recorded by at least {min_runs_per_step=} runs")

    if verbose:
        print(f"Loaded {len(input_dirs)} TensorBoard runs with {len(events_dict)} tags")
    return events_dict
