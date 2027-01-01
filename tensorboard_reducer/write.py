"""Write reduced TensorBoard events and data files to disk."""

from __future__ import annotations

import os
import re
import shutil
import socket
import time
from tempfile import TemporaryDirectory

import pandas as pd
from tensorboard.compat.proto.event_pb2 import Event  # ty: ignore[missing-module-member]
from tensorboard.compat.proto.summary_pb2 import Summary  # ty: ignore[missing-module-member]
from tensorboard.summary.writer.record_writer import RecordWriter
from tqdm import tqdm

DATA_EXTENSIONS = (".csv", ".json", ".xlsx")


def data_file_ext(path: str) -> str | None:
    """Return path's data file extension without compression, .csv for x.csv.gz."""
    compressed = r"(\.csv|\.json)(\.tar)?(\.(gz|bz2|xz|zip|zst))?"
    match = re.search(rf"({compressed}|\.xlsx)$", path.lower())
    return match and (match[2] or match[1])


def _raise_if_exists(path: str, *, overwrite: bool) -> None:
    if os.path.lexists(path) and not overwrite:
        raise FileExistsError(
            f"'{path}' already exists, pass overwrite=True (-f/--overwrite in CLI) to "
            "proceed anyway"
        )


def _check_replaceable(run_dirs: list[str], *, overwrite: bool) -> None:
    """Check that all existing paths may be overwritten and are TensorBoard runs.

    Raises:
        FileExistsError: If a path exists and overwrite=False.
        ValueError: If overwrite=True but a path is not a directory of only TensorBoard
            event files.
    """
    for path in run_dirs:
        _raise_if_exists(path, overwrite=overwrite)
    run_dirs = [path for path in run_dirs if os.path.lexists(path)]
    for path in run_dirs:
        if (
            os.path.islink(path)
            or not os.path.isdir(path)
            or any(not name.startswith("events.out") for name in os.listdir(path))
        ):
            raise ValueError(
                f"Received the overwrite flag but '{path}' does not look like it was "
                f"written by this program. Make sure you want to delete '{path}' and "
                "then do so manually."
            )


def _write_run(path: str, tag_series: dict[str, pd.Series]) -> None:
    """Write one run's scalars to a new event file."""
    # EventFileWriter hands each event to a thread, which is about 10x slower
    with open(path, "wb") as file:
        writer = RecordWriter(file)
        version = Event(wall_time=time.time(), file_version="brain.Event:2")
        writer.write(version.SerializeToString())
        for tag, series in tag_series.items():
            steps, values = series.index.to_numpy(int), series.to_numpy(float)
            for step, value in zip(steps.tolist(), values.tolist(), strict=True):
                summary = Summary(value=[Summary.Value(tag=tag, simple_value=value)])
                event = Event(wall_time=time.time(), step=step, summary=summary)
                writer.write(event.SerializeToString())


def write_tb_events(
    data_to_write: dict[str, dict[str, pd.Series]],
    out_dir: str,
    *,
    overwrite: bool = False,
    verbose: bool = False,
) -> list[str]:
    """Write reduced scalars to new TensorBoard runs, one per reduce op.

    If data_to_write holds both mean and std, std is written as two runs
    'mean+std' and 'mean-std' instead.

    Args:
        data_to_write (dict[str, dict[str, pd.Series]]): Reduced scalars keyed by
            reduce op (mean, std, ...) then tag, as returned by reduce_events().
        out_dir (str): Path prefix of the new runs. Each run gets the op name
            appended, e.g. 'out-mean', or 'out/mean' if out_dir ends in a separator.
        overwrite (bool): Whether to overwrite existing runs. Defaults to False.
        verbose (bool): Whether to print progress and the new run paths. Defaults
            to False.

    Returns:
        list[str]: Paths of the new TensorBoard run directories.
    """
    runs = dict(data_to_write)
    if {"mean", "std"} <= runs.keys():
        means, stds = runs["mean"], runs.pop("std")
        runs["mean+std"] = {tag: mean + stds[tag] for tag, mean in means.items()}
        runs["mean-std"] = {tag: mean - stds[tag] for tag, mean in means.items()}

    if not runs:
        return []

    separator = "" if out_dir.endswith(("/", "\\")) else "-"
    out_dirs = [f"{out_dir}{separator}{op}" for op in runs]
    _check_replaceable(out_dirs, overwrite=overwrite)
    file_name = (
        f"events.out.tfevents.{time.time():.0f}.{socket.gethostname()}.{os.getpid()}"
    )
    parent_dir = os.path.dirname(os.path.abspath(out_dirs[0]))
    os.makedirs(parent_dir, exist_ok=True)
    # only replace existing runs once all new ones are complete
    with TemporaryDirectory(dir=parent_dir) as tmp_dir:
        for op, tag_series in tqdm(
            runs.items(), disable=not verbose, desc="Writing runs"
        ):
            os.mkdir(f"{tmp_dir}/{op}")
            _write_run(f"{tmp_dir}/{op}/{file_name}", tag_series)
        for op, op_out_dir in zip(runs, out_dirs, strict=True):
            if overwrite and os.path.isdir(op_out_dir):
                shutil.rmtree(op_out_dir)
            os.replace(f"{tmp_dir}/{op}", op_out_dir)

    if verbose:
        print("Created new TensorBoard runs in\n- " + "\n- ".join(out_dirs))
    return out_dirs


def write_data_file(
    data_to_write: dict[str, dict[str, pd.Series]],
    out_path: str,
    *,
    overwrite: bool = False,
    verbose: bool = False,
) -> str:
    """Write reduced scalars to a CSV, JSON or Excel file.

    Columns have two levels: tag, then reduce op. Read a CSV back into the same
    multi-index DataFrame with `pd.read_csv(path, header=[0, 1], index_col=0)`.

    Args:
        data_to_write (dict[str, dict[str, pd.Series]]): Reduced scalars keyed by
            reduce op (mean, std, ...) then tag, as returned by reduce_events().
        out_path (str): .csv, .json or .xlsx path. Compressed CSV/JSON like .csv.gz
            or .json.bz2 work too (pandas infers compression from the extension).
        overwrite (bool): Whether to overwrite an existing file. Defaults to False.
        verbose (bool): Whether to print the path of the new file. Defaults to False.

    Returns:
        str: Path of the new data file.
    """
    ext = data_file_ext(out_path)
    if ext is None:
        raise ValueError(
            f"{out_path=} has unknown extension, should be one of {DATA_EXTENSIONS} "
            "or compressed versions thereof like '.csv.gz', '.json.bz2', etc."
        )
    _raise_if_exists(out_path, overwrite=overwrite)

    df_out = pd.concat(
        {op: pd.DataFrame(tag_series) for op, tag_series in data_to_write.items()},
        axis=1,
    ).swaplevel(axis=1)
    df_out.index.name = "step"
    out_dir, file_name = os.path.split(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    # only replace an existing file once the new one is complete
    with TemporaryDirectory(dir=out_dir) as tmp_dir:
        tmp_path = f"{tmp_dir}/{file_name}"
        if ext == ".csv":
            df_out.to_csv(tmp_path)
        elif ext == ".json":
            # default of 10 decimals rounds small values like learning rates to 0
            df_out.to_json(tmp_path, double_precision=15)
        else:
            df_out.to_excel(tmp_path)
        _raise_if_exists(out_path, overwrite=overwrite)  # may have been created since
        os.replace(tmp_path, out_path)
    if verbose:
        print(f"Created new data file at {out_path!r}")
    return out_path
