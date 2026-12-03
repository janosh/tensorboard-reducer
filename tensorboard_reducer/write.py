"""Write reduced TensorBoard events and data files to disk."""

from __future__ import annotations

import os
import shutil
import time

import pandas as pd
from tensorboard.compat.proto.event_pb2 import Event  # ty: ignore[missing-module-member]
from tensorboard.compat.proto.summary_pb2 import Summary  # ty: ignore[missing-module-member]
from tensorboard.summary.writer.event_file_writer import EventFileWriter
from tqdm import tqdm

DATA_EXTENSIONS = (".csv", ".json", ".xlsx")


def data_file_ext(path: str) -> str | None:
    """Return the data file extension in path's file name (e.g. .csv in x.csv.gz)."""
    name = os.path.basename(path).lower()
    return next((ext for ext in DATA_EXTENSIONS if ext in name), None)


def _rm_rf_or_raise(path: str, *, overwrite: bool) -> None:
    """Delete path if overwrite and it looks like output of this package, else raise.

    Raises:
        FileExistsError: If path exists and overwrite=False.
        ValueError: If overwrite=True but path is neither a data file nor a directory
            of only TensorBoard event files.
    """
    is_dir = os.path.isdir(path)
    if not is_dir and not os.path.isfile(path):
        return
    if not overwrite:
        raise FileExistsError(
            f"'{path}' already exists, pass overwrite=True (-f/--overwrite in CLI) to "
            "proceed anyway"
        )
    # only delete what this package writes: TensorBoard run dirs and data files
    if is_dir and all(name.startswith("events.out") for name in os.listdir(path)):
        shutil.rmtree(path)
    elif not is_dir and data_file_ext(path):
        os.remove(path)
    else:
        raise ValueError(
            f"Received the overwrite flag but '{path}' does not look like it was "
            f"written by this program. Make sure you want to delete '{path}' and then "
            "do so manually."
        )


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

    separator = "" if out_dir.endswith(("/", "\\")) else "-"
    out_dirs = []
    for op, tag_series in tqdm(runs.items(), disable=not verbose, desc="Writing runs"):
        op_out_dir = f"{out_dir}{separator}{op}"
        _rm_rf_or_raise(op_out_dir, overwrite=overwrite)
        writer = EventFileWriter(op_out_dir)
        for tag, series in tag_series.items():
            for step, value in series.items():
                summary = Summary(
                    value=[Summary.Value(tag=tag, simple_value=float(value))]
                )
                writer.add_event(
                    Event(wall_time=time.time(), step=int(step), summary=summary)
                )
        writer.close()
        out_dirs.append(op_out_dir)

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
    _rm_rf_or_raise(out_path, overwrite=overwrite)

    df_out = pd.concat(
        {op: pd.DataFrame(tag_series) for op, tag_series in data_to_write.items()},
        axis=1,
    ).swaplevel(axis=1)
    df_out.index.name = "step"
    {".csv": df_out.to_csv, ".json": df_out.to_json, ".xlsx": df_out.to_excel}[ext](
        out_path
    )
    if verbose:
        print(f"Created new data file at {out_path!r}")
    return out_path
