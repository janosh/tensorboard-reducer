"""Tests for writing reduced events and data files."""

from __future__ import annotations

import ast
import itertools
import os
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

import tensorboard_reducer as tbr

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("verbose", [True, False])
def test_write_tb_events(
    reduced_events: dict[str, dict[str, pd.Series]],
    tmp_path: Path,
    verbose: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Each reduce op becomes a run (std as mean+/-std) that reads back exactly."""
    out_dir = f"{tmp_path}/out"
    out_dirs = tbr.write_tb_events(reduced_events, out_dir, verbose=verbose)

    assert out_dirs == [
        f"{out_dir}-{op}" for op in ("mean", "median", "mean+std", "mean-std")
    ]
    mean, std = (
        reduced_events["mean"]["strict/foo"],
        reduced_events["std"]["strict/foo"],
    )
    expected = {"mean": mean, "median": reduced_events["median"]["strict/foo"]}
    expected |= {"mean+std": mean + std, "mean-std": mean - std}
    for op, series in expected.items():
        df_read = tbr.load_tb_events([f"{out_dir}-{op}"])["strict/foo"]
        pd.testing.assert_index_equal(df_read.index, series.index, check_names=False)
        # event files store float32, so compare at float32 precision
        np.testing.assert_allclose(df_read.iloc[:, 0], series, rtol=1e-7, atol=0)

    stdout, stderr = capsys.readouterr()
    if verbose:
        assert (
            stdout
            == "Created new TensorBoard runs in\n- " + "\n- ".join(out_dirs) + "\n"
        )
        assert "Writing runs: 100%" in stderr
    else:
        assert stdout == stderr == ""

    with pytest.raises(FileExistsError, match="already exists, pass overwrite=True"):
        tbr.write_tb_events(reduced_events, out_dir)
    assert tbr.write_tb_events(reduced_events, out_dir, overwrite=True) == out_dirs


def test_write_tb_events_overwrite_refuses_foreign_dirs(
    reduced_events: dict[str, dict[str, pd.Series]], tmp_path: Path
) -> None:
    """overwrite=True never deletes directories with files this package didn't write."""
    os.makedirs(f"{tmp_path}/out-mean")
    open(f"{tmp_path}/out-mean/notes.txt", "w").close()
    with pytest.raises(ValueError, match="does not look like it was written by this"):
        tbr.write_tb_events(reduced_events, f"{tmp_path}/out", overwrite=True)
    assert os.path.isfile(f"{tmp_path}/out-mean/notes.txt")


@pytest.mark.parametrize("extension", [".csv", ".json", ".csv.gz", ".json.gz", ".xlsx"])
@pytest.mark.parametrize("verbose", [True, False])
def test_write_data_file(
    reduced_events: dict[str, dict[str, pd.Series]],
    extension: str,
    tmp_path: Path,
    verbose: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Test writing reduced events to different file formats."""
    if extension == ".xlsx":
        pytest.importorskip("openpyxl")

    file_path = f"{tmp_path}/strict{extension}"
    tbr.write_data_file(reduced_events, file_path, verbose=verbose)

    if ".csv" in extension:
        df_actual = pd.read_csv(file_path, header=[0, 1], index_col=0)
    elif ".json" in extension:
        df_actual = pd.read_json(file_path)
        df_actual.columns = pd.Index(map(ast.literal_eval, df_actual.columns))
    elif ".xlsx" in extension:
        df_actual = pd.read_excel(file_path, header=[0, 1], index_col=0)
    else:
        raise ValueError(f"Unknown {extension=}")

    reduce_ops = list(reduced_events)
    tag_name = list(reduced_events[reduce_ops[0]])
    expected_cols = list(itertools.product(tag_name, reduce_ops))
    n_steps = len(reduced_events[reduce_ops[0]][tag_name[0]])

    assert list(df_actual) == expected_cols, "Unexpected df columns"
    assert df_actual.shape == (n_steps, len(reduce_ops)), "Unexpected df shape"

    out_path = tbr.write_data_file(reduced_events, file_path, overwrite=True)

    stdout, stderr = capsys.readouterr()
    assert stderr == ""
    if verbose:
        assert f"Created new data file at {out_path!r}" in stdout
    else:
        assert stdout == ""


def test_write_data_file_with_bad_ext(
    reduced_events: dict[str, dict[str, pd.Series]], tmp_path: Path
) -> None:
    """write_data_file rejects unknown extensions before touching existing files."""
    out_path = f"{tmp_path}/foo.bad_ext"
    open(out_path, "w").close()
    with pytest.raises(ValueError, match="has unknown extension, should be one of"):
        tbr.write_data_file(reduced_events, out_path, overwrite=True)
    assert os.path.isfile(out_path)
