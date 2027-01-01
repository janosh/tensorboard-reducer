"""Tests for writing reduced events and data files."""

from __future__ import annotations

import ast
import itertools
import os
import time
from typing import TYPE_CHECKING
from unittest import mock

import pandas as pd
import pytest
from tensorboard.backend.event_processing.event_file_loader import (
    LegacyEventFileLoader,
)

import tensorboard_reducer as tbr
from tensorboard_reducer import write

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
        assert df_read.iloc[:, 0].to_list() == pytest.approx(series, rel=1e-7, abs=0)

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


@pytest.mark.parametrize("kind", ["mixed dir", "file", "link"])
def test_write_tb_events_overwrite_refuses_foreign_paths(
    reduced_events: dict[str, dict[str, pd.Series]], tmp_path: Path, kind: str
) -> None:
    """Nothing is written or deleted if any output path exists or isn't ours."""
    out_dir = f"{tmp_path}/out"
    (mean_dir,) = tbr.write_tb_events({"mean": reduced_events["mean"]}, out_dir)
    mean_files = os.listdir(mean_dir)
    median_path = tmp_path / "out-median"
    if kind == "mixed dir":
        median_path.mkdir()
        for name in ("events.out.tfevents.0", "notes.txt"):
            (median_path / name).touch()
    elif kind == "file":
        median_path.touch()
    else:
        try:
            median_path.symlink_to(mean_dir, target_is_directory=True)
        except OSError:  # Windows only lets admins create links
            pytest.skip("can't create symlinks")

    reduced = dict.fromkeys(("max", "mean", "median"), reduced_events["mean"])
    before = sorted(str(path) for path in tmp_path.rglob("*"))
    for overwrite, error, message in (
        (False, FileExistsError, "already exists, pass overwrite=True"),
        (True, ValueError, "does not look like it was written by this"),
    ):
        with pytest.raises(error, match=message):
            tbr.write_tb_events(reduced, out_dir, overwrite=overwrite)
        assert sorted(str(path) for path in tmp_path.rglob("*")) == before
        assert os.listdir(mean_dir) == mean_files


def test_write_tb_events_keeps_old_runs_on_error(tmp_path: Path) -> None:
    """Existing runs are only replaced once all new ones are complete."""
    old, new = (
        {op: {"a": pd.Series([value])} for op in ("max", "min")} for value in (1.0, 2.0)
    )
    dirs = tbr.write_tb_events(old, f"{tmp_path}/new-dir/out")
    new["min"]["a"] = pd.Series(["not a number"])
    with pytest.raises(ValueError, match="could not convert string to float"):
        tbr.write_tb_events(new, f"{tmp_path}/new-dir/out", overwrite=True)
    assert sorted(os.listdir(tmp_path / "new-dir")) == ["out-max", "out-min"]
    assert tbr.load_tb_events(dirs)["a"].to_numpy().tolist() == [[1, 1]]


def test_write_keeps_output_created_meanwhile(tmp_path: Path) -> None:
    """Without overwrite, output another process wrote in the meantime is kept."""
    reduced = {"mean": {"a": pd.Series([1.0])}}
    run_dir, csv_path = f"{tmp_path}/out-mean", f"{tmp_path}/out.csv"

    def other_process_writes_run(*_args: object) -> None:
        os.mkdir(run_dir)
        open(f"{run_dir}/events.out.other", "w", encoding="utf-8").close()

    def other_process_writes_csv(*_args: object) -> None:
        with open(csv_path, "w", encoding="utf-8") as file:
            file.write("other")

    with (
        mock.patch.object(write, "_write_run", side_effect=other_process_writes_run),
        pytest.raises(OSError, match="out-mean"),
    ):
        tbr.write_tb_events(reduced, f"{tmp_path}/out")
    with (
        mock.patch.object(pd.DataFrame, "to_csv", other_process_writes_csv),
        pytest.raises(FileExistsError, match="already exists"),
    ):
        tbr.write_data_file(reduced, csv_path)
    assert os.listdir(run_dir) == ["events.out.other"]
    assert sorted(os.listdir(tmp_path)) == ["out-mean", "out.csv"]
    with open(csv_path, encoding="utf-8") as file:
        assert file.read() == "other"


def test_write_tb_events_without_runs(tmp_path: Path) -> None:
    """Nothing to write writes nothing."""
    assert tbr.write_tb_events({}, f"{tmp_path}/out") == []
    assert os.listdir(tmp_path) == []


def test_write_tb_events_readable_by_tensorboard(tmp_path: Path) -> None:
    """TensorBoard's own loader reads the written events, including their times."""
    (run_dir,) = tbr.write_tb_events(
        {"mean": {"a": pd.Series({3: 0.5})}}, f"{tmp_path}/"
    )
    assert run_dir == f"{tmp_path}/mean"
    (file_name,) = os.listdir(run_dir)
    version, event = LegacyEventFileLoader(f"{run_dir}/{file_name}").Load()
    assert version.file_version == "brain.Event:2"
    assert abs(event.wall_time - time.time()) < 60
    assert event.step == 3
    assert [(val.tag, val.simple_value) for val in event.summary.value] == [("a", 0.5)]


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


@pytest.mark.parametrize("extension", [".csv", ".JSON", ".json.tar.gz", ".json.xz"])
def test_write_data_file_small_values(extension: str, tmp_path: Path) -> None:
    """Values far below 1 like learning rates aren't rounded to 0."""
    learning_rates = pd.Series([1.23456789e-7, 3.21e-13], index=[0, 1])
    out_path = f"{tmp_path}/lr{extension}"
    tbr.write_data_file({"mean": {"lr": learning_rates}}, out_path)
    df_read = (
        pd.read_csv(out_path, header=[0, 1], index_col=0)
        if extension == ".csv"
        else pd.read_json(out_path)
    )
    assert df_read.iloc[:, 0].to_list() == pytest.approx(
        learning_rates, rel=1e-3, abs=0
    )


@pytest.mark.parametrize("name", ["foo.bad_ext", "my.csv_runs", "foo.xlsx.gz"])
def test_write_data_file_with_bad_ext(
    reduced_events: dict[str, dict[str, pd.Series]], name: str, tmp_path: Path
) -> None:
    """write_data_file rejects unknown extensions before touching existing files."""
    out_path = f"{tmp_path}/{name}"
    open(out_path, "w", encoding="utf-8").close()
    with pytest.raises(ValueError, match="has unknown extension, should be one of"):
        tbr.write_data_file(reduced_events, out_path, overwrite=True)
    assert os.path.isfile(out_path)


def test_write_data_file_keeps_old_file_on_error(
    reduced_events: dict[str, dict[str, pd.Series]], tmp_path: Path
) -> None:
    """An existing file is only replaced once the new one is complete."""
    out_path = tmp_path / "out.csv"
    out_path.write_text("old", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already exists, pass overwrite=True"):
        tbr.write_data_file(reduced_events, str(out_path))
    with (
        mock.patch.object(pd.DataFrame, "to_csv", side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        tbr.write_data_file(reduced_events, str(out_path), overwrite=True)
    assert out_path.read_text(encoding="utf-8") == "old"
    assert os.listdir(tmp_path) == ["out.csv"]

    # directories are never replaced by files
    out_path.unlink()
    out_path.mkdir()
    with pytest.raises(OSError, match=r"out\.csv"):
        tbr.write_data_file(reduced_events, str(out_path), overwrite=True)
