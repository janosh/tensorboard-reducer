"""Tests for the CLI entry point."""

from __future__ import annotations

import os
from glob import glob
from typing import TYPE_CHECKING

import pandas as pd
import pytest

from tensorboard_reducer import main

if TYPE_CHECKING:
    from pathlib import Path


strict_runs = glob("tests/runs/strict/run_*")

lax_runs = glob("tests/runs/lax/run_*")


@pytest.mark.parametrize("out_path_flag", ["--outpath", "-o"])
def test_main(tmp_path: Path, out_path_flag: str) -> None:
    """Test main()."""
    main([*strict_runs, out_path_flag, f"{tmp_path}/strict"])

    # make sure reduction fails if output dir already exists
    with pytest.raises(FileExistsError):
        main([*strict_runs, out_path_flag, f"{tmp_path}/strict"])


@pytest.mark.parametrize("overwrite_flag", ["--overwrite", "-f"])
def test_main_overwrite(tmp_path: Path, overwrite_flag: str) -> None:
    """CLI accepts both overwrite flag spellings."""
    main([*strict_runs, "-o", f"{tmp_path}/strict", overwrite_flag])


@pytest.mark.parametrize("reduce_ops_flag", ["--reduce-ops", "-r"])
def test_main_multi_reduce(tmp_path: Path, reduce_ops_flag: str) -> None:
    """CLI writes one out_dir per reduce op (two for std)."""
    reduce_ops = sorted(["mean", "std", "min", "max"])
    out_dir = f"{tmp_path}{os.path.sep}strict"

    main([*strict_runs, "-o", out_dir, "-f", reduce_ops_flag, ",".join(reduce_ops)])

    # make sure all out_dirs were created
    for op in reduce_ops:
        if op == "std":
            continue
        assert os.path.isdir(f"{out_dir}-{op}"), f"couldn't find {op} reduction out_dir"
    if "std" in reduce_ops:
        assert os.path.isdir(f"{out_dir}-mean+std"), (
            "couldn't find mean+std reduction out_dir"
        )
        assert os.path.isdir(f"{out_dir}-mean-std"), (
            "couldn't find mean-std reduction out_dir"
        )


def test_main_lax(tmp_path: Path) -> None:
    """CLI only accepts lax runs when both --lax-tags and --lax-steps are set."""
    out_dir = f"{tmp_path}{os.path.sep}lax"
    with pytest.raises(ValueError, match="Some tags are in some logs but not others"):
        main([*lax_runs, "-o", out_dir])

    with pytest.raises(ValueError, match="Unequal number of steps "):
        main([*lax_runs, "-o", out_dir, "--lax-tags"])

    with pytest.raises(ValueError, match="Some tags are in some logs but not others"):
        main([*lax_runs, "-o", out_dir, "--lax-steps"])

    main([*lax_runs, "-o", out_dir, "--lax-tags", "--lax-steps"])

    # make sure out_dir was created
    assert os.path.isdir(f"{out_dir}-mean")


@pytest.mark.parametrize("extension", [".csv", ".json.gz"])
def test_main_lax_data_file_output(tmp_path: Path, extension: str) -> None:
    """CLI writes data file paths as one file, not as TensorBoard runs."""
    out_file = f"{tmp_path}/lax{extension}"

    main([*lax_runs, "-o", out_file, "--lax-tags", "--lax-steps", "-r", "mean,std"])

    assert os.listdir(tmp_path) == [f"lax{extension}"]


def test_main_tags_interpolate_n_procs(tmp_path: Path) -> None:
    """CLI passes --tags, --interpolate-steps and --n-procs on to the loader."""
    out_file = f"{tmp_path}/lax.csv"
    flags = ["--tags", "lax/foo", "--interpolate-steps", "--n-procs", "2"]
    main([*lax_runs, "-o", out_file, *flags])

    df_out = pd.read_csv(out_file, header=[0, 1], index_col=0)
    assert list(df_out) == [("lax/foo", "mean")]
    assert df_out.notna().all(axis=None)


def test_main_requires_outpath(capsys: pytest.CaptureFixture[str]) -> None:
    """CLI exits with a usage error when -o/--outpath is missing."""
    with pytest.raises(SystemExit) as exc_info:
        main(strict_runs)
    assert exc_info.value.code == 2
    assert (
        "the following arguments are required: -o/--outpath" in capsys.readouterr().err
    )


@pytest.mark.parametrize("arg", ["-v", "--version"])
def test_main_report_version(capsys: pytest.CaptureFixture[str], arg: str) -> None:
    """Test CLI version flag."""
    with pytest.raises(SystemExit) as exc_info:
        main([arg])

    assert isinstance(exc_info.value, SystemExit)
    assert exc_info.value.code == 0

    stdout, stderr = capsys.readouterr()

    assert stdout.startswith("TensorBoard Reducer v")
    assert stderr == ""
