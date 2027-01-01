"""Tests for the CLI entry point."""

from __future__ import annotations

import os
import sys
from glob import glob
from typing import TYPE_CHECKING
from unittest import mock

import pandas as pd
import pytest

import tensorboard_reducer as tbr

if TYPE_CHECKING:
    from pathlib import Path

strict_runs = sorted(glob("tests/runs/strict/run_*"))
lax_runs = sorted(glob("tests/runs/lax/run_*"))


@pytest.mark.parametrize("overwrite_flag", ["--overwrite", "-f"])
@pytest.mark.parametrize("out_path_flag", ["--outpath", "-o"])
def test_main_overwrite(
    tmp_path: Path, out_path_flag: str, overwrite_flag: str
) -> None:
    """CLI averages runs by default and only replaces output if told to."""
    out_args = [out_path_flag, f"{tmp_path}/out"]
    assert tbr.main([strict_runs[0], *out_args]) == 0
    assert os.listdir(tmp_path) == ["out-mean"]

    with pytest.raises(FileExistsError):
        tbr.main([*strict_runs, *out_args])
    for runs, mean in ((strict_runs[:1], 1.488), (strict_runs, 2.476)):
        assert tbr.main([*runs, *out_args, overwrite_flag]) == 0
        df_mean = tbr.load_tb_events(f"{tmp_path}/out-mean")["strict/foo"]
        assert df_mean.mean().to_list() == pytest.approx([mean], abs=1e-3)


@pytest.mark.parametrize("extension", [".csv", ".json.gz"])
@pytest.mark.parametrize("reduce_ops_flag", ["--reduce-ops", "-r"])
def test_main_data_file(tmp_path: Path, extension: str, reduce_ops_flag: str) -> None:
    """CLI writes data file paths as one file, not as TensorBoard runs."""
    out_path = f"{tmp_path}/new-dir/lax{extension}"
    flags = ["--tags", "lax/foo", "--interpolate-steps", reduce_ops_flag, "mean, std"]
    tbr.main([*lax_runs, "-o", out_path, *flags])

    assert os.listdir(f"{tmp_path}/new-dir") == [f"lax{extension}"]
    df_out = (
        pd.read_csv(out_path, header=[0, 1], index_col=0)
        if extension == ".csv"
        else pd.read_json(out_path)
    )
    assert df_out.shape == (110, 2)
    assert df_out.notna().all(axis=None)


def test_main_passes_flags_to_loader(tmp_path: Path) -> None:
    """Every loading flag reaches load_tb_events."""
    defaults = {
        "tags": None,
        "strict_tags": True,
        "strict_steps": True,
        "handle_dup_steps": None,
        "min_runs_per_step": None,
        "interpolate_steps": False,
        "n_procs": 1,
        "verbose": False,
    }
    flags = [
        *("--tags", "a,b", "--lax-tags", "--lax-steps", "--interpolate-steps"),
        *("--handle-dup-steps", "keep-last", "--min-runs-per-step", "2"),
        *("--n-procs", "3", "--verbose"),
    ]
    changed = {
        "tags": ["a", "b"],
        "strict_tags": False,
        "strict_steps": False,
        "handle_dup_steps": "keep-last",
        "min_runs_per_step": 2,
        "interpolate_steps": True,
        "n_procs": 3,
        "verbose": True,
    }
    events_dict = {"a": pd.DataFrame({"run": [1.0]})}
    # tbr.main is the function, which shadows its module of the same name
    with mock.patch.object(
        sys.modules["tensorboard_reducer.main"],
        "load_tb_events",
        return_value=events_dict,
    ) as load_mock:
        for idx, (args, kwargs) in enumerate((([], defaults), (flags, changed))):
            tbr.main(["in", "-o", f"{tmp_path}/{idx}", *args])
            load_mock.assert_called_with(["in"], **kwargs)


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        ([], "the following arguments are required: -o/--outpath"),
        (["-o", "out", "-r", "mean, typo"], "unknown reduce ops ['typo'], choose from"),
        (["-o", "out", "-t", "loss,"], "empty item in comma-separated list 'loss,'"),
    ],
)
def test_main_usage_errors(
    flags: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI exits with a usage error before loading anything."""
    with pytest.raises(SystemExit) as exc_info:
        tbr.main(["missing-run", *flags])
    assert exc_info.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("arg", ["-v", "--version"])
def test_main_report_version(capsys: pytest.CaptureFixture[str], arg: str) -> None:
    """CLI prints the installed version."""
    with pytest.raises(SystemExit) as exc_info:
        tbr.main([arg])
    assert exc_info.value.code == 0
    stdout, stderr = capsys.readouterr()
    assert stdout == f"tb-reducer v{tbr.__version__}\n"
    assert stderr == ""
