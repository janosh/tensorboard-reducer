"""Tests for loading TensorBoard event files."""

from __future__ import annotations

import os
from glob import glob
from typing import TYPE_CHECKING

import pandas as pd
import pytest

from tensorboard_reducer import load_tb_events, write_tb_events

if TYPE_CHECKING:
    from pathlib import Path

lax_runs = glob("tests/runs/lax/run_*")
dup_steps_runs = glob("tests/runs/duplicate_steps/run_*")


@pytest.mark.parametrize("verbose", [True, False])
def test_load_tb_events_strict(
    *, verbose: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    """Strict runs load as one DataFrame per tag with one column per run."""
    strict_runs = sorted(glob("tests/runs/strict/run_*"))
    events_dict = load_tb_events(strict_runs, verbose=verbose)

    assert list(events_dict) == ["strict/foo"]
    df_foo = events_dict["strict/foo"]
    assert df_foo.shape == (100, 3)
    assert list(df_foo) == strict_runs
    assert df_foo.index.name == "step"
    assert list(df_foo.index[:3]) == [0, 5, 10]
    assert df_foo.mean().to_list() == pytest.approx([1.488, 2.459, 3.481], abs=1e-3)

    stdout, stderr = capsys.readouterr()
    if verbose:
        assert stdout == "Loaded 3 TensorBoard runs with 1 tags\n"
        assert "Loading runs: 100%" in stderr
    else:
        assert stdout == stderr == ""


def test_load_tb_events_single_file_and_long_runs(tmp_path: Path) -> None:
    """Event files load directly and runs longer than 10k steps aren't subsampled."""
    n_steps = 12_345
    write_tb_events(
        {"run": {"long/tag": pd.Series(range(n_steps), dtype=float)}}, f"{tmp_path}/"
    )
    (event_file,) = glob(f"{tmp_path}/run/*tfevents*")

    for path in (f"{tmp_path}/run", event_file):
        df_long = load_tb_events([path])["long/tag"]
        assert df_long.shape == (n_steps, 1)
        assert (
            df_long.index.to_list() == df_long[path].to_list() == list(range(n_steps))
        )


def test_load_tb_events_no_scalars(tmp_path: Path) -> None:
    """Directories without event files raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="Got 1 input directories but no"):
        load_tb_events([str(tmp_path)])


def test_load_tb_events_lax_tags() -> None:
    """load_tb_events raises on unequal step counts unless strict_steps=False."""
    with pytest.raises(ValueError, match="Unequal number of steps"):
        load_tb_events(lax_runs, strict_tags=False)


def test_load_tb_events_lax_steps() -> None:
    """load_tb_events raises on differing tag sets unless strict_tags=False."""
    with pytest.raises(ValueError, match="Some tags are in some logs but not others"):
        load_tb_events(lax_runs, strict_steps=False)


def test_load_tb_events_lax_tags_and_steps() -> None:
    """Lax tags and steps load runs with differing tag sets and step counts."""
    events_dict = load_tb_events(lax_runs, strict_tags=False, strict_steps=False)

    tags_list = ["lax/bar_1", "lax/bar_2", "lax/bar_3", "lax/bar_4", "lax/foo"]
    assert sorted(events_dict) == tags_list

    df_lens = [110, 110, 110, 120, 130]
    assert sorted(len(df) for df in events_dict.values()) == df_lens, (
        "Unexpected dataframe lengths"
    )


def test_load_tb_events_handle_dup_steps() -> None:
    """Duplicate steps (multiple values per tag and step) obey handle_dup_steps."""
    with pytest.raises(ValueError, match="contains duplicate steps"):
        load_tb_events(dup_steps_runs)

    kept_first_dups = load_tb_events(dup_steps_runs, handle_dup_steps="keep-first")
    kept_last_dups = load_tb_events(dup_steps_runs, handle_dup_steps="keep-last")
    mean_dups = load_tb_events(dup_steps_runs, handle_dup_steps="mean")

    assert list(kept_first_dups) == list(kept_last_dups) == list(mean_dups), (
        "key mismatch between first, last and mean duplicate handling"
    )

    df_first, df_last, df_mean = (
        dic["dup_steps/foo"] for dic in [kept_first_dups, kept_last_dups, mean_dups]
    )

    # taking the average of keeping first and last duplicates should give same result
    # as taking the mean of duplicate steps
    pd.testing.assert_frame_equal((df_first + df_last) / 2, df_mean)


def test_load_tb_events_min_runs_per_step() -> None:
    """min_runs_per_step drops steps logged by fewer runs than the threshold."""
    events_dict = load_tb_events(
        lax_runs,
        strict_steps=False,
        strict_tags=False,
        min_runs_per_step=10,
    )

    # no step has recordings from 10 runs so all dataframes should have 0 length
    assert sum(len(df) for df in events_dict.values()) == 0, (
        "Unexpected non-zero dataframe length for min runs to keep steps=10"
    )

    events_dict = load_tb_events(
        lax_runs,
        strict_steps=False,
        strict_tags=False,
        min_runs_per_step=3,
    )

    # only 1 tag (lax/foo) has recordings from 3 separate runs, lax/bar_1-4 have less
    min_3_lens = [0, 0, 0, 0, 110]
    assert sorted(len(df) for df in events_dict.values()) == min_3_lens, (
        "Unexpected dataframe lengths for min runs to keep steps=3"
    )

    events_dict = load_tb_events(
        lax_runs,
        strict_steps=False,
        strict_tags=False,
        min_runs_per_step=2,
    )

    # 3 tags (lax/foo, lax/bar_2+3) have recordings from at least 2 runs,
    # lax/bar_1+4 have less
    min_2_lens = [0, 0, 110, 120, 120]
    assert (sorted(len(df) for df in events_dict.values())) == min_2_lens, (
        "Unexpected dataframe length for min runs to keep steps=2"
    )


def test_load_tb_events_different_steps(tmp_path: Path) -> None:
    """Runs that log at different steps can be interpolated and come out sorted."""
    nan = float("nan")
    runs = {
        "1": {"loss": pd.Series({0: 0.0, 10: 10.0, 40: 40.0})},
        "2": {"loss": pd.Series({5: 50.0, 10: 100.0, 20: 200.0, 60: 600.0})},
    }
    dirs = write_tb_events(runs, f"{tmp_path}/")

    df_lax = load_tb_events(dirs, strict_steps=False)["loss"]
    assert df_lax.index.to_list() == [10]

    # all steps between the later first and earlier last step of both runs
    df_interp = load_tb_events(dirs, interpolate_steps=True)["loss"]
    expected = pd.DataFrame(
        {dirs[0]: [5.0, 10, 20, 40], dirs[1]: [50.0, 100, 200, 400]},
        index=pd.Index([5, 10, 20, 40], name="step"),
    )
    pd.testing.assert_frame_equal(df_interp, expected)

    # min_runs_per_step=1 keeps the steps only one run spans, without extrapolating
    steps = [0, 5, 10, 20, 40, 60]
    for interpolate_steps, run_1 in (
        (False, [0, nan, 10, nan, 40, nan]),
        (True, [0, 5, 10, 20, 40, nan]),
    ):
        df_any = load_tb_events(
            dirs,
            strict_steps=False,
            min_runs_per_step=1,
            interpolate_steps=interpolate_steps,
        )["loss"]
        assert df_any.index.to_list() == steps
        assert df_any[dirs[0]].to_list() == pytest.approx(run_1, nan_ok=True)


def test_load_tb_events_tags() -> None:
    """Only requested tags are loaded, in the requested order."""
    tags = ["lax/foo", "lax/bar_1"]
    events_dict = load_tb_events(
        lax_runs, tags=tags, strict_tags=False, strict_steps=False
    )
    assert list(events_dict) == tags

    # tags missing from some runs only matter if requested
    assert list(load_tb_events(lax_runs, tags="lax/foo", strict_steps=False)) == [
        "lax/foo"
    ]
    with pytest.raises(ValueError, match="Some tags are in some logs but not others"):
        load_tb_events(lax_runs, tags=tags, strict_steps=False)

    with pytest.raises(ValueError, match="Tags not found in any run: typo"):
        load_tb_events(lax_runs, tags=["lax/foo", "typo"], strict_tags=False)


def test_load_tb_events_n_procs() -> None:
    """Loading with several processes gives the same result as with one."""
    strict_runs = sorted(glob("tests/runs/strict/run_*"))
    serial, parallel = (load_tb_events(strict_runs, n_procs=n) for n in (1, 2))
    assert list(serial) == list(parallel)
    for tag, df_tag in serial.items():
        pd.testing.assert_frame_equal(df_tag, parallel[tag])


def test_load_tb_events_damaged_files(tmp_path: Path) -> None:
    """An incomplete last event is skipped, a corrupted file raises."""
    write_tb_events({"run": {"loss": pd.Series([1.0, 2.0, 3.0])}}, f"{tmp_path}/")
    (event_file,) = glob(f"{tmp_path}/run/*tfevents*")
    os.truncate(event_file, os.path.getsize(event_file) - 1)
    assert load_tb_events([event_file])["loss"][event_file].to_list() == [1, 2]

    with open(event_file, "r+b") as file:
        file.write(b"\xff")
    with pytest.raises(ValueError, match="Corrupted event file"):
        load_tb_events([event_file])


def test_load_tb_events_invalid_inputs() -> None:
    """Test load_tb_events raises for invalid inputs."""
    # ValueError when given empty list of input directories
    with pytest.raises(
        ValueError, match="Expected non-empty list of input directories"
    ):
        load_tb_events([])

    # ValueError when given invalid handle_dup_steps value
    with pytest.raises(ValueError, match="unexpected handle_dup_steps="):
        load_tb_events(glob("tests/runs/strict/run_*"), handle_dup_steps="invalid")  # ty: ignore[invalid-argument-type]

    with pytest.raises(ValueError, match="Expected positive integer, got n_procs=0"):
        load_tb_events(lax_runs, n_procs=0)

    # ValueError when given invalid min_runs_per_step value
    for r_min in (0, -1):
        with pytest.raises(ValueError, match="Expected positive integer or None"):
            load_tb_events(
                lax_runs, strict_steps=False, strict_tags=False, min_runs_per_step=r_min
            )
