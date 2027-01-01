"""Tests for loading TensorBoard event files."""

from __future__ import annotations

import os
import re
from glob import glob
from typing import TYPE_CHECKING
from unittest import mock

import pandas as pd
import pytest
from tensorboard.compat.proto.event_pb2 import Event  # ty: ignore[missing-module-member]
from tensorboard.plugins.scalar.summary_v2 import scalar_pb
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from tensorboard_reducer import load, load_tb_events, write_tb_events

if TYPE_CHECKING:
    from pathlib import Path

lax_runs = glob("tests/runs/lax/run_*")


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
    """Runs without event files or scalars raise, also if runs may have other tags."""
    strict_runs = glob("tests/runs/strict/run_*")
    (tmp_path / "notes.txt").touch()
    for path in (str(tmp_path), f"{tmp_path}/typo"):
        with pytest.raises(FileNotFoundError, match="No TensorBoard event files dire"):
            load_tb_events([*strict_runs, path], strict_tags=False)

    (tmp_path / "events.out.tfevents.0").touch()
    with pytest.raises(FileNotFoundError, match="Got 1 input directories but no scala"):
        load_tb_events(str(tmp_path))


def test_load_tb_events_tensorflow_2(tmp_path: Path) -> None:
    """Scalars stored as tensors load, also if only the first one says it's a scalar."""
    for step, loss in enumerate([0.5, 0.25]):
        summary = scalar_pb("loss", loss)
        text = summary.value.add()
        text.CopyFrom(summary.value[0])
        text.tag = "text"
        text.metadata.plugin_data.plugin_name = "text"
        if step == 1:
            summary.value[0].ClearField("metadata")
        # one file per step
        writer = EventFileWriter(str(tmp_path), filename_suffix=f".{step}")
        writer.add_event(Event(step=step, summary=summary))
        writer.close()
    events_dict = load_tb_events([str(tmp_path)])
    assert list(events_dict) == ["loss"]
    assert events_dict["loss"][str(tmp_path)].to_dict() == {0: 0.5, 1: 0.25}


def test_load_tb_events_resumed_run(tmp_path: Path) -> None:
    """A run's event files are read in order, repeated steps reduced, steps sorted."""
    run_dir = f"{tmp_path}/run[1]"  # brackets are special in globs
    parts = ({2: 1.0, 0: 5.0}, {2: 2.0, 1: 7.0}, {2: 6.0})
    for idx, part in enumerate(parts):
        (part_dir,) = write_tb_events({str(idx): {"loss": pd.Series(part)}}, run_dir)
        (event_file,) = os.listdir(part_dir)
        os.makedirs(run_dir, exist_ok=True)
        os.rename(f"{part_dir}/{event_file}", f"{run_dir}/{idx}.tfevents")
    (tmp_path / "run[1]" / "config.yml").write_text("lr: 1", encoding="utf-8")

    with pytest.raises(ValueError, match=r"Tag 'loss' from run .* duplicate steps"):
        load_tb_events(run_dir)
    for handle_dup_steps, expected in (
        ("keep-first", 1),
        ("keep-last", 6),
        ("mean", 3),
    ):
        df_loss = load_tb_events(run_dir, handle_dup_steps=handle_dup_steps)["loss"]
        assert list(df_loss[run_dir].items()) == [(0, 5), (1, 7), (2, expected)]

    # runs may log the same steps in different order
    other_dirs = write_tb_events({"other": {"loss": pd.Series([1.0] * 3)}}, run_dir)
    both_dirs = [run_dir, *other_dirs]
    df_both = load_tb_events(both_dirs, handle_dup_steps="keep-first")["loss"]
    assert df_both.index.to_list() == [0, 1, 2]


def test_load_tb_events_lax_tags() -> None:
    """load_tb_events raises on unequal step counts unless strict_steps=False."""
    with pytest.raises(ValueError, match="at different steps"):
        load_tb_events(lax_runs, strict_tags=False)


def test_load_tb_events_lax_steps() -> None:
    """load_tb_events raises on differing tag sets unless strict_tags=False."""
    run_1, run_2, _ = sorted(lax_runs)
    report = f"{run_1} missing tags: lax/bar_3\n- {run_2} missing tags: lax/bar_1\n"
    with pytest.raises(ValueError, match=re.escape(f"not others:\n- {report}")):
        load_tb_events([run_1, run_2], strict_steps=False)


def test_load_tb_events_lax_tags_and_steps() -> None:
    """Lax tags and steps load runs with differing tag sets and step counts."""
    events_dict = load_tb_events(lax_runs, strict_tags=False, strict_steps=False)

    tags_list = ["lax/bar_1", "lax/bar_2", "lax/bar_3", "lax/bar_4", "lax/foo"]
    assert sorted(events_dict) == tags_list

    df_lens = [110, 110, 110, 120, 130]
    assert sorted(len(df) for df in events_dict.values()) == df_lens, (
        "Unexpected dataframe lengths"
    )


def test_load_tb_events_min_runs_per_step() -> None:
    """Steps and tags recorded by fewer than min_runs_per_step runs are dropped."""
    for min_runs, expected in (
        (1, {"foo": 130, "bar_1": 110, "bar_2": 120, "bar_3": 130, "bar_4": 130}),
        (2, {"foo": 120, "bar_2": 110, "bar_3": 120}),
        (3, {"foo": 110}),
    ):
        events_dict = load_tb_events(
            lax_runs, strict_steps=False, strict_tags=False, min_runs_per_step=min_runs
        )
        n_steps = {tag.removeprefix("lax/"): len(df) for tag, df in events_dict.items()}
        assert n_steps == expected

    with pytest.raises(ValueError, match="No tag was recorded by at least min_runs_pe"):
        load_tb_events(
            lax_runs, strict_steps=False, strict_tags=False, min_runs_per_step=4
        )


def test_load_tb_events_nan(tmp_path: Path) -> None:
    """Logged NaNs count as recorded and are never interpolated."""
    nan = float("nan")
    runs = {
        "1": {"loss": pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])},
        "2": {"loss": pd.Series([1.0, nan, 3.0, nan, nan])},
    }
    dirs = write_tb_events(runs, f"{tmp_path}/")
    df_strict = load_tb_events(dirs)["loss"]
    assert df_strict[dirs[1]].to_list() == pytest.approx(runs["2"]["loss"], nan_ok=True)
    for min_runs in (None, 2):
        for interpolate_steps in (True, False):
            df_loss = load_tb_events(
                dirs, interpolate_steps=interpolate_steps, min_runs_per_step=min_runs
            )["loss"]
            pd.testing.assert_frame_equal(df_loss, df_strict)


def test_load_tb_events_different_steps(tmp_path: Path) -> None:
    """Runs that log at different steps can be interpolated and come out sorted."""
    nan = float("nan")
    runs = {
        "1": {"loss": pd.Series({0: 0.0, 10: 10.0, 40: 40.0})},
        "2": {"loss": pd.Series({5: 50.0, 10: 100.0, 20: 200.0, 60: 600.0})},
    }
    dirs = write_tb_events(runs, f"{tmp_path}/")
    shifted = write_tb_events(
        {"3": {"loss": pd.Series([1.0, 2.0, 3.0])}}, f"{tmp_path}/"
    )

    # equal numbers of steps don't count as equal steps
    with pytest.raises(ValueError, match=r"'loss' at different steps .*\[3, 3\]"):
        load_tb_events([dirs[0], *shifted], min_runs_per_step=1)

    df_lax = load_tb_events(dirs, strict_steps=False)["loss"]
    assert df_lax.index.to_list() == [10]

    with pytest.raises(ValueError, match="Not a single step of tag 'loss'"):
        load_tb_events([dirs[1], *shifted], strict_steps=False)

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
    tags = ["lax/bar_1", "lax/foo"]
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
    with mock.patch.object(
        load, "ProcessPoolExecutor", wraps=load.ProcessPoolExecutor
    ) as pool:
        serial = load_tb_events(strict_runs)
        pool.assert_not_called()
        parallel = load_tb_events(strict_runs, n_procs=2)
        assert pool.call_args.args == (2,)
    assert list(serial) == list(parallel)
    for tag, df_tag in serial.items():
        pd.testing.assert_frame_equal(df_tag, parallel[tag])


def test_load_tb_events_damaged_files(tmp_path: Path) -> None:
    """Files may end in zeros or an incomplete event, flipped bits raise."""
    write_tb_events({"run": {"loss": pd.Series([1.0, 2.0, 3.0])}}, f"{tmp_path}/")
    (event_file,) = glob(f"{tmp_path}/run/*tfevents*")
    with open(event_file, "rb") as file:
        content = file.read()

    for damaged, expected in (
        (content[:-1], [1, 2]),
        (content[:-20], [1, 2]),
        (content + b"\0" * 100, [1, 2, 3]),
    ):
        with open(event_file, "wb") as file:
            file.write(damaged)
        assert load_tb_events(event_file)["loss"][event_file].to_list() == expected

    # in the first record's length, making it exceed the file, and in the last value
    for idx in (1, len(content) - 5):
        flipped = bytes([content[idx] ^ 1])
        with open(event_file, "wb") as file:
            file.write(content[:idx] + flipped + content[idx + 1 :])
        with pytest.raises(
            ValueError, match=re.escape(f"Corrupted event file '{event_file}'")
        ):
            load_tb_events(event_file)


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

    for n_procs in (0, 1.5):
        match = f"Expected positive integer, got {n_procs=}"
        with pytest.raises(ValueError, match=match):
            load_tb_events(lax_runs, n_procs=n_procs)  # ty: ignore[invalid-argument-type]

    # ValueError when given invalid min_runs_per_step value
    for r_min in (0, -1):
        with pytest.raises(ValueError, match=f"got min_runs_per_step={r_min}"):
            load_tb_events(
                lax_runs, strict_steps=False, strict_tags=False, min_runs_per_step=r_min
            )
