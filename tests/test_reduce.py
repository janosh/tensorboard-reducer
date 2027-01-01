"""Tests for reduce operations on TensorBoard scalar data."""

from __future__ import annotations

import pandas as pd
import pytest

from tensorboard_reducer import reduce_events
from tensorboard_reducer.reduce import REDUCE_OPS

EVENTS = {
    "loss": pd.DataFrame({"run_1": [1.0, 2.0], "run_2": [3.0, 8.0]}, index=[0, 5]),
    "acc": pd.DataFrame({"run_1": [0.5], "run_2": [0.5]}, index=[3]),
}
EXPECTED = {
    "mean": {"loss": [2, 5], "acc": [0.5]},
    "median": {"loss": [2, 5], "acc": [0.5]},
    "std": {"loss": [2**0.5, 18**0.5], "acc": [0]},
    "min": {"loss": [1, 2], "acc": [0.5]},
    "max": {"loss": [3, 8], "acc": [0.5]},
}


@pytest.mark.parametrize("verbose", [True, False])
@pytest.mark.parametrize("reduce_ops", ["mean", ["std"], tuple(EXPECTED)])
def test_reduce_events(
    *,
    reduce_ops: str | list[str] | tuple[str, ...],
    verbose: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Ops, given as string or sequence, reduce each tag across runs at each step."""
    reduced = reduce_events(EVENTS, reduce_ops, verbose=verbose)

    ops = [reduce_ops] if isinstance(reduce_ops, str) else list(reduce_ops)
    assert list(reduced) == ops
    for op in ops:
        assert list(reduced[op]) == list(EVENTS)
        for tag, series in reduced[op].items():
            expected = pd.Series(EXPECTED[op][tag], EVENTS[tag].index, dtype=float)
            pd.testing.assert_series_equal(series, expected, rtol=1e-15, atol=0)

    stdout, stderr = capsys.readouterr()
    summary = f"Reduced 2 scalars with {len(ops)} operations: ({', '.join(ops)})\n"
    assert stdout == (summary if verbose else "")
    assert stderr == ""


def test_reduce_events_all_ops() -> None:
    """Every supported op gives one number per step, others are rejected."""
    for op, by_tag in reduce_events(EVENTS, REDUCE_OPS).items():
        for tag, series in by_tag.items():
            assert list(series.index) == list(EVENTS[tag].index), op
            assert pd.api.types.is_numeric_dtype(series), op
    with pytest.raises(ValueError, match=r"Unknown unknown_ops=\['head', 'typo'\]"):
        reduce_events(EVENTS, ["mean", "head", "typo"])


def test_reduce_events_empty_input() -> None:
    """No tags reduce to no tags."""
    assert reduce_events({}, ["max", "min"]) == {"max": {}, "min": {}}
