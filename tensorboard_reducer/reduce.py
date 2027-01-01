"""Reduce TensorBoard scalar data across runs with pandas reductions."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd


REDUCE_OPS = (
    *("mean", "median", "std", "var", "sem", "min", "max", "sum", "prod"),
    *("count", "nunique", "quantile", "skew", "kurt"),
)


def reduce_events(
    events_dict: dict[str, pd.DataFrame],
    reduce_ops: str | Sequence[str],
    *,
    verbose: bool = False,
) -> dict[str, dict[str, pd.Series]]:
    """Reduce each tag's (n_steps, n_runs) DataFrame across runs.

    Args:
        events_dict (dict[str, pd.DataFrame]): Map from tags to DataFrames of shape
            (n_steps, n_runs), as returned by load_tb_events().
        reduce_ops (str | Sequence[str]): Names of pandas reductions, see REDUCE_OPS.
        verbose (bool, optional): Whether to print progress. Defaults to False.

    Returns:
        dict[str, dict[str, pd.Series]]: Reduced series of length n_steps keyed by op
            then tag, e.g. {"mean": {"loss": df.mean(axis=1)}, "std": {...}}.
    """
    if isinstance(reduce_ops, str):
        reduce_ops = [reduce_ops]
    if unknown_ops := [op for op in reduce_ops if op not in REDUCE_OPS]:
        raise ValueError(f"Unknown {unknown_ops=}, must be among {REDUCE_OPS}")
    reductions = {
        op: {tag: getattr(df, op)(axis=1) for tag, df in events_dict.items()}
        for op in reduce_ops
    }
    if verbose:
        print(
            f"Reduced {len(events_dict)} scalars with {len(reduce_ops)} operations:"
            f" ({', '.join(reduce_ops)})"
        )
    return reductions
