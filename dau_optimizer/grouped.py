"""One independent quadratic program per key, on arrays or in a Polars aggregation."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .golden import Solution
from .problems import QP
from .solver import DAU

if TYPE_CHECKING:
    import polars as pl

__all__ = ("GroupResult", "least_squares", "solve_expr", "solve_grouped")


@dataclass(frozen=True)
class GroupResult:
    """The solver status and the iterate, including residuals and overflow."""

    status: str
    solution: Solution


def least_squares(target: np.ndarray, *features: np.ndarray) -> QP:
    """Minimize half the mean squared error, omitting the constant term. No implicit intercept."""
    y = np.asarray(target, dtype=np.float64)
    if not features or y.ndim != 1 or not y.size or any(np.shape(x) != y.shape for x in features):
        raise ValueError("expected a nonempty target and at least one feature of the same length")
    design = np.column_stack(features).astype(np.float64, copy=False)
    if not np.isfinite(y).all() or not np.isfinite(design).all():
        raise ValueError("least squares requires finite observations")
    return QP(design.T @ design / len(y), -design.T @ y / len(y), np.empty((0, len(features))), np.empty(0), np.empty(0))


def _solve(solver: DAU, qp: QP) -> GroupResult:
    solution = solver.method.solve(qp)
    return GroupResult(solver.status(solution), solution)


def solve_grouped(
    keys: Iterable[Hashable], problem: Callable[..., QP], *columns: np.ndarray, solver: DAU | None = None, workers: int = 1
) -> dict[Hashable, GroupResult]:
    """Pass each key's columns to ``problem`` in input order. Return keys in first-seen order.

    Only independent groups may run concurrently. Each worker builds and solves
    one complete QP at a time, including all of its dependent iterations.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    groups: dict[Hashable, list[int]] = {}
    size = 0
    for index, key in enumerate(keys):
        if key is None or (isinstance(key, (float, np.floating)) and np.isnan(key)):
            raise ValueError("missing group key")
        groups.setdefault(key, []).append(index)
        size += 1
    if any(column.shape != (size,) for column in columns):
        raise ValueError("expected one-dimensional columns of the same length as keys")
    engine = solver if solver is not None else DAU()

    def solve(indices: list[int]) -> GroupResult:
        return _solve(engine, problem(*(column[indices] for column in columns)))

    if workers == 1:
        return {key: solve(indices) for key, indices in groups.items()}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(zip(groups, pool.map(solve, groups.values()), strict=True))


def solve_expr(problem: Callable[..., QP], *columns: str | pl.Expr, solver: DAU | None = None) -> pl.Expr:
    """Polars group aggregation returning a struct with decision vector x and status."""
    import polars as pl

    engine = solver if solver is not None else DAU()

    def solve(group: Sequence[pl.Series]):
        result = _solve(engine, problem(*(column.to_numpy() for column in group)))
        return {"x": None if result.solution.overflow else result.solution.x.tolist(), "status": result.status}

    dtype = pl.Struct({"x": pl.List(pl.Float64), "status": pl.String})
    return pl.map_groups(columns, solve, return_dtype=dtype, returns_scalar=True)
