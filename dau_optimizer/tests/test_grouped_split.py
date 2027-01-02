import subprocess
import sys

import cvxpy as cp
import numpy as np
import pytest
from dau_scheduler import Posture, SplitError, WorkSplit

from dau_optimizer import DAU, least_squares, solve_grouped, solve_grouped_split


def _split(share: float) -> WorkSplit:
    return WorkSplit(posture=Posture.COLLABORATIVE, device_share=share, rationale="test")


def _interleaved(sizes, seed=0):
    """Observations of len(sizes) groups, interleaved at random, with keys first seen in a shuffled order."""
    rng = np.random.default_rng(seed)
    labels = [f"g{i}" for i in range(len(sizes))]
    keys = np.array([label for label, size in zip(labels, sizes, strict=True) for _ in range(size)], dtype=object)
    keys = keys[rng.permutation(len(keys))]
    x = rng.uniform(1, 2, len(keys))
    y = 3 * x + rng.normal(0, 0.1, len(keys))
    return keys, y, x


def _same(result, expected):
    assert result.status == expected.status
    np.testing.assert_array_equal(result.solution.x_raw, expected.solution.x_raw)
    np.testing.assert_array_equal(result.solution.x, expected.solution.x)
    np.testing.assert_array_equal(result.solution.y, expected.solution.y)
    assert result.solution.objective == expected.solution.objective
    assert result.solution.primal_residual == expected.solution.primal_residual
    assert result.solution.dual_residual == expected.solution.dual_residual
    assert result.solution.overflow == expected.solution.overflow
    assert result.solution.iterations == expected.solution.iterations


def test_leading_groups_go_whole_to_the_device_solver_and_keys_keep_first_seen_order():
    sizes = [3, 9, 1, 6, 4, 11]
    keys, y, x = _interleaved(sizes)
    seen = list(dict.fromkeys(keys))
    received = []

    def problem(y, x):
        received.append((y, x))
        return least_squares(y, x)

    device, host = DAU(iterations=7), DAU(iterations=300)
    results = solve_grouped_split(keys, problem, y, x, split=_split(0.5), host=host, device=device)
    assert list(results) == seen
    assert sorted(len(y) for y, _x in received) == sorted(sizes)
    for y_group, x_group in received:
        key = next(k for k in seen if np.array_equal(y[keys == k], y_group))
        np.testing.assert_array_equal(x[keys == key], x_group)
    on_device = solve_grouped(keys, least_squares, y, x, solver=device)
    on_host = solve_grouped(keys, least_squares, y, x, solver=host)
    for index, key in enumerate(seen):
        _same(results[key], (on_device if index < 3 else on_host)[key])
    assert [r.solution.iterations for r in results.values()] == [7, 7, 7, 300, 300, 300]


@pytest.mark.parametrize("share", [0.0, 0.2, 0.5, 0.8, 1.0])
def test_a_split_between_equal_solvers_matches_the_unsplit_solve(share):
    keys, y, x = _interleaved([2, 5, 8, 1, 3], seed=1)
    solver = DAU(iterations=50)
    results = solve_grouped_split(keys, least_squares, y, x, split=_split(share), host=solver, device=DAU(iterations=50))
    expected = solve_grouped(keys, least_squares, y, x, solver=solver)
    assert list(results) == list(expected)
    for key in expected:
        _same(results[key], expected[key])


@pytest.mark.parametrize("share", [0.25, 0.75])
def test_an_overflowing_group_keeps_its_status_and_the_others_keep_theirs(share):
    keys = np.array([4, 1, 4, 2, 1, 3, 2, 3])
    y = np.array([1.0, 2, 3, 1e6, 2, 1, 1e6, 1])
    x = np.ones(len(keys))
    device, host = DAU(iterations=1), DAU(iterations=200)
    results = solve_grouped_split(keys, least_squares, y, x, split=_split(share), host=host, device=device)
    assert list(results) == [4, 1, 2, 3]
    assert results[2].status == cp.SOLVER_ERROR and results[2].solution.overflow
    leading = round(share * 4)
    for index, key in enumerate(results):
        _same(results[key], solve_grouped(keys, least_squares, y, x, solver=device if index < leading else host)[key])
    assert [r.status for r in results.values()].count(cp.SOLVER_ERROR) == 1


def test_a_share_that_would_split_one_problem_is_refused_before_any_solve():
    calls = []

    def problem(y, x):
        calls.append(len(y))
        return least_squares(y, x)

    keys, y, x = ["only"] * 4, np.arange(4.0), np.ones(4)
    with pytest.raises(SplitError, match="one quadratic program"):
        solve_grouped_split(keys, problem, y, x, split=_split(0.5), host=DAU(), device=DAU())
    assert calls == []
    for share, iterations in [(0.0, 300), (1.0, 7)]:
        result = solve_grouped_split(keys, problem, y, x, split=_split(share), host=DAU(iterations=300), device=DAU(iterations=7))
        assert result["only"].solution.iterations == iterations
    assert calls == [4, 4]


def test_split_inputs_are_checked_before_any_solve():
    assert solve_grouped_split([], least_squares, np.empty(0), np.empty(0), split=_split(0.5), host=DAU(), device=DAU()) == {}
    with pytest.raises(ValueError, match="length"):
        solve_grouped_split([1, 2], least_squares, np.ones(1), np.ones(2), split=_split(0.5), host=DAU(), device=DAU())
    with pytest.raises(ValueError, match="fraction"):
        solve_grouped_split(
            [1, 2], least_squares, np.ones(2), np.ones(2), split=_split(0.5).model_copy(update={"device_share": 2.0}), host=DAU(), device=DAU()
        )


def test_the_package_imports_the_scheduler_only_for_a_split():
    script = (
        "import sys; sys.modules['dau_scheduler'] = None; import numpy as np; "
        "from dau_optimizer import least_squares, solve_grouped, solve_grouped_split; "
        "print(solve_grouped([1], least_squares, np.ones(1), np.ones(1))[1].status)"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == cp.OPTIMAL
