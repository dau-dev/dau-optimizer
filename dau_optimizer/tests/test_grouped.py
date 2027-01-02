import subprocess
import sys
from threading import Barrier

import cvxpy as cp
import numpy as np
import polars as pl
import pytest

from dau_optimizer import DAU, Unmixing, least_squares, solve_expr, solve_grouped
from dau_optimizer.reference import reference


def test_workers_receive_complete_problems_in_observation_order():
    family = Unmixing(endmembers=3, bands=8)
    values = [family.sample(i) for i in range(2)]
    first, second = (v["y"] for v in values)
    both = Barrier(2, timeout=10)

    def problem(y):
        both.wait()
        return family.qp({"y": y})

    keys = np.tile([9, 2], 8)
    solver = DAU(iterations=300)
    results = solve_grouped(keys, problem, np.column_stack((first, second)).ravel(), workers=2, solver=solver)
    assert list(results) == [9, 2]
    for result, inputs in zip(results.values(), values, strict=True):
        point, objective = reference(family, inputs)
        direct = solver.method.solve(family.qp(inputs))
        np.testing.assert_array_equal(result.solution.x_raw, direct.x_raw)
        assert result.status == cp.OPTIMAL
        np.testing.assert_allclose(result.solution.x, point, atol=1e-4)
        assert result.solution.objective == pytest.approx(objective, abs=1e-4)


def test_expression_and_arrays_report_the_same_fit_per_group():
    frame = pl.DataFrame({"k": ["b", "a", "b", "a", "a"], "v": [1, 2, 3, 4, 6], "y": [1, 8, 5, 7, 3]})
    x = frame["v"].to_numpy() / 2
    y = frame["y"].to_numpy()
    keys = frame["k"].to_numpy()
    results = solve_grouped(keys, least_squares, y, x)
    fit = solve_expr(least_squares, "y", pl.col("v") / 2)
    answer = frame.lazy().group_by("k", maintain_order=True).agg(fit.alias("fit")).unnest("fit").collect()
    assert answer["k"].to_list() == ["b", "a"]
    for key, point, status in answer.iter_rows():
        expected = np.linalg.lstsq(x[keys == key, None], y[keys == key], rcond=None)[0]
        assert results[key].status == status == cp.OPTIMAL
        np.testing.assert_allclose(point, expected, atol=1e-4)
        np.testing.assert_array_equal(point, results[key].solution.x)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_interleaved_pixels_are_solved_whole_and_alike_by_both_paths(engine):
    family = Unmixing(endmembers=3, bands=8)
    spectra = [family.sample(i)["y"] for i in range(12)]
    spectra[5] = spectra[5] * 1e4
    order = np.random.default_rng(0).permutation(len(spectra))
    keys = np.tile(order, family.bands)
    y = np.array([spectra[k][band] for band in range(family.bands) for k in order])
    sizes = []

    def problem(y):
        sizes.append(len(y))
        return family.qp({"y": y})

    solver = DAU(iterations=200)
    arrays = solve_grouped(keys, problem, y, solver=solver, workers=3)
    assert list(arrays) == order.tolist()
    assert sizes == [family.bands] * len(spectra)
    sizes.clear()
    frame = pl.concat([pl.DataFrame({"k": keys[i : i + 7], "y": y[i : i + 7]}) for i in range(0, len(y), 7)], rechunk=False)
    fit = solve_expr(problem, "y", solver=solver)
    answer = frame.lazy().group_by("k", maintain_order=True).agg(fit.alias("fit")).unnest("fit").collect(engine=engine)
    assert sizes == [family.bands] * len(spectra)
    assert answer["k"].to_list() == order.tolist()
    for key, point, status in answer.iter_rows():
        assert status == arrays[key].status == (cp.SOLVER_ERROR if key == 5 else cp.OPTIMAL)
        assert point == (None if key == 5 else arrays[key].solution.x.tolist())


def test_arrays_solve_without_polars_installed():
    script = "import sys; sys.modules['polars'] = None; import numpy as np; from dau_optimizer import least_squares, solve_grouped; print(solve_grouped([1], least_squares, np.ones(1), np.ones(1))[1].status)"
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == cp.OPTIMAL


def test_overflow_and_inaccurate_results_are_local_to_each_group():
    solver = DAU(iterations=1)
    groups = solve_grouped(np.arange(3), least_squares, np.array([1e6, 0, 1]), np.ones(3), solver=solver)
    assert [r.status for r in groups.values()] == [cp.SOLVER_ERROR, cp.OPTIMAL, cp.OPTIMAL_INACCURATE]
    frame = pl.DataFrame({"k": [1, 2], "y": [1e6, 0.0], "x": [1, 1]})
    fit = solve_expr(least_squares, "y", "x", solver=solver)
    result = frame.group_by("k", maintain_order=True).agg(fit.alias("fit")).unnest("fit")
    assert result["status"].to_list() == [cp.SOLVER_ERROR, cp.OPTIMAL]
    assert result["x"].to_list() == [None, [0.0]]


def test_group_inputs_must_align_before_launching_a_solve():
    assert solve_grouped([], least_squares, np.empty(0), np.empty(0)) == {}
    with pytest.raises(ValueError, match="length"):
        solve_grouped([1, 2], least_squares, np.ones(1), np.ones(2))
    with pytest.raises(ValueError, match="key"):
        solve_grouped([np.nan], least_squares, np.ones(1), np.ones(1))
    with pytest.raises(ValueError, match="finite"):
        least_squares(np.array([np.nan]), np.ones(1))
