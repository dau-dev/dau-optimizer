import importlib.util

import numpy as np
import pytest

from dau_optimizer import ADMM, MPC, CondensedMPC, FastGradient, Portfolio, Unmixing
from dau_optimizer.bench import (
    BatchedADMM,
    BatchedFastGradient,
    ClarabelSolver,
    MoreauSolver,
    NumbaADMM,
    NumbaFastGradient,
    OSQPSolver,
    batch,
    bench,
    format_bench,
    main,
)

HAS_NUMBA = importlib.util.find_spec("numba") is not None
HAS_MOREAU = importlib.util.find_spec("moreau") is not None


def _golden(golden, family, count):
    return np.stack([golden.solve(family.qp(family.sample(seed)), exact=False).x for seed in range(count)])


def test_batch_holds_the_per_solve_vectors():
    family = MPC()
    work = batch(family, 3)
    assert len(work) == 3
    for seed in range(3):
        qp = family.qp(family.sample(seed))
        np.testing.assert_array_equal(work.l[seed], qp.l)
        np.testing.assert_array_equal(work.u[seed], qp.u)
    np.testing.assert_array_equal(work.qp.A, family.qp(family.sample(2)).A)


@pytest.mark.parametrize(
    "solver, golden, family",
    [
        (BatchedFastGradient, FastGradient(iterations=50), Unmixing(sum_to_one=False)),
        (BatchedFastGradient, FastGradient(iterations=50), CondensedMPC()),
        (BatchedFastGradient, FastGradient(iterations=50), Portfolio(n=20)),
        (BatchedADMM, ADMM(iterations=50), Portfolio(n=20)),
        (BatchedADMM, ADMM(iterations=50), MPC()),
        pytest.param(NumbaFastGradient, FastGradient(iterations=50), Portfolio(n=20), marks=pytest.mark.skipif(not HAS_NUMBA, reason="no numba")),
        pytest.param(NumbaADMM, ADMM(iterations=50), MPC(), marks=pytest.mark.skipif(not HAS_NUMBA, reason="no numba")),
    ],
    ids=["fgm-nnls", "fgm-condensed-mpc", "fgm", "admm-portfolio", "admm-mpc", "fgm-numba", "admm-numba"],
)
def test_host_forms_run_the_golden_iteration(solver, golden, family):
    work = batch(family, 4)
    x, _ = solver(work.qp, golden.iterations).solve(work.q, work.l, work.u)
    np.testing.assert_allclose(x, _golden(golden, family, 4), atol=1e-9)


def test_fitted_multipliers_match_the_golden():
    from dau_optimizer.golden import _box_budget_multipliers

    family = Portfolio(n=20)
    work = batch(family, 4)
    solver = BatchedFastGradient(work.qp, 30)
    x, y = solver.solve(work.q, work.l, work.u)
    for xi, qi, yi in zip(x, work.q, y):
        gradient = work.qp.P @ xi + qi
        np.testing.assert_allclose(yi, _box_budget_multipliers(gradient, xi <= solver.lower, xi >= solver.upper, True), atol=1e-12)


@pytest.mark.parametrize("family", [Portfolio(n=20), MPC()], ids=str)
def test_conic_form_matches_osqp(family):
    work = batch(family, 3)
    x_osqp, _ = OSQPSolver(work.qp, 0).solve(work.q, work.l, work.u)
    x_clarabel, y = ClarabelSolver(work.qp, 0).solve(work.q, work.l, work.u)
    np.testing.assert_allclose(x_clarabel, x_osqp, atol=1e-3)
    stationarity = x_clarabel @ work.qp.P + work.q + y @ work.qp.A
    assert np.max(np.abs(stationarity)) < 1e-6


@pytest.mark.skipif(not HAS_MOREAU, reason="no moreau")
def test_moreau_form_matches_osqp():
    work = batch(MPC(), 3)
    x_osqp, _ = OSQPSolver(work.qp, 0).solve(work.q, work.l, work.u)
    x_moreau, y = MoreauSolver(work.qp, 0).solve(work.q, work.l, work.u)
    np.testing.assert_allclose(x_moreau, x_osqp, atol=1e-3)
    assert np.max(np.abs(x_moreau @ work.qp.P + work.q + y @ work.qp.A)) < 1e-5


def test_bench_reports_rate_and_error():
    rows = bench(Portfolio(n=20), ("admm", "fast-gradient"), count=16, iterations=50, processes=1, checked=2)
    assert [r.solver for r in rows] == ["admm", "fast-gradient"]
    for r in rows:
        assert r.solves == 16 and r.checked == 2 and r.us_per_solve > 0
        assert r.objective_error < 1e-6 and r.primal_residual < 1e-6
    assert "| portfolio n=20 | admm | 16 | 1 |" in format_bench(rows)


def test_bench_skips_a_method_that_does_not_apply(capsys):
    assert bench(MPC(), ("fast-gradient",), count=4, processes=1, checked=1) == []
    assert "skipping fast-gradient" in capsys.readouterr().err


def test_command_line(capsys):
    main(
        [
            "--families",
            "mpc",
            "mpc-condensed",
            "lasso",
            "huber",
            "unmixing-5",
            "nnls-20",
            "--solvers",
            "admm",
            "--solves",
            "4",
            "--processes",
            "1",
            "--iterations",
            "20",
        ]
    )
    out = capsys.readouterr().out
    assert "| mpc 4x2 N=10 | admm | 4 | 1 |" in out
    assert "| unmixing 5x128 | admm | 4 | 1 |" in out
    assert "| nnls 20x128 | admm | 4 | 1 |" in out
    assert "| condensed mpc 4x2 N=10 | admm | 4 | 1 |" in out
    assert "| lasso 50x10 | admm | 4 | 1 |" in out
    assert "| huber 50x10 | admm | 4 | 1 |" in out
