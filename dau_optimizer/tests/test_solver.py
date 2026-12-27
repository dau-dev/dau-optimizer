import cvxpy as cp
import numpy as np
import pytest
from cvxpy.error import SolverError

from dau_optimizer import DAU, MPC, CondensedMPC, Huber, Lasso, Portfolio, Unmixing, assign
from dau_optimizer.reference import reference


@pytest.mark.parametrize(
    "family, iterations",
    [
        (Unmixing(), 100),
        (Unmixing(sum_to_one=False), 100),
        (Portfolio(n=20), 100),
        (MPC(), 100),
        (CondensedMPC(), 200),
        (Lasso(), 300),
        (Huber(), 100),
    ],
    ids=str,
)
def test_cvxpy_round_trip(family, iterations):
    values = family.sample(0)
    problem = family.cvxpy()
    assign(problem, values)
    problem.solve(solver=DAU(iterations=iterations))
    x_star, f_star = reference(family, values)
    assert problem.status == cp.OPTIMAL
    np.testing.assert_allclose(family.solution(problem), x_star, atol=1e-4)
    assert problem.value == pytest.approx(f_star, abs=1e-4)
    stats = problem.solver_stats.extra_stats
    assert stats["decision"] == "cpu"
    assert "no card path" in stats["reason"]
    assert stats["overflow"] is False
    assert problem.solver_stats.num_iters == iterations
    assert all(c.dual_value is not None for c in problem.constraints)


@pytest.mark.filterwarnings("ignore:Solution may be inaccurate")
def test_too_few_iterations_is_inaccurate():
    family = MPC()
    problem = family.cvxpy()
    assign(problem, family.sample(0))
    problem.solve(solver=DAU(iterations=5))
    assert problem.status == cp.OPTIMAL_INACCURATE


def test_overflow_is_a_solver_error():
    family = MPC()
    problem = family.cvxpy()
    assign(problem, family.sample(0))
    with pytest.raises(SolverError):
        problem.solve(solver=DAU(word_bits=12, fractional_bits=10))


def test_options_go_to_the_constructor():
    problem = Portfolio(n=20).cvxpy()
    assign(problem, Portfolio(n=20).sample(0))
    with pytest.raises(SolverError, match="constructor"):
        problem.solve(solver=DAU(), max_iter=10)
