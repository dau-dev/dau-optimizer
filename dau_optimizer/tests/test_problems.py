import cvxpy as cp
import numpy as np
import pytest

from dau_optimizer import MPC, CondensedMPC, Huber, Lasso, Portfolio, Unmixing, assign
from dau_optimizer.reference import TOLERANCES, reference

FAMILIES = [
    Unmixing(),
    Unmixing(sum_to_one=False),
    Unmixing(endmembers=30, bands=200),
    Portfolio(n=20),
    Portfolio(n=50),
    Portfolio(n=100),
    Portfolio(n=200),
    MPC(),
    CondensedMPC(),
    Lasso(),
    Huber(),
]


def _moreau_runs() -> bool:
    try:
        import moreau  # noqa: F401
    except ImportError:
        return False
    return cp.MOREAU in cp.installed_solvers()


@pytest.mark.parametrize("family", FAMILIES, ids=str)
def test_generators_are_deterministic(family):
    first, second = family.qp(family.sample(3)), family.qp(family.sample(3))
    for name in ("P", "q", "A", "l", "u"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
    other = family.qp(family.sample(4))
    assert not np.array_equal(np.concatenate([first.q, first.l]), np.concatenate([other.q, other.l]))


def test_structure_is_fixed_by_the_seed():
    np.testing.assert_array_equal(Portfolio(n=20).qp(Portfolio(n=20).sample(0)).P, Portfolio(n=20).qp(Portfolio(n=20).sample(1)).P)
    assert not np.array_equal(Portfolio(n=20).covariance, Portfolio(n=20, seed=1).covariance)
    assert not np.array_equal(MPC().dynamics[0], MPC(seed=1).dynamics[0])
    assert not np.array_equal(Unmixing().dictionary, Unmixing(seed=1).dictionary)


@pytest.mark.parametrize(
    "family", [Unmixing(), Unmixing(sum_to_one=False), Portfolio(n=20), Portfolio(n=50), MPC(), CondensedMPC(), Lasso(), Huber()], ids=str
)
def test_canonical_and_cvxpy_forms_agree(family):
    values = family.sample(0)
    qp = family.qp(values)
    x_star, f_star = reference(family, values)
    x = cp.Variable(qp.P.shape[0])
    canonical = cp.Problem(cp.Minimize(0.5 * cp.quad_form(x, cp.psd_wrap(qp.P)) + qp.q @ x), [qp.A @ x >= qp.l, qp.A @ x <= qp.u])
    canonical.solve(solver=cp.CLARABEL, **TOLERANCES[cp.CLARABEL])
    np.testing.assert_allclose(np.asarray(x.value), x_star, atol=1e-6)
    assert qp.objective(x_star) == pytest.approx(f_star, rel=1e-8, abs=1e-10)
    assert qp.primal_residual(x_star) < 1e-8


def test_parameters_are_the_per_solve_values():
    family = Portfolio(n=20)
    problem = family.cvxpy()
    assert set(problem.param_dict) == set(family.sample(0))
    assert problem.is_dpp()
    mpc = MPC()
    assert set(mpc.cvxpy().param_dict) == {"x0"}
    assert set(Unmixing().cvxpy().param_dict) == {"y"}
    assert set(CondensedMPC().cvxpy().param_dict) == {"x0"}
    assert set(Lasso().cvxpy().param_dict) == set(Huber().cvxpy().param_dict) == {"b"}


def test_unmixing_shares_the_dictionary():
    family = Unmixing(endmembers=8, bands=150)
    first, second = family.qp(family.sample(0)), family.qp(family.sample(1))
    np.testing.assert_array_equal(first.P, second.P)
    np.testing.assert_array_equal(first.l, second.l)
    np.testing.assert_array_equal(first.u, second.u)
    assert family.dictionary.shape == (150, 8)
    assert family.dictionary.min() > 0
    assert Unmixing(sum_to_one=False).qp(Unmixing().sample(0)).A.shape == (5, 5)


@pytest.mark.parametrize("family", [Unmixing(), Portfolio(n=50), MPC(), CondensedMPC(), Lasso(), Huber()], ids=str)
def test_osqp_and_clarabel_agree(family):
    values = family.sample(1)
    x_osqp, f_osqp = reference(family, values, cp.OSQP)
    x_clarabel, f_clarabel = reference(family, values, cp.CLARABEL)
    np.testing.assert_allclose(x_osqp, x_clarabel, atol=1e-6)
    assert f_osqp == pytest.approx(f_clarabel, rel=1e-7)


@pytest.mark.skipif(not _moreau_runs(), reason="moreau is not installed or has no usable device")
@pytest.mark.parametrize("family", [Portfolio(n=50), MPC()], ids=str)
def test_moreau_agrees_with_clarabel(family):
    values = family.sample(1)
    x_moreau, f_moreau = reference(family, values, cp.MOREAU)
    x_clarabel, f_clarabel = reference(family, values, cp.CLARABEL)
    np.testing.assert_allclose(x_moreau, x_clarabel, atol=1e-5)
    assert f_moreau == pytest.approx(f_clarabel, rel=1e-6)


def test_assign_sets_parameters():
    family = MPC()
    problem = family.cvxpy()
    values = family.sample(2)
    assign(problem, values)
    np.testing.assert_array_equal(problem.param_dict["x0"].value, values["x0"])


def test_condensed_mpc_is_mpc_without_state_bounds():
    condensed = CondensedMPC(seed=2)
    full = MPC(max_state=np.inf, initial_state_scale=condensed.initial_state_scale, seed=2)
    for seed in range(3):
        values = condensed.sample(seed)
        np.testing.assert_array_equal(values["x0"], full.sample(seed)["x0"])
        u, _ = reference(condensed, values)
        x_full, _ = reference(full, values)
        np.testing.assert_allclose(u, x_full[(full.horizon + 1) * full.states :], atol=1e-6)
    np.testing.assert_array_equal(condensed.qp(condensed.sample(0)).P, condensed.qp(condensed.sample(1)).P)


@pytest.mark.parametrize("family", [Lasso(), Huber()], ids=str)
def test_regression_shares_the_design(family):
    first, second = family.qp(family.sample(0)), family.qp(family.sample(1))
    for name in ("P", "q", "A"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
    rows = family.observations
    np.testing.assert_array_equal(first.l[rows:], second.l[rows:])
    assert not np.array_equal(first.l[:rows], second.l[:rows])
    assert np.linalg.eigvalsh(first.P)[0] == 0


def test_lasso_objective_is_the_penalized_fit():
    family = Lasso()
    values = family.sample(0)
    x, f = reference(family, values)
    beta = x[: family.features]
    assert f == pytest.approx(0.5 * np.sum((family.design @ beta - values["b"]) ** 2) + family.penalty * np.abs(beta).sum(), rel=1e-8)
    assert 0 < np.sum(np.abs(beta) > 1e-6) < family.features


def test_huber_objective_is_the_huber_loss():
    family = Huber()
    values = family.sample(0)
    x, f = reference(family, values)
    z = family.design @ x[: family.features] - values["b"]
    assert f == pytest.approx(0.5 * np.where(np.abs(z) <= 1, z**2, 2 * np.abs(z) - 1).sum(), rel=1e-8)
    assert np.any(np.abs(z) > 1) and np.any(np.abs(z) < 1)
