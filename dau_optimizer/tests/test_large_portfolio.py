import numpy as np
import pytest

from dau_optimizer.large_portfolio import (
    CVaRPortfolio,
    FactorPortfolio,
    PDHGSettings,
    clarabel_factor,
    cvar,
    fista,
    fista_batch,
    fista_threads,
    fixed_point_fista,
    highs_cvar,
    lipschitz,
    main,
    pdhg,
)

pytest.importorskip("numba")


@pytest.fixture(scope="module", params=[False, True], ids=["factor", "dense"])
def family(request):
    return FactorPortfolio(200, 10, dense=request.param)


def test_family_needs_room_for_the_budget():
    with pytest.raises(ValueError):
        FactorPortfolio(50, 5, max_weight=0.01)


def test_cvar_of_equally_likely_losses():
    losses = np.arange(10.0)
    assert cvar(losses, 0.8) == pytest.approx(8.5)
    assert cvar(losses, 0.85) == pytest.approx((9 + 0.5 * 8) / 1.5)


def test_lipschitz_bounds_the_hessian_off_the_budget(family):
    n = family.n
    projector = np.eye(n) - np.ones((n, n)) / n
    exact = 2 * family.risk_aversion * np.linalg.eigvalsh(projector @ family.covariance @ projector)[-1]
    assert lipschitz(family) == pytest.approx(exact, rel=1e-5)
    assert lipschitz(family) >= exact


def test_fista_matches_clarabel(family):
    values = family.sample(1)
    w, iterations = fista(family, values, tol=1e-11)
    reference = clarabel_factor(family, tolerance=1e-10)(values)
    assert np.max(np.abs(w - reference)) < 1e-5
    assert family.objective(w, values) <= family.objective(reference, values) + 1e-9
    assert w.sum() == pytest.approx(1.0) and w.min() >= 0 and w.max() <= family.max_weight + 1e-12
    assert 0 < iterations < 10_000


def test_batched_forms_match_one_solve(family):
    values = [family.sample(s) for s in range(4)]
    mu, w0 = np.stack([v["mu"] for v in values]), np.stack([v["w0"] for v in values])
    gammas = np.array([0.5, 1.0, 2.0, 8.0])
    one = np.stack([fista(family, v, tol=1e-11, risk_aversion=g)[0] for v, g in zip(values, gammas)])
    for form in (fista_threads, fista_batch):
        x, iterations = form(family, mu, w0, risk_aversion=gammas, tol=1e-11)
        assert np.max(np.abs(x - one)) < 1e-7
        assert (iterations > 0).all()


def test_fixed_point_reaches_the_float_answer():
    family = FactorPortfolio(300, 20)
    values = family.sample(0)
    w_float, iterations = fista(family, values, tol=1e-10)
    w, flags = fixed_point_fista(family, values, iterations, data_bits=18, word_bits=25)
    assert not flags["overflow"]
    assert flags["accumulator_bits"] <= 48
    assert np.max(np.abs(w - w_float)) < 5e-5
    assert abs(w.sum() - 1) < 1e-5
    wide, _ = fixed_point_fista(family, values, iterations, data_bits=25, word_bits=32)
    assert np.max(np.abs(wide - w_float)) < np.max(np.abs(w - w_float))


def test_pdhg_reaches_the_lp_optimum():
    family = CVaRPortfolio(120, 300)
    values = family.sample(0)
    w_ref, _, _ = highs_cvar(family, values, "simplex", tolerance=1e-10)
    w, iterations = pdhg(family, values, PDHGSettings(tol=1e-6))
    f_ref = family.objective(w_ref, values)
    assert iterations < PDHGSettings().max_iter
    assert family.objective(w, values) == pytest.approx(f_ref, rel=1e-4)
    assert w.sum() == pytest.approx(1.0)


def test_command_line(capsys):
    main(["single", "--n", "200", "--factors", "10", "--solvers", "fista", "clarabel"])
    out = capsys.readouterr().out
    assert "| factor n=200 k=10 | fista (1 core, setup included) | 1 |" in out
    main(["cvar", "--n", "120", "--scenarios", "200", "--solvers", "highs-simplex", "pdhg"])
    assert "| cvar n=120 T=200 | pdhg |" in capsys.readouterr().out
