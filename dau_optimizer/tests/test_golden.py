import numpy as np
import pytest

from dau_optimizer import ADMM, MPC, CondensedMPC, FastGradient, FixedPoint, Huber, Lasso, Portfolio, Unmixing
from dau_optimizer.envelope import error_envelope, format_envelope
from dau_optimizer.reference import reference


def test_matvec_is_exact():
    rng = np.random.default_rng(0)
    for word_bits, fractional_bits in ((32, 20), (32, 0), (24, 12), (32, 31)):
        ar = FixedPoint(word_bits, fractional_bits)
        m = rng.integers(ar.minimum, ar.maximum, (7, 300), endpoint=True)
        x = rng.integers(ar.minimum, ar.maximum, 300, endpoint=True) >> 8
        out = ar.matvec(m, x)
        for row, value in zip(m.tolist(), out.tolist()):
            exact = sum(a * b for a, b in zip(row, x.tolist()))
            if fractional_bits:
                exact = (exact + (1 << (fractional_bits - 1))) >> fractional_bits
            assert value == min(max(exact, ar.minimum), ar.maximum)


def test_saturation_sets_overflow():
    ar = FixedPoint(8, 6)
    assert not ar.overflow
    assert ar.quantize(np.array([0.5, 1.5])).tolist() == [32, 96]
    assert not ar.overflow
    assert ar.quantize_bound(np.array([-np.inf, np.inf])).tolist() == [-128, 127]
    assert not ar.overflow
    assert ar.mul(np.int64(127), np.int64(127)) == 127
    assert ar.overflow


@pytest.mark.parametrize(
    "method, family",
    [(FastGradient(), Unmixing()), (FastGradient(), CondensedMPC()), (FastGradient(), Portfolio(n=50)), (ADMM(), Portfolio(n=50)), (ADMM(), MPC())],
    ids=["fgm-unmixing", "fgm-condensed-mpc", "fgm-portfolio", "admm-portfolio", "admm-mpc"],
)
def test_golden_is_bit_reproducible(method, family):
    qp = family.qp(family.sample(0))
    first, second = method.solve(qp), method.solve(qp)
    assert first.x_raw is not None and first.x_raw.dtype == np.int64
    np.testing.assert_array_equal(first.x_raw, second.x_raw)
    np.testing.assert_array_equal(first.y, second.y)
    assert method.solve(qp, exact=False).x_raw is None


@pytest.mark.parametrize("family", [MPC(), Lasso(), Huber()], ids=str)
def test_fast_gradient_needs_box_and_budget(family):
    with pytest.raises(ValueError, match="identity box"):
        FastGradient().solve(family.qp(family.sample(0)))


@pytest.mark.parametrize(
    "method, family",
    [
        (FastGradient(iterations=1000, fractional_bits=24), Unmixing()),
        (FastGradient(iterations=1000, fractional_bits=24), Unmixing(sum_to_one=False)),
        (ADMM(), Unmixing()),
        (ADMM(), Unmixing(sum_to_one=False)),
        (FastGradient(iterations=300, fractional_bits=24), CondensedMPC()),
        (ADMM(), CondensedMPC()),
        (ADMM(iterations=300), Lasso()),
        (ADMM(), Huber()),
        (FastGradient(), Portfolio(n=20)),
        (FastGradient(), Portfolio(n=50)),
        (ADMM(), Portfolio(n=20)),
        (ADMM(), Portfolio(n=50)),
        (ADMM(), MPC()),
    ],
    ids=[
        "fgm-unmixing",
        "fgm-nnls",
        "admm-unmixing",
        "admm-nnls",
        "fgm-condensed-mpc",
        "admm-condensed-mpc",
        "admm-lasso",
        "admm-huber",
        "fgm-portfolio-20",
        "fgm-portfolio-50",
        "admm-portfolio-20",
        "admm-portfolio-50",
        "admm-mpc",
    ],
)
def test_golden_meets_the_envelope(method, family):
    for seed in range(2):
        values = family.sample(seed)
        qp = family.qp(values)
        x_star, f_star = reference(family, values)
        for exact, bound in ((True, 1e-4), (False, 1e-6)):
            result = method.solve(qp, exact=exact)
            assert not result.overflow
            assert np.max(np.abs(result.x - x_star)) < bound
            assert abs(result.objective - f_star) < bound * max(1.0, abs(f_star))
            assert result.primal_residual < bound
            assert result.dual_residual < bound


def test_more_fractional_bits_reduce_error():
    rows = error_envelope(MPC(), ADMM, iterations=(100,), fractional_bits=(12, 16, 20, 24), samples=1)
    errors = [r.solution_error for r in rows if r.fractional_bits is not None]
    assert errors == sorted(errors, reverse=True)
    assert errors[-1] < 1e-5
    assert "| ADMM | 100 | float64 |" in format_envelope(rows)


@pytest.mark.parametrize("family", [Portfolio(n=100), Portfolio(n=200)], ids=str)
def test_golden_meets_the_envelope_at_larger_n(family):
    for method in (FastGradient(iterations=200), ADMM(iterations=200)):
        rows = error_envelope(family, type(method), iterations=(200,), fractional_bits=(20,), samples=2)
        for row in rows:
            assert not row.overflow
            assert row.solution_error < 1e-4
            assert row.objective_error < 1e-4
