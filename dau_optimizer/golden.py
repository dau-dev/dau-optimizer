"""Fixed-iteration first-order QP methods, exact in integer arithmetic.

These are the golden models for a card: a card running one of these methods
at the same word length and iteration count must return the same integers.
Each method runs a fixed number of iterations with no convergence test and
no division inside the loop. The host computes everything that needs a
division or a factorization once per structure (step sizes, momentum, the
inverse of the ADMM system matrix) and rounds it into the format; per solve
only the vectors ``q``, ``l`` and ``u`` change.

``solve(qp)`` runs the integer model; ``solve(qp, exact=False)`` runs the
same iteration in float64, so the gap between the two is quantization error
and the gap between float64 and a reference solver is iteration error. Both
report residuals of the returned point against the true (unquantized)
problem.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .arithmetic import FixedPoint, Float64
from .problems import QP

__all__ = ("ADMM", "FastGradient", "Solution")


@dataclass(frozen=True, eq=False)
class Solution:
    """What a golden method returns.

    ``x`` and ``y`` are the primal point and the multipliers of ``l <= Ax <= u``
    as floats; ``x_raw`` is the integer primal iterate (``None`` for a float64
    run), the value a card must match bit for bit. Residuals are against the
    true problem: ``primal_residual`` is the largest constraint violation of
    ``x`` and ``dual_residual`` the largest entry of ``Px + q + A'y``.
    ``overflow`` is set if any value saturated during the solve, including
    data that did not fit the format.
    """

    x: np.ndarray
    y: np.ndarray
    x_raw: np.ndarray | None
    objective: float
    primal_residual: float
    dual_residual: float
    overflow: bool
    iterations: int


def _arithmetic(word_bits: int, fractional_bits: int, exact: bool) -> FixedPoint | Float64:
    return FixedPoint(word_bits, fractional_bits) if exact else Float64()


def _box_budget(qp: QP) -> tuple[np.ndarray, np.ndarray, float | None]:
    """Bounds and budget of a QP whose rows are ``sum(x) == b`` (optional) and ``lo <= x <= hi``."""
    n = qp.P.shape[0]
    if qp.A.shape == (n, n) and np.array_equal(qp.A, np.eye(n)):
        return qp.l, qp.u, None
    if qp.A.shape == (n + 1, n) and np.array_equal(qp.A, np.vstack([np.ones((1, n)), np.eye(n)])) and qp.l[0] == qp.u[0]:
        return qp.l[1:], qp.u[1:], float(qp.l[0])
    raise ValueError("FastGradient needs rows sum(x) == b (optional) followed by an identity box")


@dataclass(frozen=True)
class FastGradient:
    """Nesterov's fast gradient method with constant momentum, for
    ``minimize 1/2 x'Px + q'x`` over a box ``lo <= x <= hi``, optionally
    intersected with a budget ``sum(x) == b``. ``P`` must be positive definite.

    The host computes ``L`` and ``mu``, the extreme eigenvalues of ``P``, and
    from them ``M = I - P/L``, the step ``1/L`` and the momentum
    ``(sqrt(L) - sqrt(mu)) / (sqrt(L) + sqrt(mu))``. Per solve the card forms
    ``c = -q/L`` with one multiply, then iterates::

        v = M y + c
        x+ = project(v)
        y = x+ + momentum (x+ - x)

    starting from ``x = y = project(0)``. Projection onto the box is a clamp.
    With a budget it is ``clamp(v - t)`` with the shift ``t`` found by
    ``bisection_steps`` rounds of bisection: halve the bracket, sum the
    clamped vector, compare against ``b``. That is shifts, adds and compares
    only; 32 rounds pin ``t`` to the last bit of a 32-bit word.
    """

    iterations: int = 100
    word_bits: int = 32
    fractional_bits: int = 20
    bisection_steps: int = 32

    def solve(self, qp: QP, exact: bool = True) -> Solution:
        lower, upper, budget = _box_budget(qp)
        eigenvalues = np.linalg.eigvalsh(qp.P)
        mu, lipschitz = eigenvalues[0], eigenvalues[-1]
        if mu <= 0:
            raise ValueError("FastGradient needs a positive definite P")
        n = qp.P.shape[0]

        ar = _arithmetic(self.word_bits, self.fractional_bits, exact)
        m = ar.quantize(np.eye(n) - qp.P / lipschitz)
        step = ar.quantize(1.0 / lipschitz)
        momentum = ar.quantize((np.sqrt(lipschitz) - np.sqrt(mu)) / (np.sqrt(lipschitz) + np.sqrt(mu)))
        lo = ar.quantize_bound(lower)
        hi = ar.quantize_bound(upper)
        target = None if budget is None else ar.quantize(budget)
        c = ar.mul(ar.quantize(-qp.q), step)

        def project(v):
            if target is None:
                return np.clip(v, lo, hi)
            a = np.min(ar.sub(v, hi))
            b = np.max(ar.sub(v, lo))
            for _ in range(self.bisection_steps):
                t = ar.half(ar.add(a, b))
                if np.clip(ar.sub(v, t), lo, hi).sum() > target:
                    a = t
                else:
                    b = t
            return np.clip(ar.sub(v, ar.half(ar.add(a, b))), lo, hi)

        x = project(ar.zeros(n))
        y = x
        for _ in range(self.iterations):
            x_next = project(ar.add(ar.matvec(m, y), c))
            y = ar.add(x_next, ar.mul(momentum, ar.sub(x_next, x)))
            x = x_next

        xf = ar.dequantize(x)
        multipliers = _box_budget_multipliers(qp.P @ xf + qp.q, x <= lo, x >= hi, budget is not None)
        return Solution(
            x=xf,
            y=multipliers,
            x_raw=x if exact else None,
            objective=qp.objective(xf),
            primal_residual=qp.primal_residual(xf),
            dual_residual=qp.dual_residual(xf, multipliers),
            overflow=ar.overflow,
            iterations=self.iterations,
        )


def _box_budget_multipliers(gradient: np.ndarray, at_lower: np.ndarray, at_upper: np.ndarray, has_budget: bool) -> np.ndarray:
    """Multipliers that best explain a primal point of a box-budget QP.

    A primal method returns no dual, so the host fits one: the budget
    multiplier cancels the mean gradient over the free coordinates, and each
    coordinate at a bound takes the multiplier of the sign that bound allows.
    Whatever stationarity this cannot explain is the dual residual.
    """
    free = ~(at_lower | at_upper)
    budget = -float(np.mean(gradient[free] if free.any() else gradient)) if has_budget else 0.0
    box = -(gradient + budget)
    box = np.where(at_lower, np.minimum(box, 0.0), np.where(at_upper, np.maximum(box, 0.0), 0.0))
    return np.concatenate([[budget], box]) if has_budget else box


@dataclass(frozen=True)
class ADMM:
    """ADMM in the OSQP form, with a fixed step and a cached inverse.

    For ``l <= Ax <= u`` the host forms ``K = P + sigma I + rho A'A`` and
    inverts it once per structure; ``P``, ``A``, ``A'``, the inverse, ``rho``
    and ``1/rho`` are rounded into the format. Per solve, from
    ``x = z = y = 0``::

        x~ = x - K^-1 (Px + q + A'(y + rho (Ax - z)))
        z~ = A x~
        x  = alpha x~ + (1 - alpha) x
        z^ = alpha z~ + (1 - alpha) z
        z+ = clamp(z^ + y / rho, l, u)
        y  = y + rho (z^ - z+)

    The first line is OSQP's ``K x~ = sigma x - q + A'(rho z - y)`` rearranged
    so that the inverse only preconditions a residual: rounding it changes
    the rate of convergence but not the fixed point, which still satisfies
    ``Px + q + A'y = 0``. Solving the system directly with a rounded inverse
    puts an error of about ``||K||^2`` times the rounding into the
    stationarity residual. ``[P; A] x`` is one stacked product, so an
    iteration is four matrix-vector products and no division.

    ``rho`` is one scalar. OSQP raises it on equality rows (by 1e3) and adapts
    it during the solve; a larger ``rho`` on a budget row grows ``||K||`` with
    ``n`` and slowed these families in fixed point, and adapting it would
    need a new inverse, so neither is done here.

    Unlike the fast gradient method there is no general bound on ``y``, so
    the word length is chosen by simulation and :attr:`Solution.overflow`
    reports a saturation.
    """

    iterations: int = 100
    word_bits: int = 32
    fractional_bits: int = 20
    rho: float = 1.0
    sigma: float = 1e-6
    alpha: float = 1.6

    def solve(self, qp: QP, exact: bool = True) -> Solution:
        n = qp.P.shape[0]
        k_inverse = np.linalg.inv(qp.P + self.sigma * np.eye(n) + self.rho * qp.A.T @ qp.A)

        ar = _arithmetic(self.word_bits, self.fractional_bits, exact)
        k_inv = ar.quantize(k_inverse)
        stacked = ar.quantize(np.vstack([qp.P, qp.A]))
        a = ar.quantize(qp.A)
        a_t = ar.quantize(qp.A.T)
        rho = ar.quantize(self.rho)
        rho_inv = ar.quantize(1.0 / self.rho)
        alpha = ar.quantize(self.alpha)
        one_minus_alpha = ar.quantize(1.0 - self.alpha)
        lo = ar.quantize_bound(qp.l)
        hi = ar.quantize_bound(qp.u)
        q = ar.quantize(qp.q)

        m = qp.A.shape[0]
        x, z, y = ar.zeros(n), ar.zeros(m), ar.zeros(m)
        for _ in range(self.iterations):
            px_ax = ar.matvec(stacked, x)
            multiplier = ar.add(y, ar.mul(rho, ar.sub(px_ax[n:], z)))
            x_tilde = ar.sub(x, ar.matvec(k_inv, ar.add(ar.add(px_ax[:n], q), ar.matvec(a_t, multiplier))))
            z_tilde = ar.matvec(a, x_tilde)
            x = ar.add(ar.mul(alpha, x_tilde), ar.mul(one_minus_alpha, x))
            z_hat = ar.add(ar.mul(alpha, z_tilde), ar.mul(one_minus_alpha, z))
            z_next = np.clip(ar.add(z_hat, ar.mul(rho_inv, y)), lo, hi)
            y = ar.add(y, ar.mul(rho, ar.sub(z_hat, z_next)))
            z = z_next

        xf, yf = ar.dequantize(x), ar.dequantize(y)
        return Solution(
            x=xf,
            y=yf,
            x_raw=x if exact else None,
            objective=qp.objective(xf),
            primal_residual=qp.primal_residual(xf),
            dual_residual=qp.dual_residual(xf, yf),
            overflow=ar.overflow,
            iterations=self.iterations,
        )
