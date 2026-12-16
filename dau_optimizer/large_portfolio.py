"""Large long-only portfolios: problem families, host solvers and timings.

Three families at n = 1,000 to 5,000 assets, each with its structure fixed
by a seed and its values drawn per solve:

* :class:`FactorPortfolio` with ``dense=False``: ``minimize gamma w'Sw -
  mu'w + sum_i c |w_i - w0_i|`` over ``sum(w) == 1, 0 <= w <= max_weight``
  with ``S = GG' + diag(d)``, ``G`` the ``n x k`` loadings scaled by factor
  volatility. The cost term is a proportional transaction cost against the
  previous weights ``w0``.
* :class:`FactorPortfolio` with ``dense=True``: the same with ``S`` a dense
  shrunk sample covariance (the default prior in skfolio and most
  practitioners' first model).
* :class:`CVaRPortfolio`: ``minimize -mu'w + lam CVaR_beta(-Rw)`` over the
  same set, ``R`` a ``T x n`` matrix of scenario returns (Rockafellar and
  Uryasev; an LP).

Host solvers, each in its best form here:

* Interior point on the structure-exploiting form: Clarabel on the factor
  QP with ``y = G'w`` as variables (or the dense QP, or the CVaR LP), HiGHS
  on the CVaR LP; OSQP on the factor QP, warm-started.
* The first-order methods a card would run, compiled with numba:
  :func:`fista` (accelerated proximal gradient with adaptive restart, the
  prox being a soft threshold around ``w0`` clamped to the box with the
  budget found by a Newton search) and :func:`pdhg` (restarted primal-dual
  hybrid gradient on the CVaR saddle point). Both have a one-solve form
  (matrix-vector products, one solve per core) and a batched form whose
  products are matrix-matrix products across solves that share the data
  matrix, on every core.

``python -m dau_optimizer.large_portfolio`` times them; see :func:`main`.
:func:`fixed_point_fista` runs the factor method in integer arithmetic with
a narrow data word and a wider iterate word, to find the word lengths a
card needs.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import multiprocessing
import os
import time
from dataclasses import asdict, dataclass, field, replace
from functools import cached_property
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator

__all__ = (
    "CVaRPortfolio",
    "FactorPortfolio",
    "Timing",
    "clarabel_cvar",
    "clarabel_factor",
    "cvar_lp",
    "factor_qp",
    "fista",
    "fista_batch",
    "fixed_point_fista",
    "highs_cvar",
    "lipschitz",
    "pdhg",
    "pdhg_batch",
)

TRADING_DAYS = 252


@dataclass(frozen=True)
class FactorPortfolio:
    """Long-only mean-variance with a proportional transaction cost.

    The loadings have a market column around 1 and ``factors - 1`` style or
    industry columns around 0; factor volatilities are 16% for the market
    and 2% to 6% for the rest, specific volatilities 15% to 45%, all
    annual. Expected returns are a market premium on the market loading plus
    a per-solve alpha with a 3% cross-sectional spread. With ``dense=True``
    the covariance is the sample covariance of ``n`` draws from that model,
    shrunk 20% toward its diagonal, and has no low-rank structure to use.
    """

    n: int
    factors: int = 50
    dense: bool = False
    risk_aversion: float = 2.0
    cost: float = 1e-3
    max_weight: float = 0.01
    seed: int = 0

    def __post_init__(self) -> None:
        if self.n * self.max_weight < 1:
            raise ValueError(f"n * max_weight must reach the budget of 1, got {self.n * self.max_weight}")

    @cached_property
    def _model(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.seed)
        loadings = rng.standard_normal((self.n, self.factors))
        loadings[:, 0] = rng.normal(1.0, 0.25, self.n)
        volatility = np.concatenate([[0.16], rng.uniform(0.02, 0.06, self.factors - 1)])
        specific = rng.uniform(0.15, 0.45, self.n) ** 2
        return loadings, loadings * volatility, specific

    @property
    def loadings(self) -> np.ndarray:
        """``G``: loadings times factor volatility, ``n x factors``."""
        return self._model[1]

    @property
    def specific_variance(self) -> np.ndarray:
        return self._model[2]

    @cached_property
    def covariance(self) -> np.ndarray:
        """The dense covariance: ``GG' + diag(d)``, or with ``dense=True`` the
        shrunk sample covariance."""
        g, d = self.loadings, self.specific_variance
        if not self.dense:
            return g @ g.T + np.diag(d)
        rng = np.random.default_rng((self.seed, 1))
        draws = rng.standard_normal((self.n, self.factors)) @ g.T + rng.standard_normal((self.n, self.n)) * np.sqrt(d)
        sample = draws.T @ draws / self.n
        return 0.8 * sample + 0.2 * np.diag(np.diag(sample))

    def sample(self, seed: int) -> dict[str, np.ndarray]:
        """Expected returns and previous weights for one solve. The previous
        weights hold ``2 / max_weight`` random names at half the bound."""
        rng = np.random.default_rng((self.seed, 2, seed))
        names = min(self.n, round(2.0 / self.max_weight))
        w0 = np.zeros(self.n)
        w0[rng.choice(self.n, names, replace=False)] = 1.0 / names
        return {"mu": self.premium + rng.normal(0.0, 0.03, self.n), "w0": w0}

    @property
    def premium(self) -> np.ndarray:
        return 0.06 * self._model[0][:, 0]

    def alphas(self, days: int, seed: int = 0, persistence: float = 0.95) -> np.ndarray:
        """Expected returns for ``days`` consecutive days of a backtest: the
        premium plus an alpha that follows an AR(1) with ``persistence``."""
        rng = np.random.default_rng((self.seed, 3, seed))
        alpha = rng.normal(0.0, 0.03, self.n)
        out = np.empty((days, self.n))
        for day in range(days):
            out[day] = self.premium + alpha
            alpha = persistence * alpha + math.sqrt(1 - persistence**2) * rng.normal(0.0, 0.03, self.n)
        return out

    def objective(self, w: np.ndarray, values: dict[str, np.ndarray], risk_aversion: float | None = None) -> float:
        gamma = self.risk_aversion if risk_aversion is None else risk_aversion
        if self.dense:
            risk = w @ self.covariance @ w
        else:
            u = self.loadings.T @ w
            risk = u @ u + self.specific_variance @ (w * w)
        return float(gamma * risk - values["mu"] @ w + self.cost * np.abs(w - values["w0"]).sum())


@dataclass(frozen=True)
class CVaRPortfolio:
    """Long-only mean-CVaR over ``scenarios`` daily return scenarios.

    ``minimize -mu'w + lam CVaR_beta(-Rw)`` over ``sum(w) == 1, 0 <= w <=
    max_weight``. The scenarios come from the same kind of factor model as
    :class:`FactorPortfolio` with Student-t (4 degrees of freedom) factor
    and specific returns, at daily scale; ``mu`` is daily.
    """

    n: int
    scenarios: int = 2000
    factors: int = 20
    beta: float = 0.95
    risk_weight: float = 1.0
    max_weight: float = 0.01
    seed: int = 0

    @cached_property
    def returns(self) -> np.ndarray:
        """``R``, ``scenarios x n``."""
        base = FactorPortfolio(self.n, self.factors, max_weight=self.max_weight, seed=self.seed)
        rng = np.random.default_rng((self.seed, 4))
        scale = math.sqrt(2.0 / 4.0)  # unit variance for t(4)
        factor_draws = rng.standard_t(4, (self.scenarios, self.factors)) * scale
        specific = rng.standard_t(4, (self.scenarios, self.n)) * scale * np.sqrt(base.specific_variance)
        return (factor_draws @ base.loadings.T + specific) / math.sqrt(TRADING_DAYS)

    def sample(self, seed: int) -> dict[str, np.ndarray]:
        base = FactorPortfolio(self.n, self.factors, max_weight=self.max_weight, seed=self.seed)
        return {"mu": base.sample(seed)["mu"] / TRADING_DAYS}

    def objective(self, w: np.ndarray, values: dict[str, np.ndarray], risk_weight: float | None = None) -> float:
        lam = self.risk_weight if risk_weight is None else risk_weight
        return float(-values["mu"] @ w + lam * cvar(-(self.returns @ w), self.beta))


def cvar(losses: np.ndarray, beta: float) -> float:
    """CVaR at level ``beta`` of equally likely ``losses`` (the
    Rockafellar-Uryasev value, exact for a fractional tail count)."""
    t = len(losses)
    tail = (1.0 - beta) * t
    ordered = np.sort(losses)[::-1]
    whole = math.floor(tail)
    total = ordered[:whole].sum() + (tail - whole) * (ordered[whole] if whole < t else 0.0)
    return float(total / tail)


class _Operator(LinearOperator):
    """A symmetric ``n x n`` operator given by its product."""

    def __init__(self, n: int, apply) -> None:
        super().__init__(np.dtype(np.float64), (n, n))
        self.apply = apply

    def _matvec(self, x: np.ndarray) -> np.ndarray:
        return self.apply(x)


def lipschitz(family: FactorPortfolio, risk_aversion: float | None = None) -> float:
    """``L``: the largest eigenvalue of the objective's Hessian ``2 gamma S``
    restricted to ``sum(w) == 0``, with a margin of 1e-6.

    The prox absorbs any gradient component along the ones vector into the
    budget shift, so the step only has to be stable on that subspace; for a
    market factor near 1 this is several times smaller than the full ``L``.
    """
    from scipy.sparse.linalg import eigsh

    gamma = family.risk_aversion if risk_aversion is None else risk_aversion
    g, d, n = family.loadings, family.specific_variance, family.n
    s = family.covariance if family.dense else None

    def apply(v: np.ndarray) -> np.ndarray:
        v = v.ravel() - v.mean()
        out = s @ v if s is not None else g @ (g.T @ v) + d * v
        return out - out.mean()

    value = eigsh(_Operator(n, apply), k=1, which="LA", tol=1e-10, return_eigenvectors=False)[0]
    return float(2.0 * gamma * value * (1.0 + 1e-6))


def factor_qp(family: FactorPortfolio, values: dict[str, np.ndarray], risk_aversion: float | None = None):
    """The structure-exploiting QP ``minimize 1/2 x'Px + q'x, l <= Ax <= u``
    in scipy sparse form, ``x = (w, y, s)`` with ``y = G'w`` (absent when
    ``dense``) and ``s >= |w - w0|``. Returns ``P, q, A, l, u`` and the slice
    of ``x`` holding ``w``."""
    n, gamma = family.n, family.risk_aversion if risk_aversion is None else risk_aversion
    k = 0 if family.dense else family.factors
    eye = sp.identity(n, format="csc")
    if family.dense:
        p_w = sp.csc_matrix(2.0 * gamma * family.covariance)
    else:
        p_w = sp.diags(2.0 * gamma * family.specific_variance, format="csc")
    P = sp.block_diag([p_w, 2.0 * gamma * sp.identity(k), sp.csc_matrix((n, n))], format="csc")
    rows = [sp.hstack([sp.csc_matrix(np.ones((1, n))), sp.csc_matrix((1, k + n))])]
    if k:
        rows.append(sp.hstack([sp.csc_matrix(family.loadings.T), -sp.identity(k), sp.csc_matrix((k, n))]))
    rows += [
        sp.hstack([eye, sp.csc_matrix((n, k + n))]),
        sp.hstack([-eye, sp.csc_matrix((n, k)), eye]),
        sp.hstack([eye, sp.csc_matrix((n, k)), eye]),
    ]
    q, l = _factor_vectors(family, values)
    u = np.concatenate([np.ones(1), np.zeros(k), np.full(n, family.max_weight), np.full(2 * n, np.inf)])
    return P, q, sp.vstack(rows, format="csc"), l, u, slice(0, n)


def _conic(A: sp.csc_matrix, l: np.ndarray, u: np.ndarray):
    """``l <= Ax <= u`` as ``A'x + s = b, s in zero x nonnegative``."""
    eq = l == u
    up = ~eq & np.isfinite(u)
    lo = ~eq & np.isfinite(l)
    rows = sp.csr_matrix(A)
    a = sp.vstack([rows[eq], rows[up], -rows[lo]], format="csc")
    return a, np.concatenate([u[eq], u[up], -l[lo]]), int(eq.sum()), int(up.sum() + lo.sum())


IPM_TOLERANCE = 1e-8


class clarabel_factor:
    """Clarabel on :func:`factor_qp`, set up once per structure and updated in
    place per solve (``q`` and ``b`` only)."""

    def __init__(self, family: FactorPortfolio, risk_aversion: float | None = None, tolerance: float = IPM_TOLERANCE) -> None:
        import clarabel

        self.family = family
        P, q, self.A, l, self.u, self.w = factor_qp(family, family.sample(0), risk_aversion)
        a, b, zero, nonneg = _conic(self.A, l, self.u)
        settings = clarabel.DefaultSettings()  # ty: ignore[missing-attribute]
        settings.verbose = False
        settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = tolerance
        settings.max_iter = 400
        cones = [clarabel.ZeroConeT(zero), clarabel.NonnegativeConeT(nonneg)]  # ty: ignore[missing-attribute]
        self.solver = clarabel.DefaultSolver(sp.triu(P, format="csc"), q, a, b, cones, settings)  # ty: ignore[missing-attribute]
        self.iterations = 0

    def __call__(self, values: dict[str, np.ndarray]) -> np.ndarray:
        q, l = _factor_vectors(self.family, values)
        _, b, _, _ = _conic(self.A, l, self.u)
        self.solver.update(q=q, b=b)
        solution = self.solver.solve()
        self.iterations = solution.iterations
        if "Solved" not in str(solution.status):
            raise RuntimeError(f"clarabel returned {solution.status}")
        return np.asarray(solution.x)[self.w]


def _factor_vectors(family: FactorPortfolio, values: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The per-solve ``q`` and ``l`` of :func:`factor_qp`."""
    n, k = family.n, 0 if family.dense else family.factors
    w0 = values["w0"]
    q = np.concatenate([-values["mu"], np.zeros(k), np.full(n, family.cost)])
    return q, np.concatenate([np.ones(1), np.zeros(k), np.zeros(n), -w0, w0])


class osqp_factor:
    """OSQP on :func:`factor_qp`, set up once, warm-started from the previous
    solve (the backtest's natural form)."""

    def __init__(self, family: FactorPortfolio, risk_aversion: float | None = None, tolerance: float = 1e-6) -> None:
        import osqp

        self.family = family
        P, q, A, l, u, self.w = factor_qp(family, family.sample(0), risk_aversion)
        self.solver = osqp.OSQP()
        self.solver.setup(
            sp.triu(P, format="csc"),
            q,
            A,
            l,
            u,
            eps_abs=tolerance,
            eps_rel=tolerance,
            polishing=True,
            warm_starting=True,
            max_iter=200_000,
            verbose=False,
        )
        self.iterations = 0

    def __call__(self, values: dict[str, np.ndarray]) -> np.ndarray:
        q, l = _factor_vectors(self.family, values)
        self.solver.update(q=q, l=l)
        result = self.solver.solve(raise_error=False)
        self.iterations = int(result.info.iter)
        return np.asarray(result.x)[self.w]


def cvar_lp(family: CVaRPortfolio, values: dict[str, np.ndarray], risk_weight: float | None = None):
    """The Rockafellar-Uryasev LP: ``x = (w, zeta, u)``, minimize ``-mu'w +
    lam (zeta + sum(u) / ((1 - beta) T))`` subject to ``u_t + zeta + r_t'w >=
    0``, ``u >= 0``, the budget and the box. Returns ``c, A, l, u, lo, hi``
    for ``l <= Ax <= u, lo <= x <= hi``."""
    n, t = family.n, family.scenarios
    lam = family.risk_weight if risk_weight is None else risk_weight
    c = np.concatenate([-values["mu"], [lam], np.full(t, lam / ((1.0 - family.beta) * t))])
    A = sp.vstack(
        [
            sp.hstack([sp.csr_matrix(family.returns), sp.csr_matrix(np.ones((t, 1))), sp.identity(t)]),
            sp.hstack([sp.csr_matrix(np.ones((1, n))), sp.csr_matrix((1, 1 + t))]),
        ],
        format="csc",
    )
    lower = np.concatenate([np.zeros(t), [1.0]])
    upper = np.concatenate([np.full(t, np.inf), [1.0]])
    lo = np.concatenate([np.zeros(n), [-np.inf], np.zeros(t)])
    hi = np.concatenate([np.full(n, family.max_weight), [np.inf], np.full(t, np.inf)])
    return c, A, lower, upper, lo, hi


def highs_cvar(family: CVaRPortfolio, values: dict[str, np.ndarray], solver: str = "ipm", risk_weight: float | None = None, tolerance: float = 1e-8):
    """HiGHS on :func:`cvar_lp`: ``solver`` is ``ipm`` (with crossover),
    ``simplex`` or ``pdlp``. Returns ``w``, the solve seconds and iterations."""
    import highspy

    c, A, lower, upper, lo, hi = cvar_lp(family, values, risk_weight)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("solver", solver)
    h.setOptionValue("threads", 1)
    for name in ("primal_feasibility_tolerance", "dual_feasibility_tolerance", "ipm_optimality_tolerance", "pdlp_optimality_tolerance"):
        h.setOptionValue(name, tolerance)
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = A.shape[1], A.shape[0]
    lp.col_cost_, lp.col_lower_, lp.col_upper_ = c, lo, hi
    lp.row_lower_, lp.row_upper_ = lower, upper
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
    h.passModel(lp)
    start = time.perf_counter()
    h.run()
    elapsed = time.perf_counter() - start
    info = h.getInfo()
    iterations = info.ipm_iteration_count if solver == "ipm" else info.simplex_iteration_count if solver == "simplex" else info.pdlp_iteration_count
    return np.asarray(h.getSolution().col_value)[: family.n], elapsed, int(iterations)


def clarabel_cvar(family: CVaRPortfolio, values: dict[str, np.ndarray], risk_weight: float | None = None, tolerance: float = IPM_TOLERANCE):
    """Clarabel on :func:`cvar_lp`; returns ``w``, seconds and iterations."""
    import clarabel

    c, A, lower, upper, lo, hi = cvar_lp(family, values, risk_weight)
    m = A.shape[1]
    bounds = sp.identity(m, format="csc")
    full = sp.vstack([A, bounds], format="csc")
    a, b, zero, nonneg = _conic(full, np.concatenate([lower, lo]), np.concatenate([upper, hi]))
    settings = clarabel.DefaultSettings()  # ty: ignore[missing-attribute]
    settings.verbose = False
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = tolerance
    cones = [clarabel.ZeroConeT(zero), clarabel.NonnegativeConeT(nonneg)]  # ty: ignore[missing-attribute]
    start = time.perf_counter()
    solver = clarabel.DefaultSolver(sp.csc_matrix((m, m)), c, a, b, cones, settings)  # ty: ignore[missing-attribute]
    solution = solver.solve()
    elapsed = time.perf_counter() - start
    return np.asarray(solution.x)[: family.n], elapsed, int(solution.iterations)


@functools.cache
def _kernels():  # pragma: no cover (compiled by numba, so not traced)
    """Numba kernels for the first-order methods, compiled on first use."""
    import numba

    prange: Any = numba.prange  # ty releases disagree on whether prange is iterable

    @numba.njit(fastmath=True, cache=True)
    def newton(z, w0, c, lo, hi, budget, t, a, b):
        """The shift ``t`` such that ``clamp(w0 + soft(z - t - w0, c), lo, hi)``
        sums to ``budget``, given a bracket ``a < t* < b``.

        The sum is nonincreasing and piecewise linear in ``t`` with slope
        minus the number of coordinates off their bounds and outside the
        dead zone, so a Newton search from the previous shift, kept inside
        the bracket, lands on it in two or three passes.
        """
        n = len(z)
        if not a < t < b:
            t = 0.5 * (a + b)
        for _ in range(200):
            # branch-free so the pass vectorizes
            total, free = 0.0, 0.0
            for i in range(n):
                r = z[i] - t - w0[i]
                soft = max(r - c, 0.0) + min(r + c, 0.0)
                x = min(max(w0[i] + soft, lo[i]), hi[i])
                total += x
                free += 1.0 if (x > lo[i]) and (x < hi[i]) and (soft != 0.0) else 0.0
            excess = total - budget
            if excess == 0.0:
                break
            if excess > 0:
                a = t
            else:
                b = t
            step = t + excess / free if free > 0.0 else 0.5 * (a + b)
            t_next = step if a < step < b else 0.5 * (a + b)
            if t_next == t or b - a <= 1e-15 * (1.0 + abs(t)):
                break
            t = t_next
        return t

    @numba.njit(fastmath=True, cache=True)
    def finish(z, w0, c, lo, hi, t, x, y, tk):
        """Write the prox at shift ``t`` over ``z`` (it becomes ``x+``), test
        for a restart (``(y - x+)'(x+ - x) > 0``) and take the momentum step
        into ``x`` and ``y``, in two passes. Returns the new ``tk`` and the
        largest ``|x+ - y|``."""
        n = len(z)
        dot, change = 0.0, 0.0
        for i in range(n):
            r = z[i] - t - w0[i]
            v = min(max(w0[i] + max(r - c, 0.0) + min(r + c, 0.0), lo[i]), hi[i])
            z[i] = v
            dot += (y[i] - v) * (v - x[i])
            change = max(change, abs(v - y[i]))
        if dot > 0.0:
            tk, beta = 1.0, 0.0
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tk * tk))
            beta = (tk - 1.0) / t_next
            tk = t_next
        for i in range(n):
            y[i] = z[i] + beta * (z[i] - x[i])
            x[i] = z[i]
        return tk, change

    @numba.njit(fastmath=True, cache=True)
    def fista_factor(g, d, scale, step, mu, w0, c, lo, hi, budget, x0, tol, max_iter, out):
        """One solve with ``S = GG' + diag(d)``; ``scale`` is ``2 gamma`` and
        ``c`` the soft threshold (cost times step). Returns the iterations taken."""
        n, k = g.shape
        x, y = x0.copy(), x0.copy()
        z, u = np.empty(n), np.empty(k)
        tk, t = 1.0, 0.0
        for it in range(max_iter):
            u[:] = 0.0
            for i in range(n):
                yi = y[i]
                for j in range(k):
                    u[j] += g[i, j] * yi
            a, b = np.inf, -np.inf
            for i in range(n):
                acc = d[i] * y[i]
                for j in range(k):
                    acc += g[i, j] * u[j]
                zi = y[i] - step * (scale * acc - mu[i])
                z[i] = zi
                a = min(a, zi - c - hi[i])
                b = max(b, zi + c - lo[i])
            t = newton(z, w0, c, lo, hi, budget, t, a, b)
            tk, change = finish(z, w0, c, lo, hi, t, x, y, tk)
            if change <= tol:
                out[:] = x
                return it + 1
        out[:] = x
        return max_iter

    @numba.njit(fastmath=True, cache=True)
    def fista_dense(s, scale, step, mu, w0, c, lo, hi, budget, x0, tol, max_iter, out):
        """One solve with a dense ``S`` (row-major, symmetric)."""
        n = s.shape[0]
        x, y = x0.copy(), x0.copy()
        z = np.empty(n)
        tk, t = 1.0, 0.0
        for it in range(max_iter):
            a, b = np.inf, -np.inf
            for i in range(n):
                acc = 0.0
                for j in range(n):
                    acc += s[i, j] * y[j]
                zi = y[i] - step * (scale * acc - mu[i])
                z[i] = zi
                a = min(a, zi - c - hi[i])
                b = max(b, zi + c - lo[i])
            t = newton(z, w0, c, lo, hi, budget, t, a, b)
            tk, change = finish(z, w0, c, lo, hi, t, x, y, tk)
            if change <= tol:
                out[:] = x
                return it + 1
        out[:] = x
        return max_iter

    @numba.njit(fastmath=True, parallel=True, cache=True)
    def fista_rows(sy, d, scale, step, mu, w0, c, lo, hi, budget, shift, x, y, tk, tol, done, work):
        """One batched iteration after the product ``sy = y S`` (or ``y G G'``):
        gradient step, prox, restart and momentum for every unfinished row.
        ``work`` is a scratch row per solve."""
        rows, n = y.shape
        for r in prange(rows):
            if done[r]:
                continue
            z = work[r]
            a, b = np.inf, -np.inf
            for i in range(n):
                zi = y[r, i] - step[r] * (scale[r] * (sy[r, i] + d[i] * y[r, i]) - mu[r, i])
                z[i] = zi
                a = min(a, zi - c[r] - hi[i])
                b = max(b, zi + c[r] - lo[i])
            shift[r] = newton(z, w0[r], c[r], lo, hi, budget, shift[r], a, b)
            tk[r], change = finish(z, w0[r], c[r], lo, hi, shift[r], x[r], y[r], tk[r])
            if change <= tol:
                done[r] = True

    @numba.njit(fastmath=True, cache=True)
    def project_box_budget(v, lo, hi, budget, out):
        """Euclidean projection onto ``lo <= x <= hi, sum(x) == budget``."""
        n = len(v)
        zero = np.zeros(n)
        a, b = np.inf, -np.inf
        for i in range(n):
            a = min(a, v[i] - hi[i])
            b = max(b, v[i] - lo[i])
        t = newton(v, zero, 0.0, lo, hi, budget, 0.0, a, b)
        for i in range(n):
            out[i] = min(max(v[i] - t, lo[i]), hi[i])
        return t

    @numba.njit(fastmath=True, cache=True)
    def pdhg_step(r, scale_zeta, mu, lam, ybar_max, tau, sigma, w, zeta, y, rw, w_new, lo, hi):
        """One PDHG iteration on ``min_{w, zeta} max_y -mu'w + lam (zeta (1 -
        sum y) - y'Rw)``, ``y`` in ``[0, ybar_max]``; ``zeta`` is stored scaled
        by ``scale_zeta``. ``rw`` holds ``Rw`` for the current ``w`` and is
        updated. Returns the new ``zeta``."""
        t, n = r.shape
        # primal: gradient of the coupling in w is -lam R'y, in zeta' lam s (1 - sum y)
        grad = np.empty(n)
        for j in range(n):
            grad[j] = -mu[j]
        total_y = 0.0
        for s in range(t):
            ys = y[s]
            total_y += ys
            if ys != 0.0:
                for j in range(n):
                    grad[j] -= lam * ys * r[s, j]
        v = np.empty(n)
        for j in range(n):
            v[j] = w[j] - tau * grad[j]
        project_box_budget(v, lo, hi, 1.0, w_new)
        zeta_new = zeta - tau * lam * scale_zeta * (1.0 - total_y)
        # dual: ascent on lam (-R(2w_new - w) - s(2 zeta_new - zeta))
        for s in range(t):
            acc = 0.0
            for j in range(n):
                acc += r[s, j] * w_new[j]
            extrapolated = 2.0 * acc - rw[s]
            rw[s] = acc
            value = y[s] + sigma * lam * (-extrapolated - scale_zeta * (2.0 * zeta_new - zeta))
            y[s] = min(max(value, 0.0), ybar_max)
        for j in range(n):
            w[j] = w_new[j]
        return zeta_new

    @numba.njit(fastmath=True, parallel=True, cache=True)
    def pdhg_primal_rows(rty, total_y, mu, lam, scale_zeta, tau, w, zeta, w_new, lo, hi, done):
        """Batched primal half-step after the product ``rty = Y R`` (rows are solves)."""
        rows, n = w.shape
        for b in prange(rows):
            if done[b]:
                continue
            v = np.empty(n)
            for j in range(n):
                v[j] = w[b, j] - tau[b] * (-mu[b, j] - lam[b] * rty[b, j])
            project_box_budget(v, lo, hi, 1.0, w_new[b])
            zeta[b] = zeta[b] - tau[b] * lam[b] * scale_zeta * (1.0 - total_y[b])

    @numba.njit(fastmath=True, parallel=True, cache=True)
    def fista_factor_many(g, d, scale, step, mu, w0, c, lo, hi, budget, x0, tol, max_iter, out, iterations):
        """:func:`fista_factor` on every row at once, one row per thread, all
        reading the same ``G``."""
        for r in prange(mu.shape[0]):
            iterations[r] = fista_factor(g, d, scale[r], step[r], mu[r], w0[r], c[r], lo, hi, budget, x0[r], tol, max_iter, out[r])

    @numba.njit(fastmath=True, parallel=True, cache=True)
    def fista_dense_many(s, scale, step, mu, w0, c, lo, hi, budget, x0, tol, max_iter, out, iterations):
        for r in prange(mu.shape[0]):
            iterations[r] = fista_dense(s, scale[r], step[r], mu[r], w0[r], c[r], lo, hi, budget, x0[r], tol, max_iter, out[r])

    return (
        fista_factor,
        fista_dense,
        fista_rows,
        pdhg_step,
        pdhg_primal_rows,
        project_box_budget,
        fista_factor_many,
        fista_dense_many,
    )


@dataclass(frozen=True)
class Timing:
    """One timed run: ``seconds`` wall time for ``solves`` solves, the
    iterations of each solve, and the worst errors against a reference over
    the solves checked: ``weight_error`` ``max |w - w*|`` and
    ``objective_error`` ``(f - f*) / max(1e-3, |f*|)`` (signed: negative
    means better than the reference, which happens within its tolerance)."""

    form: str
    solves: int
    seconds: float
    iterations: list[int] = field(default_factory=list)
    weight_error: float = float("nan")
    objective_error: float = float("nan")

    @property
    def us_per_solve(self) -> float:
        return self.seconds / self.solves * 1e6


def _box(family) -> tuple[np.ndarray, np.ndarray]:
    return np.zeros(family.n), np.full(family.n, family.max_weight)


def fista(
    family: FactorPortfolio,
    values: dict[str, np.ndarray],
    tol: float = 1e-9,
    max_iter: int = 100_000,
    x0: np.ndarray | None = None,
    risk_aversion: float | None = None,
    step: float | None = None,
) -> tuple[np.ndarray, int]:
    """One solve of a :class:`FactorPortfolio` by accelerated proximal
    gradient with adaptive restart, compiled with numba, matrix-vector form.

    Stops when no weight moves by more than ``tol`` in an iteration.
    ``x0`` warm-starts it (default: the previous weights ``w0``). ``step`` is
    ``1 / L`` (computed with :func:`lipschitz` when omitted).
    Returns the weights and the iterations taken.
    """
    fista_factor, fista_dense, *_ = _kernels()
    gamma = family.risk_aversion if risk_aversion is None else risk_aversion
    if step is None:
        step = 1.0 / lipschitz(family, gamma)
    lo, hi = _box(family)
    w0 = values["w0"]
    start = np.ascontiguousarray(w0 if x0 is None else x0, dtype=np.float64)
    c = family.cost * step
    out = np.empty(family.n)
    if family.dense:
        iterations = fista_dense(family.covariance, 2.0 * gamma, step, values["mu"], w0, c, lo, hi, 1.0, start, tol, max_iter, out)
    else:
        iterations = fista_factor(
            family.loadings, family.specific_variance, 2.0 * gamma, step, values["mu"], w0, c, lo, hi, 1.0, start, tol, max_iter, out
        )
    return out, int(iterations)


def _tol(tol: float, dtype) -> float:
    """A single-precision product cannot resolve steps much below 1e-8 on
    weights near 1e-2; stop there instead of stalling."""
    return max(tol, 1e-8) if dtype == np.float32 else tol


def fista_threads(
    family: FactorPortfolio,
    mu: np.ndarray,
    w0: np.ndarray,
    x0: np.ndarray | None = None,
    risk_aversion: np.ndarray | None = None,
    tol: float = 1e-9,
    max_iter: int = 100_000,
    dtype=np.float64,
    steps: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Many solves, one row each, each run whole by :func:`fista` on its own
    thread (every core), all threads reading one copy of ``G`` (or ``S``),
    stored as ``dtype``. Returns the weights and each row's iterations."""
    kernels = _kernels()
    rows, n = mu.shape
    gamma = np.full(rows, family.risk_aversion) if risk_aversion is None else np.asarray(risk_aversion, dtype=np.float64)
    if steps is None:
        steps = 1.0 / (gamma * lipschitz(family, 1.0))
    steps = np.asarray(steps, dtype=np.float64)
    lo, hi = _box(family)
    start = np.ascontiguousarray(w0 if x0 is None else x0, dtype=np.float64)
    c = family.cost * steps
    out = np.empty((rows, n))
    iterations = np.zeros(rows, dtype=np.int64)
    w0 = np.ascontiguousarray(w0, dtype=np.float64)
    mu = np.ascontiguousarray(mu, dtype=np.float64)
    if family.dense:
        s = np.ascontiguousarray(family.covariance.astype(dtype))
        kernels[7](s, 2.0 * gamma, steps, mu, w0, c, lo, hi, 1.0, start, tol, max_iter, out, iterations)
    else:
        g = np.ascontiguousarray(family.loadings.astype(dtype))
        kernels[6](g, family.specific_variance, 2.0 * gamma, steps, mu, w0, c, lo, hi, 1.0, start, tol, max_iter, out, iterations)
    return out, iterations


def fista_batch(
    family: FactorPortfolio,
    mu: np.ndarray,
    w0: np.ndarray,
    x0: np.ndarray | None = None,
    risk_aversion: np.ndarray | None = None,
    tol: float = 1e-9,
    max_iter: int = 100_000,
    dtype=np.float64,
    steps: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Many solves sharing ``G`` (or the dense ``S``), one row each, with the
    products as matrix-matrix products (BLAS on every core) and the prox in
    parallel over rows. ``risk_aversion`` is per row (default: the family's).
    Rows that converge stop updating; the working set is compacted when a
    quarter of it is done. ``dtype`` float32 runs the products in single
    precision. Returns the weights and each row's iterations."""
    fista_rows = _kernels()[2]
    rows, n = mu.shape
    gamma = np.full(rows, family.risk_aversion) if risk_aversion is None else np.asarray(risk_aversion, dtype=np.float64)
    if steps is None:
        unit = lipschitz(family, 1.0)
        steps = 1.0 / (gamma * unit)
    lo, hi = _box(family)
    d = np.zeros(n) if family.dense else family.specific_variance
    if family.dense:
        s = family.covariance.astype(dtype)
    else:
        g = np.ascontiguousarray(family.loadings.astype(dtype))
        g_t = np.ascontiguousarray(g.T)
    out = np.empty((rows, n))
    iterations = np.zeros(rows, dtype=np.int64)
    active = np.arange(rows)
    x = np.array(w0 if x0 is None else x0, dtype=np.float64)
    y = x.copy()
    tk, shift = np.ones(rows), np.zeros(rows)
    sc, st, mu_a, w0_a = 2.0 * gamma, np.asarray(steps, dtype=np.float64), np.asarray(mu, dtype=np.float64), np.asarray(w0, dtype=np.float64)
    c = family.cost * st
    work = np.empty((rows, n))
    done = np.zeros(rows, dtype=np.bool_)
    for it in range(max_iter):
        yd = y.astype(dtype, copy=False)
        sy = (yd @ s) if family.dense else ((yd @ g) @ g_t)
        newly = done.copy()
        fista_rows(sy.astype(np.float64, copy=False), d, sc, st, mu_a, w0_a, c, lo, hi, 1.0, shift, x, y, tk, tol, done, work)
        finished = done & ~newly
        iterations[active[finished]] = it + 1
        if done.all():
            out[active] = x
            break
        if done.sum() * 4 >= len(done):
            out[active[done]] = x[done]
            keep = ~done
            active, x, y, tk, shift = active[keep], x[keep], y[keep], tk[keep], shift[keep]
            sc, st, mu_a, w0_a, c, work = sc[keep], st[keep], mu_a[keep], w0_a[keep], c[keep], work[keep]
            done = np.zeros(len(active), dtype=np.bool_)
    else:
        out[active] = x
        iterations[active[~done]] = max_iter
    return out, iterations


@dataclass(frozen=True)
class PDHGSettings:
    """Restarted PDHG (PDLP's restart scheme on the plain duality gap, which
    is finite here because every variable is bounded). ``check`` is how
    often the gap is evaluated; ``tol`` the gap to stop at, relative to
    ``|primal| + |dual|``."""

    tol: float = 1e-6
    max_iter: int = 200_000
    check: int = 64
    sufficient: float = 0.2
    necessary: float = 0.8
    artificial: float = 0.36
    zeta_bound: float = 1.0


def _cvar_gap(family: CVaRPortfolio, mu, lam, w, zeta_scaled, y, scale_zeta, rw, ybar_max, zeta_bound):
    """Primal value at ``(w, zeta)``, dual value at ``y`` and the gap."""
    zeta = zeta_scaled * scale_zeta
    losses = -rw
    primal = -mu @ w + lam * (zeta + np.maximum(losses - zeta, 0.0).sum() * ybar_max)
    # dual: min over the box-budget set of the linear term, plus the zeta term at its bound
    g = -mu - lam * (y @ family.returns)
    order = np.argsort(g)
    w_min = np.zeros(family.n)
    remaining = 1.0
    for j in order:
        take = min(family.max_weight, remaining)
        w_min[j] = take
        remaining -= take
        if remaining <= 0:
            break
    slack = 1.0 - y.sum()
    dual = g @ w_min + lam * min(zeta_bound * slack, -zeta_bound * slack)
    return float(primal), float(dual)


def pdhg(
    family: CVaRPortfolio,
    values: dict[str, np.ndarray],
    settings: PDHGSettings | None = None,
    risk_weight: float | None = None,
    norm: float | None = None,
) -> tuple[np.ndarray, int]:
    """One solve of a :class:`CVaRPortfolio` by restarted PDHG, matrix-vector
    form, compiled with numba. ``norm`` is ``||[R, s 1]||_2`` (computed when
    omitted). Returns the weights and the iterations taken."""
    pdhg_step = _kernels()[3]
    settings = settings or PDHGSettings()
    r, n, t = family.returns, family.n, family.scenarios
    lam = family.risk_weight if risk_weight is None else risk_weight
    mu = values["mu"]
    lo, hi = _box(family)
    scale_zeta = float(np.linalg.norm(r, axis=0).mean() / math.sqrt(t))
    if norm is None:
        norm = _coupling_norm(r, scale_zeta)
    ybar_max = 1.0 / ((1.0 - family.beta) * t)
    omega = 1.0
    w = np.full(n, 1.0 / n)
    zeta, y = 0.0, np.zeros(t)
    rw = r @ w
    w_new = np.empty(n)
    w_sum, zeta_sum, y_sum, count = np.zeros(n), 0.0, np.zeros(t), 0
    last_gap, candidate_gap_prev = math.inf, math.inf
    restart_w, restart_y = w.copy(), y.copy()
    since = 0
    for it in range(1, settings.max_iter + 1):
        eta = 0.95 / (lam * norm)
        tau, sigma = eta / omega, eta * omega
        zeta = pdhg_step(r, scale_zeta, mu, lam, ybar_max, tau, sigma, w, zeta, y, rw, w_new, lo, hi)
        w_sum += w
        zeta_sum += zeta
        y_sum += y
        count += 1
        since += 1
        if it % settings.check:
            continue
        p_cur, d_cur = _cvar_gap(family, mu, lam, w, zeta, y, scale_zeta, rw, ybar_max, settings.zeta_bound)
        w_avg, zeta_avg, y_avg = w_sum / count, zeta_sum / count, y_sum / count
        rw_avg = r @ w_avg
        p_avg, d_avg = _cvar_gap(family, mu, lam, w_avg, zeta_avg, y_avg, scale_zeta, rw_avg, ybar_max, settings.zeta_bound)
        gap_cur, gap_avg = p_cur - d_cur, p_avg - d_avg
        use_avg = gap_avg < gap_cur
        gap = min(gap_cur, gap_avg)
        if gap <= settings.tol * (abs(p_cur) + abs(d_cur)):
            return (w_avg if use_avg else w.copy()), it
        if (
            gap <= settings.sufficient * last_gap
            or (gap <= settings.necessary * last_gap and gap > candidate_gap_prev)
            or since >= settings.artificial * it
        ):
            if use_avg:
                w[:], zeta, y[:], rw[:] = w_avg, zeta_avg, y_avg, rw_avg
            dx = np.linalg.norm(w - restart_w)
            dy = np.linalg.norm(y - restart_y)
            if dx > 1e-12 and dy > 1e-12:
                omega = math.exp(0.5 * math.log(dy / dx) + 0.5 * math.log(omega))
            restart_w, restart_y = w.copy(), y.copy()
            w_sum[:], zeta_sum, y_sum[:], count, since = 0.0, 0.0, 0.0, 0, 0
            last_gap, candidate_gap_prev = gap, math.inf
        else:
            candidate_gap_prev = gap
    return w.copy(), settings.max_iter


def _coupling_norm(r: np.ndarray, scale_zeta: float) -> float:
    """``||[R, s 1]||_2`` by Lanczos on the Gram operator."""
    from scipy.sparse.linalg import eigsh

    n = r.shape[1]

    def apply(v):
        v = v.ravel()
        rv = r @ v[:n] + scale_zeta * v[n]
        return np.concatenate([r.T @ rv, [scale_zeta * rv.sum()]])

    value = eigsh(_Operator(n + 1, apply), k=1, which="LA", tol=1e-8, return_eigenvectors=False)[0]
    return float(math.sqrt(value) * (1.0 + 1e-6))


def pdhg_batch(
    family: CVaRPortfolio,
    mu: np.ndarray,
    risk_weight: np.ndarray,
    iterations: int,
    dtype=np.float64,
) -> np.ndarray:
    """``iterations`` of plain PDHG (fixed primal weight 1, no restarts) for
    many solves sharing ``R``, rows are solves, with the products as
    matrix-matrix products. This is the throughput form: it times an
    iteration across a batch; :func:`pdhg` gives the iteration count."""
    pdhg_primal_rows = _kernels()[4]
    r = family.returns.astype(dtype)
    rows, n = mu.shape
    t = family.scenarios
    lo, hi = _box(family)
    scale_zeta = float(np.linalg.norm(family.returns, axis=0).mean() / math.sqrt(t))
    norm = _coupling_norm(family.returns, scale_zeta)
    lam = np.asarray(risk_weight, dtype=np.float64)
    tau = 0.95 / (lam * norm)
    sigma = tau
    ybar_max = 1.0 / ((1.0 - family.beta) * t)
    w = np.full((rows, n), 1.0 / n)
    w_new = np.empty_like(w)
    zeta = np.zeros(rows)
    y = np.zeros((rows, t))
    rw = (w.astype(dtype) @ r.T).astype(np.float64)
    done = np.zeros(rows, dtype=np.bool_)
    for _ in range(iterations):
        rty = (y.astype(dtype, copy=False) @ r).astype(np.float64, copy=False)
        zeta_old = zeta.copy()
        pdhg_primal_rows(rty, y.sum(axis=1), mu, lam, scale_zeta, tau, w, zeta, w_new, lo, hi, done)
        rw_new = (w_new.astype(dtype, copy=False) @ r.T).astype(np.float64, copy=False)
        extrapolated = 2.0 * rw_new - rw
        y = np.clip(y + (sigma * lam)[:, None] * (-extrapolated - scale_zeta * (2.0 * zeta - zeta_old)[:, None]), 0.0, ybar_max)
        rw = rw_new
        w, w_new = w_new, w
    return w


def fixed_point_fista(
    family: FactorPortfolio,
    values: dict[str, np.ndarray],
    iterations: int,
    data_bits: int = 18,
    word_bits: int = 25,
    step: float | None = None,
    bisection_steps: int | None = None,
) -> tuple[np.ndarray, dict]:
    """The factor method in exact integer arithmetic, as a card would run it.

    Formats: the data matrix ``H = sqrt(2 gamma / L) G`` is a signed
    ``data_bits`` word with a power-of-two scale chosen so its largest entry
    fits; weights and every vector in weight units (``y``, ``z``, ``x``,
    ``w0``, the soft threshold, ``mu / L``) are signed ``word_bits`` words
    with ``word_bits - 2`` fractional bits; the factor vector ``u = H'y`` is
    a ``word_bits`` word with its own power-of-two scale. Products are exact
    and accumulate exactly (``data_bits x word_bits`` fits one DSP48 for 18
    x 25, or 18 x 27 on DSP48E2), rounded once to nearest. The specific term
    is ``y - (2 gamma d / L) y`` with the coefficient an 18-bit fraction.
    Momentum comes from a table indexed by iterations since restart, as an
    18-bit fraction; the restart test is the sign of an exact dot product;
    the budget shift is found by bisection over ``bisection_steps`` rounds
    (default ``word_bits + 4``). Iterations are fixed (no convergence test).

    Returns the weights and a dict: ``overflow`` (any saturation),
    ``accumulator_bits`` (the widest exact sum formed, sign included, for
    the DSP48's 48-bit accumulator) and the formats.
    """
    if family.dense:
        raise ValueError("fixed_point_fista models the factor form")
    gamma = family.risk_aversion
    if step is None:
        step = 1.0 / lipschitz(family)
    steps = bisection_steps or word_bits + 4
    fw = word_bits - 2
    word_max = (1 << (word_bits - 1)) - 1
    flags = {"overflow": False, "accumulator_bits": 0}

    def to_word(a: np.ndarray, frac: int) -> np.ndarray:
        q = np.round(np.asarray(a, dtype=np.float64) * 2.0**frac)
        if np.any(np.abs(q) > word_max):
            flags["overflow"] = True
        return np.clip(q, -word_max - 1, word_max).astype(np.int64)

    def shift_round(v: np.ndarray, bits: int) -> np.ndarray:
        """Drop ``bits`` from an exact sum, to nearest, ties up; saturate to the word."""
        flags["accumulator_bits"] = max(flags["accumulator_bits"], int(np.max(np.abs(v))).bit_length() + 1)
        out = (v + (1 << (bits - 1))) >> bits if bits > 0 else v << -bits
        if np.any(np.abs(out) > word_max):
            flags["overflow"] = True
        return np.clip(out, -word_max - 1, word_max)

    h = family.loadings * math.sqrt(2.0 * gamma * step)
    data_max = (1 << (data_bits - 1)) - 1
    fh = data_bits - 1 - math.ceil(math.log2(np.abs(h).max()))
    hq = np.clip(np.round(h * 2.0**fh), -data_max - 1, data_max).astype(np.int64)
    # u = H'y carries fu fractional bits, the most that keep |u| <= max|H| ||y||_1 in the word with ||y||_1 <= 4
    # (sum(y) is 1 and momentum overshoots little); a larger u saturates and sets the overflow flag.
    bound_u = np.abs(h).max() * 4.0
    fu = word_bits - 1 - math.ceil(math.log2(bound_u))
    coeff_frac = 17
    coeff = np.round((2.0 * gamma * step * family.specific_variance) * 2.0**coeff_frac).astype(np.int64)
    w0 = to_word(values["w0"], fw)
    c = to_word(values["mu"] * step, fw)
    thr = to_word(np.full(family.n, family.cost * step), fw)
    lo = np.zeros(family.n, dtype=np.int64)
    hi = to_word(np.full(family.n, family.max_weight), fw)
    budget = 1 << fw
    momentum_frac = 17
    table, tk = [], 1.0
    for _ in range(iterations + 1):
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tk * tk))
        table.append(round((tk - 1.0) / t_next * 2**momentum_frac))
        tk = t_next

    def prox(z: np.ndarray) -> np.ndarray:
        def clamp_at(t: int) -> np.ndarray:
            r = z - t - w0
            r = np.where(r > thr, r - thr, np.where(r < -thr, r + thr, 0))
            return np.clip(w0 + r, lo, hi)

        a, b = int(np.min(z - thr - hi)), int(np.max(z + thr - lo))
        for _ in range(steps):
            mid = (a + b) >> 1
            if int(clamp_at(mid).sum()) > budget:
                a = mid
            else:
                b = mid
        return clamp_at((a + b) >> 1)

    x = w0.copy()
    y = w0.copy()
    since = 0
    for _ in range(iterations):
        u = shift_round(hq.T @ y, fh + fw - fu)
        hu = shift_round(hq @ u, fh + fu - fw)
        specific = shift_round(coeff * y, coeff_frac)
        z = y - hu - specific + c
        x_next = prox(z)
        if int(np.dot(y - x_next, x_next - x)) > 0:
            since = 0
            y = x_next.copy()
        else:
            beta = table[since]
            since += 1
            y = x_next + shift_round(beta * (x_next - x), momentum_frac)
        x = x_next
    flags.update(data_bits=data_bits, word_bits=word_bits, data_fraction=fh, weight_fraction=fw, factor_fraction=fu)
    return x / 2.0**fw, flags


DENSE_IPM_LIMIT = 1000
"""Above this many assets the dense QP's KKT factorization takes Clarabel
minutes per iteration; the dense reference is then the first-order method
run until no weight moves by 1e-13."""


def _reference_factor(family: FactorPortfolio, values: dict[str, np.ndarray], risk_aversion: float | None = None) -> tuple[np.ndarray, float]:
    """Clarabel at 1e-10, then the first-order method from that point until
    no weight moves by 1e-13; whichever objective is lower. Clarabel alone
    leaves weight errors near 1e-6 at these sizes. See :data:`DENSE_IPM_LIMIT`."""
    gamma = family.risk_aversion if risk_aversion is None else risk_aversion
    if family.dense and family.n > DENSE_IPM_LIMIT:
        w, _ = fista(family, values, tol=1e-13, max_iter=1_000_000, risk_aversion=gamma)
        return w, family.objective(w, values, gamma)
    ipm = clarabel_factor(replace(family, risk_aversion=gamma), tolerance=1e-10)(values)
    polished, _ = fista(family, values, tol=1e-13, max_iter=1_000_000, x0=ipm, risk_aversion=gamma)
    candidates = [(family.objective(w, values, gamma), i, w) for i, w in enumerate((ipm, polished))]
    f, _, w = min(candidates)
    return w, f


def _errors(family, values_list, ws, references) -> tuple[float, float]:
    weight, objective = 0.0, -math.inf
    for values, w, (w_star, f_star) in zip(values_list, ws, references):
        weight = max(weight, float(np.max(np.abs(w - w_star))))
        objective = max(objective, (family.objective(w, values) - f_star) / max(1e-3, abs(f_star)))
    return weight, objective


_worker_state: dict = {}


def _init_worker(spec: dict, ready) -> None:
    """Set up the family and its step, compile the kernels, then wait for
    every worker, so nothing of setup falls in a timed region."""
    family = FactorPortfolio(**spec)
    _worker_state["family"] = family
    _worker_state["step"] = 1.0 / lipschitz(family)
    fista(family, family.sample(0), step=_worker_state["step"], max_iter=2)
    ready.wait()


def _ready(_: int) -> None:
    return None


def _solve_one(job: tuple) -> tuple[np.ndarray, int, float]:
    """A worker's solve: ``(kind, values, model, step)``. ``model`` is the
    seed of a factor model other than the family's (``None`` for the
    family's own) and ``step`` its ``1/L``."""
    kind, values, model, step = job
    family = _worker_state["family"] if model is None else replace(_worker_state["family"], seed=model)
    if model is not None:
        family = _worker_state.setdefault("models", {}).setdefault(model, family)
    start = time.perf_counter()
    if kind == "fista":
        w, it = fista(family, values, step=step or _worker_state["step"])
    else:
        if kind not in _worker_state:
            _worker_state[kind] = clarabel_factor(family) if kind == "clarabel" else osqp_factor(family)
        solver = _worker_state[kind]
        w, it = solver(values), solver.iterations
    return w, it, time.perf_counter() - start


def _pool(family: FactorPortfolio, processes: int):
    """A spawn pool of ``processes`` workers with one BLAS thread each,
    ready when it is returned."""
    names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")
    saved = {k: os.environ.get(k) for k in names}
    os.environ.update(dict.fromkeys(names, "1"))
    context = multiprocessing.get_context("spawn")
    try:
        pool = context.Pool(processes, initializer=_init_worker, initargs=(asdict(family), context.Barrier(processes)))
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    pool.map(_ready, range(processes))
    return pool


def bench_factor(family: FactorPortfolio, solvers: list[str], solves: int, processes: int, checked: int = 4, tol: float = 1e-9) -> list[Timing]:
    """Independent solves sharing the structure and the data matrix: each
    solver's throughput over ``solves`` on ``processes`` workers (one per
    core), and the batched first-order form on every core."""
    values_list = [family.sample(seed) for seed in range(solves)]
    references = [_reference_factor(family, v) for v in values_list[:checked]]
    out = []
    for name in solvers:
        if name in ("fista", "clarabel", "osqp"):
            with _pool(family, processes) as pool:
                if name != "fista":  # set up the IPM in every worker, outside the timed region
                    pool.map(_solve_one, [(name, values_list[0], None, None)] * (4 * processes), chunksize=1)
                start = time.perf_counter()
                answers = pool.map(_solve_one, [(name, v, None, None) for v in values_list], chunksize=1)
                seconds = time.perf_counter() - start
            ws = [a[0] for a in answers]
            its = [a[1] for a in answers]
            label = f"{name} ({processes} processes)"
        elif name in ("fista-batch", "fista-batch-f32", "fista-threads", "fista-threads-f32"):
            dtype = np.float32 if name.endswith("f32") else np.float64
            form = fista_threads if name.startswith("fista-threads") else fista_batch
            mu = np.stack([v["mu"] for v in values_list])
            w0 = np.stack([v["w0"] for v in values_list])
            form(family, mu[:8], w0[:8], tol=tol, dtype=dtype)
            start = time.perf_counter()
            x, its_a = form(family, mu, w0, tol=_tol(tol, dtype), dtype=dtype)
            seconds = time.perf_counter() - start
            ws, its = list(x), [int(i) for i in its_a]
            label = f"{name} (threads)"
        else:
            raise ValueError(f"unknown solver {name}")
        weight, objective = _errors(family, values_list[:checked], ws[:checked], references)
        out.append(Timing(label, solves, seconds, its, weight, objective))
    return out


def bench_single(family: FactorPortfolio, solvers: list[str], repeats: int = 3) -> list[Timing]:
    """One cold solve on one core (latency), best of ``repeats`` (one when a
    solve takes over 5 s)."""
    values = family.sample(0)
    ref = _reference_factor(family, values)
    out = []
    step = 1.0 / lipschitz(family)
    for name in solvers:
        best, w, it = math.inf, None, 0
        for _ in range(repeats):
            start = time.perf_counter()
            if name == "fista":
                w, it = fista(family, values, step=step)
            elif name == "clarabel":
                solver = clarabel_factor(family)
                w, it = solver(values), solver.iterations
            elif name == "osqp":
                solver = osqp_factor(family)
                w, it = solver(values), solver.iterations
            elif name == "skfolio":
                w, it = skfolio_factor(family, values), 0
            else:
                raise ValueError(name)
            best = min(best, time.perf_counter() - start)
            if best > 5.0:
                break
        assert w is not None
        weight, objective = _errors(family, [values], [w], [ref])
        out.append(Timing(f"{name} (1 core, setup included)", 1, best, [it], weight, objective))
    return out


def skfolio_factor(family: FactorPortfolio, values: dict[str, np.ndarray]) -> np.ndarray:
    """skfolio's ``MeanRisk`` (variance, maximize utility, transaction costs,
    weight bounds) on this family's exact moments: the factor model is
    passed as its covariance square root (``G``, ``sqrt(d)``), which is how
    skfolio's own factor priors reach the solver (a second-order cone over
    ``G'w`` and ``sqrt(d) w``); for ``dense`` the covariance is passed and
    skfolio takes its Cholesky factor."""
    from skfolio.optimization import MeanRisk, ObjectiveFunction
    from skfolio.prior import BasePrior, ReturnDistribution
    from skfolio.prior._model._covariance_sqrt import CovarianceSqrt

    sqrt = CovarianceSqrt(components=(family.loadings,), diagonal=np.sqrt(family.specific_variance))

    class FactorDistribution(ReturnDistribution):
        @property
        def covariance_sqrt(self) -> CovarianceSqrt:
            return sqrt

    distribution = ReturnDistribution if family.dense else FactorDistribution

    class Fixed(BasePrior):
        def __init__(self) -> None:
            pass

        def fit(self, X, y=None, **fit_params):
            self.return_distribution_ = distribution(mu=values["mu"], covariance=family.covariance, returns=np.asarray(X))
            return self

    model = MeanRisk(
        objective_function=ObjectiveFunction.MAXIMIZE_UTILITY,
        risk_aversion=family.risk_aversion,
        transaction_costs=family.cost,
        previous_weights=values["w0"],
        min_weights=0.0,
        max_weights=family.max_weight,
        prior_estimator=Fixed(),
        solver="CLARABEL",
        solver_params={"tol_gap_abs": IPM_TOLERANCE, "tol_gap_rel": IPM_TOLERANCE, "tol_feas": IPM_TOLERANCE},
    )
    model.fit(np.zeros((4, family.n)))
    return np.asarray(model.weights_)


def _chain(job: tuple) -> tuple[list[np.ndarray], list[int], float]:
    """A worker runs one backtest: each day's previous weights are the
    previous day's answer. ``kind`` is ``fista-cold`` (start each day from
    equal weights), ``fista-warm`` (from yesterday's answer), ``osqp-warm``
    or ``clarabel``."""
    kind, mu_path = job
    family = _worker_state["family"]
    w_prev = np.full(family.n, 1.0 / family.n)
    ws, its = [], []
    solver = osqp_factor(family) if kind == "osqp-warm" else clarabel_factor(family) if kind == "clarabel" else None
    start = time.perf_counter()
    for mu in mu_path:
        values = {"mu": mu, "w0": w_prev}
        if solver is not None:
            w, it = solver(values), solver.iterations
        else:
            x0 = np.full(family.n, 1.0 / family.n) if kind == "fista-cold" else w_prev
            w, it = fista(family, values, step=_worker_state["step"], x0=x0)
        ws.append(w)
        its.append(it)
        w_prev = w
    return ws, its, time.perf_counter() - start


def bench_backtest(
    family: FactorPortfolio, days: int, processes: int, solvers: list[str], chains: int = 32, tol: float = 1e-9, checked: int = 3
) -> list[Timing]:
    """Backtests of ``days`` days with a transaction cost, so each day's
    previous weights are the day before's answer and a backtest is a chain.
    One-solve forms run one chain per process (``processes`` chains at
    once); ``fista-batch-warm`` and ``fista-threads-warm`` step ``chains``
    chains together, warm, through :func:`fista_batch` or
    :func:`fista_threads`. Accuracy is checked on the first ``checked`` days
    of the first chain."""
    out = []
    for name in solvers:
        if name in ("fista-batch-warm", "fista-threads-warm"):
            form = fista_batch if name == "fista-batch-warm" else fista_threads
            paths = np.stack([family.alphas(days, seed) for seed in range(chains)])
            w_prev = np.full((chains, family.n), 1.0 / family.n)
            form(family, paths[:8, 0], w_prev[:8], tol=tol)
            ws_first, its = [], []
            start = time.perf_counter()
            for day in range(days):
                w, it = form(family, paths[:, day], w_prev, x0=w_prev, tol=tol)
                its += [int(i) for i in it]
                ws_first.append(w[0])
                w_prev = w
            seconds = time.perf_counter() - start
            solves, label = chains * days, f"{name} ({chains} chains, threads)"
            first_path = paths[0]
        else:
            paths = [family.alphas(days, seed) for seed in range(processes)]
            with _pool(family, processes) as pool:
                start = time.perf_counter()
                answers = pool.map(_chain, [(name, p) for p in paths], chunksize=1)
                seconds = time.perf_counter() - start
            ws_first = answers[0][0]
            its = [i for a in answers for i in a[1]]
            solves, label = processes * days, f"{name} ({processes} chains, 1 per process)"
            first_path = paths[0]
        w_prev = np.full(family.n, 1.0 / family.n)
        values_list, references = [], []
        for day in range(checked):
            values = {"mu": first_path[day], "w0": w_prev}
            values_list.append(values)
            references.append(_reference_factor(family, values))
            w_prev = ws_first[day]
        weight, objective = _errors(family, values_list, ws_first[:checked], references)
        out.append(Timing(label, solves, seconds, its, weight, objective))
    return out


def bench_frontier(family: FactorPortfolio, solvers: list[str], points: int = 50, tol: float = 1e-9, checked: int = 3) -> list[Timing]:
    """An efficient frontier: ``points`` risk aversions from 0.5 to 50 on
    one day's values, all sharing the structure and ``G``.
    ``fista-batch`` solves every point at once (cold), ``fista-warm-chain``
    walks the frontier on one core, each point warm from the last;
    ``clarabel`` divides the objective by the risk aversion so only ``q``
    changes and updates in place, one core."""
    gammas = np.geomspace(0.5, 50.0, points)
    values = family.sample(0)
    unit = lipschitz(family, 1.0)
    check = np.linspace(0, points - 1, checked).astype(int)
    references = {i: _reference_factor(family, values, float(gammas[i])) for i in check}
    out = []
    for name in solvers:
        if name.startswith(("fista-batch", "fista-threads")):
            dtype = np.float32 if name.endswith("f32") else np.float64
            form = fista_threads if name.startswith("fista-threads") else fista_batch
            mu, w0 = np.tile(values["mu"], (points, 1)), np.tile(values["w0"], (points, 1))
            form(family, mu[:8], w0[:8], risk_aversion=gammas[:8], tol=tol, dtype=dtype)
            start = time.perf_counter()
            x, it = form(family, mu, w0, risk_aversion=gammas, tol=_tol(tol, dtype), dtype=dtype, steps=1.0 / (gammas * unit))
            seconds = time.perf_counter() - start
            ws, its, label = list(x), [int(i) for i in it], f"{name} (threads)"
        elif name == "fista-warm-chain":
            fista(family, values, step=1.0 / (gammas[0] * unit), risk_aversion=float(gammas[0]))
            ws, its = [], []
            start = time.perf_counter()
            x0 = values["w0"]
            for g in gammas:
                w, it = fista(family, values, tol=tol, x0=x0, risk_aversion=float(g), step=1.0 / (g * unit))
                ws.append(w)
                its.append(it)
                x0 = w
            seconds = time.perf_counter() - start
            label = f"{name} (1 core)"
        elif name == "clarabel":
            base = replace(family, risk_aversion=1.0)
            solver = clarabel_factor(base)
            ws, its = [], []
            start = time.perf_counter()
            for g in gammas:
                w = _clarabel_scaled(solver, base, values, g)
                ws.append(w)
                its.append(solver.iterations)
            seconds = time.perf_counter() - start
            label = f"{name} (1 core, q updated in place)"
        else:
            raise ValueError(name)
        weight, objective = 0.0, -math.inf
        for i in check:
            w_star, f_star = references[i]
            weight = max(weight, float(np.max(np.abs(ws[i] - w_star))))
            objective = max(objective, (family.objective(ws[i], values, float(gammas[i])) - f_star) / max(1e-3, abs(f_star)))
        out.append(Timing(label, points, seconds, its, weight, objective))
    return out


def _clarabel_scaled(solver: clarabel_factor, base: FactorPortfolio, values: dict[str, np.ndarray], gamma: float) -> np.ndarray:
    """Solve at risk aversion ``gamma`` on a solver set up at 1, by dividing
    the linear terms (returns and cost) by ``gamma``."""
    q, l = _factor_vectors(base, values)
    n = base.n
    q = q / gamma
    _, b, _, _ = _conic(solver.A, l, solver.u)
    solver.solver.update(q=q, b=b)
    solution = solver.solver.solve()
    solver.iterations = solution.iterations
    return np.asarray(solution.x)[:n]


def bench_per_solve_data(family: FactorPortfolio, solves: int, processes: int, models: int = 8, checked: int = 2) -> list[Timing]:
    """Solves whose factor model differs per solve (a risk model
    re-estimated each day, or one per bootstrap resample): ``models``
    distinct models (``G`` and ``d``) cycled so no solve finds its matrix in
    cache. One solve per process in the matrix-vector form. The step ``1/L``
    is computed per model in the parent and reported on its own row."""
    seeds = [family.seed + 1 + m for m in range(models)]
    start = time.perf_counter()
    steps = {seed: 1.0 / lipschitz(replace(family, seed=seed)) for seed in seeds}
    l_seconds = (time.perf_counter() - start) / models
    jobs = [("fista", family.sample(s), seeds[s % models], steps[seeds[s % models]]) for s in range(solves)]
    with _pool(family, processes) as pool:
        pool.map(_solve_one, jobs[: 4 * processes], chunksize=1)  # every worker builds its models
        start = time.perf_counter()
        answers = pool.map(_solve_one, jobs, chunksize=1)
        seconds = time.perf_counter() - start
    models_checked = [replace(family, seed=jobs[s][2]) for s in range(checked)]
    references = [_reference_factor(m, jobs[s][1]) for s, m in enumerate(models_checked)]
    weight, objective = 0.0, -math.inf
    for s, (model, (w_star, f_star)) in enumerate(zip(models_checked, references)):
        weight = max(weight, float(np.max(np.abs(answers[s][0] - w_star))))
        objective = max(objective, (model.objective(answers[s][0], jobs[s][1]) - f_star) / max(1e-3, abs(f_star)))
    return [
        Timing(f"fista, model per solve ({processes} processes)", solves, seconds, [a[1] for a in answers], weight, objective),
        Timing("lipschitz per model (1 core, Lanczos)", 1, l_seconds),
    ]


def skfolio_cvar(family: CVaRPortfolio, values: dict[str, np.ndarray]) -> np.ndarray:
    """skfolio's ``MeanRisk`` with ``risk_measure=CVAR`` (maximize utility
    ``mu'w - lam CVaR``) on this family's scenarios and ``mu``."""
    from skfolio import RiskMeasure
    from skfolio.optimization import MeanRisk, ObjectiveFunction
    from skfolio.prior import BasePrior, ReturnDistribution

    class Fixed(BasePrior):
        def __init__(self) -> None:
            pass

        def fit(self, X, y=None, **fit_params):
            self.return_distribution_ = ReturnDistribution(mu=values["mu"], covariance=np.eye(family.n), returns=np.asarray(X))
            return self

    model = MeanRisk(
        objective_function=ObjectiveFunction.MAXIMIZE_UTILITY,
        risk_measure=RiskMeasure.CVAR,
        risk_aversion=family.risk_weight,
        cvar_beta=family.beta,
        min_weights=0.0,
        max_weights=family.max_weight,
        prior_estimator=Fixed(),
        solver="CLARABEL",
        solver_params={"tol_gap_abs": IPM_TOLERANCE, "tol_gap_rel": IPM_TOLERANCE, "tol_feas": IPM_TOLERANCE},
    )
    model.fit(family.returns)
    return np.asarray(model.weights_)


def bench_cvar(family: CVaRPortfolio, solvers: list[str], points: int = 50, batch_iterations: int = 200) -> list[Timing]:
    """One solve of each one-solve form against HiGHS's simplex at 1e-10
    (a vertex, so exact to rounding); ``pdhg-batch`` times
    ``batch_iterations`` plain PDHG iterations on ``points`` risk weights
    sharing ``R`` and scales the time per iteration by the iterations the
    restarted :func:`pdhg` took on the first solve."""
    values = family.sample(0)
    w_ref, _, _ = highs_cvar(family, values, "simplex", tolerance=1e-10)
    f_ref = family.objective(w_ref, values)
    out, pdhg_iterations = [], None
    for name in solvers:
        if name.startswith("highs"):
            w, seconds, it = highs_cvar(family, values, name.split("-")[1])
        elif name == "clarabel":
            w, seconds, it = clarabel_cvar(family, values)
        elif name == "skfolio":
            start = time.perf_counter()
            w, it = skfolio_cvar(family, values), 0
            seconds = time.perf_counter() - start
        elif name == "pdhg":
            small = CVaRPortfolio(128, 128, seed=1)
            pdhg(small, small.sample(0), PDHGSettings(max_iter=64))
            start = time.perf_counter()
            w, it = pdhg(family, values)
            seconds = time.perf_counter() - start
            pdhg_iterations = it
        elif name.startswith("pdhg-batch"):
            dtype = np.float32 if name.endswith("f32") else np.float64
            lam = np.geomspace(0.5, 5.0, points) * family.risk_weight
            mu = np.tile(values["mu"], (points, 1))
            pdhg_batch(family, mu[:2], lam[:2], 2, dtype)
            start = time.perf_counter()
            pdhg_batch(family, mu, lam, batch_iterations, dtype)
            per_iteration = (time.perf_counter() - start) / batch_iterations / points
            it = pdhg_iterations or 0
            out.append(Timing(f"{name} ({points} points, threads; per iteration x {it})", 1, per_iteration * it, [it]))
            continue
        else:
            raise ValueError(name)
        objective = (family.objective(w, values) - f_ref) / max(1e-3, abs(f_ref))
        out.append(Timing(name, 1, seconds, [it], float(np.max(np.abs(w - w_ref))), objective))
    return out


PRECISION_FORMATS = ((16, 25), (18, 25), (18, 27), (18, 32), (25, 32))
"""``(data_bits, word_bits)`` pairs for :func:`print_precision`: 18 x 25 is
one DSP48E1 product, 18 x 27 one DSP48E2, 18 x 32 two, 25 x 32 four on
either."""


def print_precision(family: FactorPortfolio, tol: float = 1e-9, samples: int = 2) -> None:
    """The fixed-point factor method against the reference, per format, at
    the float method's iteration count and at 1.5 times it."""
    print(
        "| case | data x word bits | iterations | max weight error | objective error | budget error | overflow | accumulator bits |\n"
        "|---|---|---:|---:|---:|---:|---|---:|",
        flush=True,
    )
    step = 1.0 / lipschitz(family)
    for s in range(samples):
        values = family.sample(s)
        w_star, f_star = _reference_factor(family, values)
        w_float, iterations = fista(family, values, tol=tol, step=step)
        label = f"factor n={family.n} k={family.factors} sample {s}"
        err = float(np.max(np.abs(w_float - w_star)))
        obj = (family.objective(w_float, values) - f_star) / abs(f_star)
        print(f"| {label} | float64 | {iterations} | {err:.1e} | {obj:.1e} | {abs(w_float.sum() - 1):.1e} | | |", flush=True)
        for data_bits, word_bits in PRECISION_FORMATS:
            for count in (iterations, int(1.5 * iterations)):
                w, flags = fixed_point_fista(family, values, count, data_bits, word_bits, step=step)
                err = float(np.max(np.abs(w - w_star)))
                obj = (family.objective(w, values) - f_star) / abs(f_star)
                print(
                    f"| {label} | {data_bits} x {word_bits} | {count} | {err:.1e} | {obj:.1e} | {abs(w.sum() - 1):.1e} "
                    f"| {flags['overflow']} | {flags['accumulator_bits']} |",
                    flush=True,
                )


def print_host_rates(n: int, factors: int, rows: int = 256, repeats: int = 5) -> None:
    """The host's matrix-product rates at the shapes the batched forms use
    (``rows x n`` times ``n x factors`` and back, and ``rows x n`` times ``n x
    n``), in multiply-accumulates per second on every core, and its memory
    read rate (a sum over 1 GiB)."""
    rng = np.random.default_rng(0)
    print("| product | dtype | GMAC/s |\n|---|---|---:|", flush=True)
    for dtype in (np.float64, np.float32):
        y = rng.standard_normal((rows, n)).astype(dtype)
        g = rng.standard_normal((n, factors)).astype(dtype)
        s = rng.standard_normal((n, n)).astype(dtype)
        for label, fn, macs in (
            (f"{rows}x{n} @ {n}x{factors}, then @ {factors}x{n}", lambda y=y, g=g: (y @ g) @ g.T, 2 * rows * n * factors),
            (f"{rows}x{n} @ {n}x{n}", lambda y=y, s=s: y @ s, rows * n * n),
        ):
            fn()
            best = min(_timed(fn) for _ in range(repeats))
            print(f"| {label} | {np.dtype(dtype).name} | {macs / best / 1e9:.1f} |", flush=True)
    big = np.ones(1 << 27)
    big.sum()
    best = min(_timed(big.sum) for _ in range(repeats))
    print(f"\nmemory read, one thread: {big.nbytes / best / 1e9:.1f} GB/s", flush=True)


def _timed(fn) -> float:
    start = time.perf_counter()
    fn()
    return time.perf_counter() - start


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m dau_optimizer.large_portfolio", description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["single", "throughput", "backtest", "frontier", "per-solve-data", "cvar", "precision", "host"])
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--factors", type=int, default=50)
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--scenarios", type=int, default=2000)
    parser.add_argument("--solvers", nargs="+", default=None)
    parser.add_argument("--solves", type=int, default=64)
    parser.add_argument("--days", type=int, default=250)
    parser.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--tol", type=float, default=1e-9)
    parser.add_argument("--json", default=None, help="append results as JSON lines to this file")
    args = parser.parse_args(argv)
    family = FactorPortfolio(args.n, args.factors, dense=args.dense)
    label = f"{'dense' if args.dense else 'factor'} n={args.n}" + ("" if args.dense else f" k={args.factors}")
    rows: list[Timing] = []
    if args.mode == "single":
        rows = bench_single(family, args.solvers or ["fista", "clarabel", "osqp", "skfolio"])
    elif args.mode == "throughput":
        rows = bench_factor(
            family,
            args.solvers or ["fista", "fista-threads", "fista-threads-f32", "fista-batch", "fista-batch-f32", "clarabel"],
            args.solves,
            args.processes,
            tol=args.tol,
        )
    elif args.mode == "backtest":
        rows = bench_backtest(
            family,
            args.days,
            args.processes,
            args.solvers or ["fista-cold", "fista-warm", "fista-threads-warm", "fista-batch-warm", "osqp-warm"],
            tol=args.tol,
        )
    elif args.mode == "frontier":
        rows = bench_frontier(
            family,
            args.solvers or ["fista-threads", "fista-threads-f32", "fista-batch", "fista-batch-f32", "fista-warm-chain", "clarabel"],
            tol=args.tol,
        )
    elif args.mode == "per-solve-data":
        rows = bench_per_solve_data(family, args.solves, args.processes)
    elif args.mode == "cvar":
        cfam = CVaRPortfolio(args.n, args.scenarios)
        label = f"cvar n={args.n} T={args.scenarios}"
        rows = bench_cvar(cfam, args.solvers or ["highs-ipm", "highs-simplex", "highs-pdlp", "clarabel", "pdhg", "pdhg-batch", "pdhg-batch-f32"])
    elif args.mode == "precision":
        print_precision(family, args.tol)
        return
    elif args.mode == "host":
        print_host_rates(args.n, args.factors)
        return
    print(format_rows(label, rows), flush=True)
    if args.json:
        with open(args.json, "a") as f:
            f.writelines(json.dumps({"case": label, **asdict(r), "us_per_solve": r.us_per_solve}) + "\n" for r in rows)


def format_rows(label: str, rows: list[Timing]) -> str:
    lines = [
        "| case | form | solves | µs/solve | iterations (median, max) | max weight error | objective error |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        its = f"{int(np.median(r.iterations))}, {max(r.iterations)}" if r.iterations else ""
        lines.append(f"| {label} | {r.form} | {r.solves} | {r.us_per_solve:,.0f} | {its} | {r.weight_error:.1e} | {r.objective_error:.1e} |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
