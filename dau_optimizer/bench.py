"""Host timings for a batch of solves with fixed structure and per-solve values.

``python -m dau_optimizer.bench`` prints microseconds per solve for each
family and solver, warm, on a process pool across the batch, and the error
of every solver's answers against Clarabel at tight tolerances.

Each solver is set up once per worker for the structure (factorization,
generated code, compiled kernels), outside the timed region; the timed region
is shipping the per-solve vectors to the workers, solving, and shipping the
answers back. The solvers:

* ``osqp``: OSQP updating ``q``, ``l`` and ``u`` and warm-starting from the
  previous answer, never re-running setup.
* ``osqp-codegen``: the same through OSQP's generated C, built here as a
  Python extension (needs a compiler and CMake; skipped if the build fails).
* ``clarabel``: Clarabel updating ``q`` and ``b`` in place.
* ``moreau``: Moreau's ``CompiledSolver`` on its CPU backend, one batched
  call per chunk (skipped if it does not import).
* ``fast-gradient`` and ``admm``: the golden methods' iteration in float64 at
  the card's iteration count, vectorized across the solves in a chunk so the
  matrix-vector products become matrix-matrix products. These are the fair
  host form for a card running the same fixed-iteration method.
* ``fast-gradient-numba``: the fast gradient iteration with matrix-matrix
  products and the projection compiled with numba, found by a Newton search
  instead of bisection. ``admm-numba``: the ADMM iteration compiled with
  numba one solve at a time with its vectors in cache, which wins where the
  matrices are small. Both are skipped if numba does not import.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import importlib
import itertools
import math
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .golden import ADMM, FastGradient, _box_budget
from .problems import MPC, QP, CondensedMPC, Huber, Lasso, Portfolio, Unmixing
from .reference import reference

__all__ = ("SOLVERS", "Batch", "BenchRow", "batch", "bench", "format_bench")

OSQP_SETTINGS = {"eps_abs": 1e-5, "eps_rel": 1e-5, "polishing": False, "warm_starting": True, "verbose": False}
IPM_TOLERANCE = 1e-6
CHUNK_VALUES = 16_384
"""Most entries of one per-solve vector in a chunk, so the vectorized forms
work in cache; a batch is split into at least four chunks per worker."""


@dataclass(frozen=True, eq=False)
class Batch:
    """``count`` solves of one structure: ``qp`` holds the matrices shared by
    every solve, the rows of ``q``, ``l`` and ``u`` the per-solve vectors."""

    qp: QP
    q: np.ndarray
    l: np.ndarray
    u: np.ndarray

    def __len__(self) -> int:
        return len(self.q)


def batch(family: Portfolio | MPC | CondensedMPC | Unmixing | Lasso | Huber, count: int) -> Batch:
    """Solves ``0 .. count - 1`` of ``family``, sampled with those seeds."""
    qps = [family.qp(family.sample(seed)) for seed in range(count)]
    return Batch(qps[0], np.stack([p.q for p in qps]), np.stack([p.l for p in qps]), np.stack([p.u for p in qps]))


class OSQPSolver:
    def __init__(self, qp: QP, iterations: int) -> None:
        import osqp

        self.solver = osqp.OSQP()
        self.solver.setup(sp.csc_matrix(np.triu(qp.P)), qp.q, sp.csc_matrix(qp.A), qp.l, qp.u, **OSQP_SETTINGS)

    def solve(self, q: np.ndarray, l: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y = np.empty_like(q), np.empty_like(l)
        for i in range(len(q)):
            self.solver.update(q=q[i], l=l[i], u=u[i])
            result = self.solver.solve(raise_error=False)
            x[i], y[i] = result.x, result.y
        return x, y


class OSQPCodegenSolver:
    """OSQP's generated C for the structure, imported as an extension module.

    :meth:`build` generates and compiles it once per structure in the parent;
    workers import the result.
    """

    def __init__(self, qp: QP, iterations: int, path: str) -> None:
        sys.path.insert(0, path)
        self.module = importlib.import_module("dau_osqp_codegen")

    @staticmethod
    def build(qp: QP, path: str) -> None:
        import osqp

        solver = osqp.OSQP()
        solver.setup(sp.csc_matrix(np.triu(qp.P)), qp.q, sp.csc_matrix(qp.A), qp.l, qp.u, **OSQP_SETTINGS)
        # The build runs CMake in subprocesses; send their output to a log beside the code.
        saved = os.dup(1), os.dup(2)
        with open(os.path.join(path, "build.log"), "w") as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            try:
                solver.codegen(path, extension_name="dau_osqp_codegen", force_rewrite=True, compile=True)
            finally:
                os.dup2(saved[0], 1)
                os.dup2(saved[1], 2)
                os.close(saved[0])
                os.close(saved[1])

    def solve(self, q: np.ndarray, l: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y = np.empty_like(q), np.empty_like(l)
        for i in range(len(q)):
            self.module.update_data_vec(q=q[i], l=l[i], u=u[i])
            x[i], y[i], *_ = self.module.solve()
        return x, y


def _cone_rows(qp: QP) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equality rows, rows with a finite upper bound and rows with a finite
    lower bound, the way a conic solver takes ``l <= Ax <= u``."""
    equality = qp.l == qp.u
    return np.flatnonzero(equality), np.flatnonzero(~equality & np.isfinite(qp.u)), np.flatnonzero(~equality & np.isfinite(qp.l))


class ClarabelSolver:
    def __init__(self, qp: QP, iterations: int) -> None:
        import clarabel

        self.rows = _cone_rows(qp)
        eq, up, lo = self.rows
        settings = clarabel.DefaultSettings()  # ty: ignore[missing-attribute]
        settings.verbose = False
        settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = IPM_TOLERANCE
        a = sp.csc_matrix(np.vstack([qp.A[eq], qp.A[up], -qp.A[lo]]))
        cones = [clarabel.ZeroConeT(len(eq)), clarabel.NonnegativeConeT(len(up) + len(lo))]  # ty: ignore[missing-attribute]
        self.solver = clarabel.DefaultSolver(sp.csc_matrix(np.triu(qp.P)), qp.q, a, self._b(qp.l, qp.u), cones, settings)  # ty: ignore[missing-attribute]

    def _b(self, l: np.ndarray, u: np.ndarray) -> np.ndarray:
        eq, up, lo = self.rows
        return np.concatenate([u[..., eq], u[..., up], -l[..., lo]], axis=-1)

    def solve(self, q: np.ndarray, l: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        b = self._b(l, u)
        x, z = np.empty_like(q), np.empty_like(b)
        for i in range(len(q)):
            self.solver.update(q=q[i], b=b[i])
            solution = self.solver.solve()
            x[i], z[i] = solution.x, solution.z
        return x, _cone_multipliers(z, self.rows, l.shape[1])


def _cone_multipliers(z: np.ndarray, rows: tuple[np.ndarray, np.ndarray, np.ndarray], m: int) -> np.ndarray:
    """Multipliers of ``l <= Ax <= u`` from conic duals ordered as :func:`_cone_rows`."""
    eq, up, lo = rows
    y = np.zeros((len(z), m))
    y[:, eq] = z[:, : len(eq)]
    y[:, up] += z[:, len(eq) : len(eq) + len(up)]
    y[:, lo] -= z[:, len(eq) + len(up) :]
    return y


class MoreauSolver:
    """Moreau's batched ``CompiledSolver`` on the CPU, one call per chunk."""

    def __init__(self, qp: QP, iterations: int) -> None:
        import moreau  # noqa: F401

        self.qp = qp
        self.rows = _cone_rows(qp)
        self.solvers = {}

    def _solver(self, size: int):
        import moreau

        if size not in self.solvers:
            eq, up, lo = self.rows
            p = sp.csr_matrix(self.qp.P)
            a = sp.csr_matrix(np.vstack([self.qp.A[eq], self.qp.A[up], -self.qp.A[lo]]))
            ipm = moreau.IPMSettings(tol_gap_abs=IPM_TOLERANCE, tol_gap_rel=IPM_TOLERANCE, tol_feas=IPM_TOLERANCE)
            settings = moreau.Settings(device="cpu", batch_size=size, ipm_settings=ipm)
            cones = moreau.Cones(num_zero_cones=len(eq), num_nonneg_cones=len(up) + len(lo))
            solver = moreau.CompiledSolver(self.qp.P.shape[0], a.shape[0], p.indptr, p.indices, a.indptr, a.indices, cones=cones, settings=settings)
            solver.setup(p.data, a.data)
            self.solvers[size] = solver
        return self.solvers[size]

    def solve(self, q: np.ndarray, l: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        eq, up, lo = self.rows
        b = np.concatenate([u[:, eq], u[:, up], -l[:, lo]], axis=1)
        solution = self._solver(len(q)).solve(q, b)
        return np.asarray(solution.x), _cone_multipliers(np.asarray(solution.z), self.rows, l.shape[1])


class BatchedFastGradient:
    """:class:`~dau_optimizer.golden.FastGradient` in float64, vectorized across solves.

    The same iteration, constants and bisection as ``FastGradient.solve(qp,
    exact=False)``, with one row per solve.
    """

    def __init__(self, qp: QP, iterations: int, bisection_steps: int = FastGradient.bisection_steps) -> None:
        self.qp = qp
        self.iterations = iterations
        self.bisection_steps = bisection_steps
        self.lower, self.upper, self.budget = _box_budget(qp)
        eigenvalues = np.linalg.eigvalsh(qp.P)
        mu, lipschitz = eigenvalues[0], eigenvalues[-1]
        if mu <= 0:
            raise ValueError("FastGradient needs a positive definite P")
        self.m_t = (np.eye(len(qp.P)) - qp.P / lipschitz).T.copy()
        self.step = 1.0 / lipschitz
        self.momentum = (np.sqrt(lipschitz) - np.sqrt(mu)) / (np.sqrt(lipschitz) + np.sqrt(mu))

    def _multipliers(self, x: np.ndarray, q: np.ndarray) -> np.ndarray:
        """:func:`~dau_optimizer.golden._box_budget_multipliers` for every row at once."""
        gradient = x @ self.qp.P + q
        at_lower, at_upper = x <= self.lower, x >= self.upper
        budget = np.zeros((len(x), 1))
        if self.budget is not None:
            free = ~(at_lower | at_upper)
            count = free.sum(axis=1, keepdims=True)
            free_mean = (gradient * free).sum(axis=1, keepdims=True) / np.maximum(count, 1)
            budget = -np.where(count > 0, free_mean, gradient.mean(axis=1, keepdims=True))
        box = -(gradient + budget)
        box = np.where(at_lower, np.minimum(box, 0.0), np.where(at_upper, np.maximum(box, 0.0), 0.0))
        return np.hstack([budget, box]) if self.budget is not None else box

    def _project(self, v: np.ndarray) -> np.ndarray:
        lo, hi = self.lower, self.upper
        if self.budget is None:
            return np.clip(v, lo, hi)
        a = np.min(v - hi, axis=1, keepdims=True)
        b = np.max(v - lo, axis=1, keepdims=True)
        for _ in range(self.bisection_steps):
            t = (a + b) * 0.5
            above = np.clip(v - t, lo, hi).sum(axis=1, keepdims=True) > self.budget
            a = np.where(above, t, a)
            b = np.where(above, b, t)
        return np.clip(v - (a + b) * 0.5, lo, hi)

    def solve(self, q: np.ndarray, l: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = -q * self.step
        x = self._project(np.zeros_like(q))
        y = x
        for _ in range(self.iterations):
            x_next = self._project(y @ self.m_t + c)
            y = x_next + self.momentum * (x_next - x)
            x = x_next
        return x, self._multipliers(x, q)


class BatchedADMM:
    """:class:`~dau_optimizer.golden.ADMM` in float64, vectorized across solves.

    The same iteration and constants as ``ADMM.solve(qp, exact=False)``, with
    one row per solve: four matrix-matrix products per iteration.
    """

    def __init__(self, qp: QP, iterations: int) -> None:
        n = qp.P.shape[0]
        self.n = n
        self.iterations = iterations
        self.method = method = ADMM()
        self.k_inverse = np.linalg.inv(qp.P + method.sigma * np.eye(n) + method.rho * qp.A.T @ qp.A)
        self.stacked_t = np.vstack([qp.P, qp.A]).T.copy()
        self.a = qp.A.copy()
        self.a_t = qp.A.T.copy()

    def solve(self, q: np.ndarray, l: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n, rho, alpha = self.n, self.method.rho, self.method.alpha
        rho_inv = 1.0 / rho
        x = np.zeros_like(q)
        z = np.zeros_like(l)
        y = np.zeros_like(l)
        for _ in range(self.iterations):
            px_ax = x @ self.stacked_t
            multiplier = y + rho * (px_ax[:, n:] - z)
            x_tilde = x - (px_ax[:, :n] + q + multiplier @ self.a) @ self.k_inverse
            z_tilde = x_tilde @ self.a_t
            x = alpha * x_tilde + (1.0 - alpha) * x
            z_hat = alpha * z_tilde + (1.0 - alpha) * z
            z_next = np.clip(z_hat + rho_inv * y, l, u)
            y = y + rho * (z_hat - z_next)
            z = z_next
        return x, y


@functools.cache
def _kernels():
    """Numba kernels: the fast gradient method's projection and momentum step
    over a block of solves, and the whole ADMM iteration one solve at a time
    with its vectors in cache (the products are loops numba vectorizes)."""
    import numba

    @numba.njit(fastmath=True)
    def project(v, lo, hi, has_budget, budget, t, out):
        """``clamp(v - t)`` with ``t`` such that the sum is ``budget``; returns ``t``.

        The sum is piecewise linear in ``t`` with slope minus the number of
        free coordinates, so Newton's method from the previous iteration's
        shift lands on it in a few steps; a bracket keeps it safe.
        """
        if not has_budget:
            for i in range(len(v)):
                out[i] = min(max(v[i], lo[i]), hi[i])
            return t
        a, b = np.min(v - hi), np.max(v - lo)
        if not a < t < b:
            t = (a + b) * 0.5
        for _ in range(64):
            total, free = 0.0, 0
            for i in range(len(v)):
                w = v[i] - t
                if w <= lo[i]:
                    total += lo[i]
                elif w >= hi[i]:
                    total += hi[i]
                else:
                    total += w
                    free += 1
            excess = total - budget
            if abs(excess) <= 1e-14:
                break
            if excess > 0:
                a = t
            else:
                b = t
            step = t + excess / free if free else a - 1.0
            t_next = step if a < step < b else (a + b) * 0.5
            if t_next == t:
                break
            t = t_next
        for i in range(len(v)):
            out[i] = min(max(v[i] - t, lo[i]), hi[i])
        return t

    @numba.njit(fastmath=True)
    def fast_gradient_step(v, lo, hi, has_budget, budget, t, x, y, momentum):
        """Project each row of ``v`` and take the momentum step, in place."""
        x_next = np.empty(v.shape[1])
        for s in range(v.shape[0]):
            t[s] = project(v[s], lo, hi, has_budget, budget, t[s], x_next)
            for i in range(v.shape[1]):
                y[s, i] = x_next[i] + momentum * (x_next[i] - x[s, i])
                x[s, i] = x_next[i]

    @numba.njit(fastmath=True)
    def matvec(m, v, out):
        for i in range(m.shape[0]):
            acc = 0.0
            for j in range(m.shape[1]):
                acc += m[i, j] * v[j]
            out[i] = acc

    @numba.njit(fastmath=True)
    def admm(stacked, a, a_t, k_inverse, q, l, u, rho, alpha, iterations, x_out, y_out):
        n, m = a.shape[1], a.shape[0]
        rho_inv = 1.0 / rho
        z, z_next = np.empty(m), np.empty(m)
        px_ax, multiplier, gradient = np.empty(n + m), np.empty(m), np.empty(n)
        step, x_tilde, z_tilde = np.empty(n), np.empty(n), np.empty(m)
        for s in range(q.shape[0]):
            x, y = x_out[s], y_out[s]
            x[:] = 0.0
            y[:] = 0.0
            z[:] = 0.0
            for _ in range(iterations):
                matvec(stacked, x, px_ax)
                for i in range(m):
                    multiplier[i] = y[i] + rho * (px_ax[n + i] - z[i])
                matvec(a_t, multiplier, gradient)
                for i in range(n):
                    gradient[i] += px_ax[i] + q[s, i]
                matvec(k_inverse, gradient, step)
                for i in range(n):
                    x_tilde[i] = x[i] - step[i]
                matvec(a, x_tilde, z_tilde)
                for i in range(n):
                    x[i] = alpha * x_tilde[i] + (1.0 - alpha) * x[i]
                for i in range(m):
                    z_hat = alpha * z_tilde[i] + (1.0 - alpha) * z[i]
                    z_next[i] = min(max(z_hat + rho_inv * y[i], l[s, i]), u[s, i])
                    y[i] += rho * (z_hat - z_next[i])
                    z[i] = z_next[i]

    return fast_gradient_step, admm


class NumbaFastGradient(BatchedFastGradient):
    """:class:`BatchedFastGradient` with the projection and momentum step
    compiled with numba; the products stay matrix-matrix products.

    The budget projection is the same, found by a Newton search from the
    previous iteration's shift instead of 32 rounds of bisection: the host can
    divide, and the search takes a few passes over the vector instead of 32.
    """

    def __init__(self, qp: QP, iterations: int) -> None:
        super().__init__(qp, iterations)
        self.kernel = _kernels()[0]

    def solve(self, q: np.ndarray, l: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = -q * self.step
        has_budget, budget = self.budget is not None, self.budget or 0.0
        x, y, v, t = np.zeros_like(q), np.zeros_like(q), np.zeros_like(q), np.zeros(len(q))
        self.kernel(v, self.lower, self.upper, has_budget, budget, t, x, y, 0.0)
        for _ in range(self.iterations):
            np.matmul(y, self.m_t, out=v)
            v += c
            self.kernel(v, self.lower, self.upper, has_budget, budget, t, x, y, self.momentum)
        return x, self._multipliers(x, q)


class NumbaADMM(BatchedADMM):
    """:class:`BatchedADMM` compiled with numba, one solve at a time."""

    def __init__(self, qp: QP, iterations: int) -> None:
        super().__init__(qp, iterations)
        self.kernel = _kernels()[1]
        self.stacked = self.stacked_t.T.copy()

    def solve(self, q: np.ndarray, l: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y = np.empty_like(q), np.empty_like(l)
        self.kernel(self.stacked, self.a, self.a_t, self.k_inverse, q, l, u, self.method.rho, self.method.alpha, self.iterations, x, y)
        return x, y


SOLVERS = {
    "osqp": OSQPSolver,
    "osqp-codegen": OSQPCodegenSolver,
    "clarabel": ClarabelSolver,
    "moreau": MoreauSolver,
    "fast-gradient": BatchedFastGradient,
    "fast-gradient-numba": NumbaFastGradient,
    "admm": BatchedADMM,
    "admm-numba": NumbaADMM,
}


@dataclass(frozen=True)
class BenchRow:
    """One solver on one batch.

    ``us_per_solve`` is wall time over the batch divided by its size.
    ``primal_residual`` and ``dual_residual`` are the worst over the batch, in
    the units of :meth:`QP.primal_residual` and :meth:`QP.dual_residual`;
    ``objective_error`` (``|f - f*| / max(1, |f*|)``) and ``solution_error``
    (``max |x - x*|``) are the worst over the first ``checked`` solves against
    Clarabel at :data:`~dau_optimizer.reference.TOLERANCES`.
    """

    family: str
    solver: str
    solves: int
    processes: int
    us_per_solve: float
    primal_residual: float
    dual_residual: float
    objective_error: float
    solution_error: float
    checked: int


def _label(family: Portfolio | MPC | CondensedMPC | Unmixing | Lasso | Huber) -> str:
    if isinstance(family, Portfolio):
        return f"portfolio n={family.n}"
    if isinstance(family, Unmixing):
        return f"{'unmixing' if family.sum_to_one else 'nnls'} {family.endmembers}x{family.bands}"
    if isinstance(family, CondensedMPC):
        return f"condensed mpc {family.states}x{family.inputs} N={family.horizon}"
    if isinstance(family, (Lasso, Huber)):
        return f"{type(family).__name__.lower()} {family.observations}x{family.features}"
    return f"mpc {family.states}x{family.inputs} N={family.horizon}"


_worker = None


def _init_worker(name: str, qp: QP, iterations: int, extra: tuple, warm: tuple, ready) -> None:
    """Set up the solver and solve one chunk, then wait for every worker, so
    nothing of setup or first-call cost falls in the timed region."""
    global _worker
    _worker = SOLVERS[name](qp, iterations, *extra)
    _worker.solve(*warm)
    ready.wait()


def _solve_chunk(chunk: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    assert _worker is not None
    return _worker.solve(*chunk)


def _chunks(work: Batch, pieces: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    bounds = np.linspace(0, len(work), pieces + 1).astype(int)
    return [(work.q[a:b], work.l[a:b], work.u[a:b]) for a, b in itertools.pairwise(bounds)]


def _residuals(qp: QP, q: np.ndarray, l: np.ndarray, u: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    ax = x @ qp.A.T
    primal = np.max(np.maximum(l - ax, 0.0) + np.maximum(ax - u, 0.0))
    dual = np.max(np.abs(x @ qp.P + q + y @ qp.A))
    return float(primal), float(dual)


@contextlib.contextmanager
def _one_thread_per_worker():
    """Workers started inside inherit one BLAS and one OpenMP thread each."""
    names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS")
    saved = {name: os.environ.get(name) for name in names}
    os.environ.update(dict.fromkeys(names, "1"))
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                del os.environ[name]
            else:
                os.environ[name] = value


def bench(
    family: Portfolio | MPC | CondensedMPC | Unmixing | Lasso | Huber,
    solvers: tuple[str, ...],
    count: int,
    iterations: int = 100,
    processes: int | None = None,
    checked: int = 32,
) -> list[BenchRow]:
    """Time each of ``solvers`` on ``count`` solves of ``family`` across a pool
    of ``processes`` workers (default: every core), one BLAS thread each.

    A solver that does not apply to the family (the fast gradient method on a
    problem with equality rows other than a budget) or does not import or
    build is skipped with a message on stderr.
    """
    processes = processes or os.cpu_count() or 1
    work = batch(family, count)
    references = [reference(family, family.sample(seed)) for seed in range(min(checked, count))]
    chunks = _chunks(work, max(4 * processes, math.ceil(len(work) * work.l.shape[1] / CHUNK_VALUES)))
    context = multiprocessing.get_context("spawn")
    rows = []
    for name in solvers:
        extra: tuple = ()
        path = tempfile.mkdtemp(prefix="dau-optimizer-bench-")
        try:
            if name == "osqp-codegen":
                OSQPCodegenSolver.build(work.qp, path)
                extra = (path,)
            else:
                SOLVERS[name](work.qp, iterations, *extra)
            ready = context.Barrier(processes)
            with _one_thread_per_worker():
                pool = context.Pool(processes, initializer=_init_worker, initargs=(name, work.qp, iterations, extra, chunks[0], ready))
            with pool:
                # A task returns only after every worker has passed the barrier.
                pool.map(_solve_chunk, chunks[:1])
                start = time.perf_counter()
                answers = pool.map(_solve_chunk, chunks, chunksize=1)
                elapsed = time.perf_counter() - start
        except (ImportError, ValueError, RuntimeError, OSError, subprocess.SubprocessError) as e:
            print(f"skipping {name} on {_label(family)}: {e}", file=sys.stderr)
            continue
        finally:
            shutil.rmtree(path, ignore_errors=True)
        x = np.concatenate([a[0] for a in answers])
        y = np.concatenate([a[1] for a in answers])
        primal, dual = _residuals(work.qp, work.q, work.l, work.u, x, y)
        rows.append(
            BenchRow(
                family=_label(family),
                solver=name,
                solves=count,
                processes=processes,
                us_per_solve=elapsed / count * 1e6,
                primal_residual=primal,
                dual_residual=dual,
                objective_error=max(abs(0.5 * xi @ work.qp.P @ xi + qi @ xi - f) / max(1.0, abs(f)) for xi, qi, (_, f) in zip(x, work.q, references)),
                solution_error=max(float(np.max(np.abs(xi - x_star))) for xi, (x_star, _) in zip(x, references)),
                checked=len(references),
            )
        )
    return rows


def format_bench(rows: list[BenchRow]) -> str:
    header = "| family | solver | solves | processes | µs/solve | primal residual | dual residual | objective error | solution error |"
    lines = [header, "|" + "---|" * 9]
    for r in rows:
        lines.append(
            f"| {r.family} | {r.solver} | {r.solves} | {r.processes} | {r.us_per_solve:.2f} | {r.primal_residual:.1e} "
            f"| {r.dual_residual:.1e} | {r.objective_error:.1e} | {r.solution_error:.1e} |"
        )
    return "\n".join(lines)


FAMILIES = {
    "unmixing-5": Unmixing(),
    "unmixing-20": Unmixing(endmembers=20),
    "nnls-20": Unmixing(endmembers=20, sum_to_one=False),
    "mpc-condensed": CondensedMPC(),
    "portfolio-20": Portfolio(n=20),
    "portfolio-50": Portfolio(n=50),
    "portfolio-100": Portfolio(n=100),
    "portfolio-200": Portfolio(n=200),
    "mpc": MPC(),
    "lasso": Lasso(),
    "huber": Huber(),
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m dau_optimizer.bench", description=__doc__.splitlines()[0])
    parser.add_argument("--families", nargs="+", choices=sorted(FAMILIES), default=list(FAMILIES))
    parser.add_argument("--solvers", nargs="+", choices=list(SOLVERS), default=list(SOLVERS))
    parser.add_argument("--solves", type=int, default=10_000)
    parser.add_argument("--iterations", type=int, default=100, help="iterations of fast-gradient and admm")
    parser.add_argument("--processes", type=int, default=None, help="default: every core")
    args = parser.parse_args(argv)
    for name in args.families:
        print(format_bench(bench(FAMILIES[name], tuple(args.solvers), args.solves, args.iterations, args.processes)), flush=True)


if __name__ == "__main__":
    main()
