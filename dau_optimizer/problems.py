"""Problem families: fixed structure from a seed, values per solve.

Each family is a frozen dataclass whose fields and ``seed`` fix the structure
of the problem (sizes, constraint kinds, the matrices that do not change
between solves). :meth:`sample` draws the values that change per solve, and
the same values give the problem two ways:

* :meth:`qp` returns the canonical QP ``minimize 1/2 x'Px + q'x subject to
  l <= Ax <= u``, the form the golden methods take.
* :meth:`cvxpy` returns a ``cp.Problem`` whose per-solve values are
  ``cp.Parameter`` objects, named as the keys of :meth:`sample`. Assign them
  with :func:`assign`; :meth:`solution` reads the decision back in the
  canonical variable order. The CVXPY objective equals the canonical one,
  constants included.
"""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np

__all__ = ("MPC", "QP", "CondensedMPC", "Huber", "Lasso", "Portfolio", "Unmixing", "assign")


@dataclass(frozen=True, eq=False)
class QP:
    """``minimize 1/2 x'Px + q'x subject to l <= Ax <= u``, dense.

    Infinite entries of ``l`` and ``u`` mean the side is unbounded; ``l == u``
    is an equality row.
    """

    P: np.ndarray
    q: np.ndarray
    A: np.ndarray
    l: np.ndarray
    u: np.ndarray

    def objective(self, x: np.ndarray) -> float:
        return float(0.5 * x @ self.P @ x + self.q @ x)

    def primal_residual(self, x: np.ndarray) -> float:
        """Largest constraint violation of ``x``."""
        ax = self.A @ x
        return float(np.max(np.maximum(self.l - ax, 0.0) + np.maximum(ax - self.u, 0.0), initial=0.0))

    def dual_residual(self, x: np.ndarray, y: np.ndarray) -> float:
        """Largest entry of the stationarity residual ``Px + q + A'y``."""
        return float(np.max(np.abs(self.P @ x + self.q + self.A.T @ y), initial=0.0))


def assign(problem: cp.Problem, values: dict[str, np.ndarray]) -> None:
    """Set the problem's parameters from a :meth:`sample` dict."""
    for name, value in values.items():
        problem.param_dict[name].value = value


@dataclass(frozen=True)
class Portfolio:
    """Long-only mean-variance portfolio with a factor-model covariance.

    ``minimize gamma w'Sw - mu'w + kappa ||w - w_prev||^2`` subject to
    ``sum(w) == 1`` and ``0 <= w <= max_weight``, with
    ``S = F diag(f) F' + diag(d)``. The structure (``S`` and the bounds) comes
    from ``seed``; the expected returns ``mu`` and previous weights ``w_prev``
    change per solve. The quadratic turnover term is expanded, so the problem
    is a QP in ``w`` alone with a dense ``P = 2 (gamma S + kappa I)``; its
    constant ``kappa ||w_prev||^2`` is kept in neither form.
    """

    n: int
    factors: int = 5
    risk_aversion: float = 2.0
    turnover_penalty: float = 0.1
    max_weight: float = 0.1
    seed: int = 0

    def __post_init__(self) -> None:
        if self.n * self.max_weight < 1:
            raise ValueError(f"n * max_weight must reach the budget of 1, got {self.n * self.max_weight}")

    @property
    def covariance(self) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        loadings = rng.standard_normal((self.n, self.factors))
        factor_variance = rng.uniform(0.05, 0.2, self.factors) ** 2
        specific_variance = rng.uniform(0.1, 0.3, self.n) ** 2
        return loadings @ np.diag(factor_variance) @ loadings.T + np.diag(specific_variance)

    def sample(self, seed: int) -> dict[str, np.ndarray]:
        """Expected returns and previous weights for one solve."""
        rng = np.random.default_rng((self.seed, seed))
        mu = rng.normal(0.05, 0.05, self.n)
        w_prev = 1.0 + 0.5 * rng.uniform(-1.0, 1.0, self.n)
        return {"mu": mu, "w_prev": w_prev / w_prev.sum()}

    def qp(self, values: dict[str, np.ndarray]) -> QP:
        n = self.n
        P = 2.0 * (self.risk_aversion * self.covariance + self.turnover_penalty * np.eye(n))
        q = -values["mu"] - 2.0 * self.turnover_penalty * values["w_prev"]
        A = np.vstack([np.ones((1, n)), np.eye(n)])
        l = np.concatenate([[1.0], np.zeros(n)])
        u = np.concatenate([[1.0], np.full(n, self.max_weight)])
        return QP(P, q, A, l, u)

    def cvxpy(self) -> cp.Problem:
        n = self.n
        w = cp.Variable(n, name="w")
        mu = cp.Parameter(n, name="mu")
        w_prev = cp.Parameter(n, name="w_prev")
        hessian = self.risk_aversion * self.covariance + self.turnover_penalty * np.eye(n)
        objective = cp.quad_form(w, cp.psd_wrap(hessian)) - (mu + 2.0 * self.turnover_penalty * w_prev) @ w
        return cp.Problem(cp.Minimize(objective), [cp.sum(w) == 1, w >= 0, w <= self.max_weight])

    def solution(self, problem: cp.Problem) -> np.ndarray:
        return np.asarray(problem.var_dict["w"].value)


@dataclass(frozen=True)
class MPC:
    """Linear MPC regulating ``x' = Ax + Bu`` to the origin.

    ``minimize 1/2 sum_t (x_t'Qx_t + u_t'Ru_t) + 1/2 x_N'Q_N x_N`` subject to
    the dynamics, ``x_0`` equal to the measured state, ``|x_t| <= max_state``
    and ``|u_t| <= max_input``. ``A`` is random with spectral radius
    ``spectral_radius``, ``B`` random, ``Q = I``, ``R = input_weight I`` and
    ``Q_N`` the discrete Riccati solution. The initial state changes per solve.

    The canonical variable is ``(x_0, ..., x_N, u_0, ..., u_{N-1})``, and the
    first ``(N + 1) * states`` rows of ``A`` are the equality rows, the first
    ``states`` of them pinning ``x_0``; the rest are the box rows.
    """

    states: int = 4
    inputs: int = 2
    horizon: int = 10
    spectral_radius: float = 1.02
    input_weight: float = 0.1
    max_state: float = 5.0
    max_input: float = 1.0
    initial_state_scale: float = 1.0
    seed: int = 0

    @property
    def dynamics(self) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.seed)
        a = rng.standard_normal((self.states, self.states))
        a *= self.spectral_radius / np.max(np.abs(np.linalg.eigvals(a)))
        b = rng.standard_normal((self.states, self.inputs))
        return a, b

    @property
    def weights(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from scipy.linalg import solve_discrete_are

        a, b = self.dynamics
        q = np.eye(self.states)
        r = self.input_weight * np.eye(self.inputs)
        return q, r, solve_discrete_are(a, b, q, r)

    def sample(self, seed: int) -> dict[str, np.ndarray]:
        """The measured initial state for one solve."""
        rng = np.random.default_rng((self.seed, seed))
        return {"x0": self.initial_state_scale * rng.uniform(-1.0, 1.0, self.states)}

    def qp(self, values: dict[str, np.ndarray]) -> QP:
        nx, nu, N = self.states, self.inputs, self.horizon
        a, b = self.dynamics
        q, r, q_terminal = self.weights
        n_states = (N + 1) * nx
        n = n_states + N * nu
        P = np.zeros((n, n))
        for t in range(N):
            P[t * nx : (t + 1) * nx, t * nx : (t + 1) * nx] = q
            P[n_states + t * nu : n_states + (t + 1) * nu, n_states + t * nu : n_states + (t + 1) * nu] = r
        P[N * nx : n_states, N * nx : n_states] = q_terminal
        dynamics = np.zeros((n_states, n))
        dynamics[:, :n_states] = np.kron(np.eye(N + 1), -np.eye(nx)) + np.kron(np.eye(N + 1, k=-1), a)
        dynamics[nx:, n_states:] = np.kron(np.eye(N), b)
        equality = np.concatenate([-values["x0"], np.zeros(N * nx)])
        bound = np.concatenate([np.full(n_states, self.max_state), np.full(N * nu, self.max_input)])
        A = np.vstack([dynamics, np.eye(n)])
        return QP(P, np.zeros(n), A, np.concatenate([equality, -bound]), np.concatenate([equality, bound]))

    def cvxpy(self) -> cp.Problem:
        nx, nu, N = self.states, self.inputs, self.horizon
        a, b = self.dynamics
        q, r, q_terminal = self.weights
        x = cp.Variable((nx, N + 1), name="x")
        u = cp.Variable((nu, N), name="u")
        x0 = cp.Parameter(nx, name="x0")
        cost = sum(cp.quad_form(x[:, t], q) + cp.quad_form(u[:, t], r) for t in range(N)) + cp.quad_form(x[:, N], q_terminal)
        constraints = [
            x[:, 0] == x0,
            x[:, 1:] == a @ x[:, :-1] + b @ u,
            x >= -self.max_state,
            x <= self.max_state,
            u >= -self.max_input,
            u <= self.max_input,
        ]
        return cp.Problem(cp.Minimize(0.5 * cost), constraints)

    def solution(self, problem: cp.Problem) -> np.ndarray:
        x, u = problem.var_dict["x"].value, problem.var_dict["u"].value
        return np.concatenate([np.asarray(x).ravel(order="F"), np.asarray(u).ravel(order="F")])


@dataclass(frozen=True)
class Unmixing:
    """Linear spectral unmixing of one pixel against a shared dictionary.

    ``minimize 1/2 ||E a - y||^2`` over the abundances ``a``, subject to
    ``a >= 0`` and, when ``sum_to_one`` is set, ``sum(a) == 1`` (fully
    constrained least squares; otherwise non-negative least squares). ``E``
    holds one endmember spectrum per column, ``bands`` reflectances each,
    drawn from ``seed``: a sloped baseline times ``features`` Gaussian
    absorption bands. The pixel spectrum ``y`` changes per solve: abundances
    from a Dirichlet distribution with concentration ``concentration`` (below
    one, most pixels mix few endmembers), mixed through ``E``, plus Gaussian
    noise of standard deviation ``noise``.

    ``P = E'E`` is fixed by the structure and only ``q = -E'y`` changes per
    solve. With the budget the box is ``0 <= a <= 1``: the upper bound
    follows from the other constraints and is written so that the box is
    finite, which the fast gradient method's budget projection needs. Without
    the budget the box has no upper bound. The constant ``1/2 ||y||^2`` is
    kept in neither form.
    """

    endmembers: int = 5
    bands: int = 128
    sum_to_one: bool = True
    features: int = 6
    concentration: float = 0.5
    noise: float = 0.01
    seed: int = 0

    @property
    def dictionary(self) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        wavelength = np.linspace(0.0, 1.0, self.bands)
        spectra = rng.uniform(0.2, 0.6, (self.endmembers, 1)) + rng.uniform(-0.2, 0.2, (self.endmembers, 1)) * wavelength
        for _ in range(self.features):
            center = rng.uniform(0.0, 1.0, (self.endmembers, 1))
            width = rng.uniform(0.01, 0.05, (self.endmembers, 1))
            depth = rng.uniform(0.2, 0.8, (self.endmembers, 1))
            spectra = spectra * (1.0 - depth * np.exp(-((wavelength - center) ** 2) / (2.0 * width**2)))
        return spectra.T

    def sample(self, seed: int) -> dict[str, np.ndarray]:
        """The spectrum of one pixel."""
        rng = np.random.default_rng((self.seed, seed))
        abundances = rng.dirichlet(np.full(self.endmembers, self.concentration))
        return {"y": self.dictionary @ abundances + self.noise * rng.standard_normal(self.bands)}

    def qp(self, values: dict[str, np.ndarray]) -> QP:
        n = self.endmembers
        e = self.dictionary
        if self.sum_to_one:
            A = np.vstack([np.ones((1, n)), np.eye(n)])
            return QP(e.T @ e, -e.T @ values["y"], A, np.concatenate([[1.0], np.zeros(n)]), np.ones(n + 1))
        return QP(e.T @ e, -e.T @ values["y"], np.eye(n), np.zeros(n), np.full(n, np.inf))

    def cvxpy(self) -> cp.Problem:
        e = self.dictionary
        a = cp.Variable(self.endmembers, name="a")
        y = cp.Parameter(self.bands, name="y")
        objective = 0.5 * cp.quad_form(a, cp.psd_wrap(e.T @ e)) - (e.T @ y) @ a
        constraints = [cp.sum(a) == 1, a >= 0, a <= 1] if self.sum_to_one else [a >= 0]
        return cp.Problem(cp.Minimize(objective), constraints)

    def solution(self, problem: cp.Problem) -> np.ndarray:
        return np.asarray(problem.var_dict["a"].value)


@dataclass(frozen=True)
class CondensedMPC:
    """Linear MPC with input bounds only, condensed to the inputs.

    The problem of :class:`MPC` without the state bounds: ``minimize 1/2
    sum_t (x_t'Qx_t + u_t'Ru_t) + 1/2 x_N'Q_N x_N`` subject to
    ``x_{t+1} = Ax_t + Bu_t``, ``x_0`` equal to the measured state and
    ``|u_t| <= max_input``, with the dynamics and weights of an :class:`MPC`
    of the same fields. Substituting ``x_t = A^t x_0 + sum_{j<t} A^{t-1-j} B
    u_j`` removes the states, so the problem is a QP in
    ``(u_0, ..., u_{N-1})`` alone over a box, which :class:`FastGradient`
    takes. ``P = S'Q~S + R~`` is fixed by the structure, with ``S`` the map
    from inputs to the predicted states ``x_1 .. x_N`` and ``Q~``, ``R~`` the
    block-diagonal weights; per solve only ``q = S'Q~T x_0`` changes, with
    ``T`` the map from ``x_0`` to the same states. The terms in ``x_0``
    alone are kept in neither form.
    """

    states: int = 4
    inputs: int = 2
    horizon: int = 10
    spectral_radius: float = 1.02
    input_weight: float = 0.1
    max_input: float = 1.0
    initial_state_scale: float = 2.0
    seed: int = 0

    @property
    def prediction(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``S``, ``T`` and the state weights ``Q~``."""
        nx, nu, N = self.states, self.inputs, self.horizon
        mpc = MPC(states=nx, inputs=nu, spectral_radius=self.spectral_radius, input_weight=self.input_weight, seed=self.seed)
        a, b = mpc.dynamics
        q, _, q_terminal = mpc.weights
        powers = [np.linalg.matrix_power(a, t) for t in range(N + 1)]
        s = np.zeros((N * nx, N * nu))
        for t in range(1, N + 1):
            for j in range(t):
                s[(t - 1) * nx : t * nx, j * nu : (j + 1) * nu] = powers[t - 1 - j] @ b
        weights = np.kron(np.eye(N), q)
        weights[-nx:, -nx:] = q_terminal
        return s, np.vstack(powers[1:]), weights

    @property
    def hessian(self) -> np.ndarray:
        s, _, weights = self.prediction
        return s.T @ weights @ s + self.input_weight * np.eye(self.horizon * self.inputs)

    def sample(self, seed: int) -> dict[str, np.ndarray]:
        """The measured initial state for one solve."""
        rng = np.random.default_rng((self.seed, seed))
        return {"x0": self.initial_state_scale * rng.uniform(-1.0, 1.0, self.states)}

    def qp(self, values: dict[str, np.ndarray]) -> QP:
        s, t, weights = self.prediction
        n = self.horizon * self.inputs
        bound = np.full(n, self.max_input)
        return QP(self.hessian, s.T @ weights @ t @ values["x0"], np.eye(n), -bound, bound)

    def cvxpy(self) -> cp.Problem:
        s, t, weights = self.prediction
        u = cp.Variable((self.inputs, self.horizon), name="u")
        x0 = cp.Parameter(self.states, name="x0")
        inputs = cp.vec(u, order="F")
        objective = 0.5 * cp.quad_form(inputs, cp.psd_wrap(self.hessian)) + (s.T @ weights @ t @ x0) @ inputs
        return cp.Problem(cp.Minimize(objective), [u >= -self.max_input, u <= self.max_input])

    def solution(self, problem: cp.Problem) -> np.ndarray:
        return np.asarray(problem.var_dict["u"].value).ravel(order="F")


@dataclass(frozen=True)
class Lasso:
    """Lasso regression of one response on a shared design, in the QP form of
    the OSQP benchmarks.

    ``minimize 1/2 ||X beta - b||^2 + penalty ||beta||_1``, with the residual
    ``r = X beta - b`` and a bound ``t >= |beta|`` as variables:
    ``minimize 1/2 r'r + penalty 1't`` subject to ``X beta - r = b``,
    ``beta - t <= 0`` and ``beta + t >= 0``. The canonical variable is
    ``(beta, r, t)``. The design ``X``, ``observations`` by ``features`` and
    standard normal, comes from ``seed`` and is shared by every solve. Per
    solve the response ``b = X beta_true + noise`` changes, with ``beta_true``
    standard normal on about half of the features and zero on the rest, so
    only ``l`` and ``u`` of the first ``observations`` rows change. ``P`` is
    singular, so :class:`ADMM` runs the family and :class:`FastGradient` does
    not. Non-negative least squares on a shared matrix is :class:`Unmixing`
    with ``sum_to_one=False``.
    """

    features: int = 10
    observations: int = 50
    penalty: float = 10.0
    noise: float = 1.0
    seed: int = 0

    @property
    def design(self) -> np.ndarray:
        return np.random.default_rng(self.seed).standard_normal((self.observations, self.features))

    def sample(self, seed: int) -> dict[str, np.ndarray]:
        """The response of one regression."""
        rng = np.random.default_rng((self.seed, seed))
        beta = rng.standard_normal(self.features) * (rng.uniform(size=self.features) < 0.5)
        return {"b": self.design @ beta + self.noise * rng.standard_normal(self.observations)}

    def qp(self, values: dict[str, np.ndarray]) -> QP:
        n, m = self.features, self.observations
        P = np.zeros((2 * n + m, 2 * n + m))
        P[n : n + m, n : n + m] = np.eye(m)
        q = np.concatenate([np.zeros(n + m), np.full(n, self.penalty)])
        A = np.block(
            [
                [self.design, -np.eye(m), np.zeros((m, n))],
                [np.eye(n), np.zeros((n, m)), -np.eye(n)],
                [np.eye(n), np.zeros((n, m)), np.eye(n)],
            ]
        )
        l = np.concatenate([values["b"], np.full(n, -np.inf), np.zeros(n)])
        u = np.concatenate([values["b"], np.zeros(n), np.full(n, np.inf)])
        return QP(P, q, A, l, u)

    def cvxpy(self) -> cp.Problem:
        beta = cp.Variable(self.features, name="beta")
        r = cp.Variable(self.observations, name="r")
        t = cp.Variable(self.features, name="t")
        b = cp.Parameter(self.observations, name="b")
        objective = 0.5 * cp.sum_squares(r) + self.penalty * cp.sum(t)
        return cp.Problem(cp.Minimize(objective), [self.design @ beta - r == b, beta - t <= 0, beta + t >= 0])

    def solution(self, problem: cp.Problem) -> np.ndarray:
        return np.concatenate([np.asarray(problem.var_dict[name].value) for name in ("beta", "r", "t")])


@dataclass(frozen=True)
class Huber:
    """Huber regression of one response on a shared design, in the QP form of
    the OSQP benchmarks.

    ``minimize 1/2 sum_i huber((X beta - b)_i)``, with ``huber(z) = z^2`` for
    ``|z| <= 1`` and ``2|z| - 1`` beyond, written with the residual split as
    ``X beta - b = u + r - s``: ``minimize 1/2 u'u + 1'(r + s)`` subject to
    ``X beta - u - r + s = b``, ``r >= 0`` and ``s >= 0``. The canonical
    variable is ``(beta, u, r, s)``. The design ``X``, ``observations`` by
    ``features`` and standard normal, comes from ``seed`` and is shared by
    every solve. Per solve the response ``b = X beta_true + noise`` changes,
    with ``beta_true`` standard normal, Gaussian noise of standard deviation
    ``noise`` and, on a fraction ``outliers`` of the observations, uniform
    noise up to ``outlier_scale`` instead. Only ``l`` and ``u`` of the first
    ``observations`` rows change. ``P`` is singular, so :class:`ADMM` runs
    the family and :class:`FastGradient` does not.
    """

    features: int = 10
    observations: int = 50
    noise: float = 0.5
    outliers: float = 0.05
    outlier_scale: float = 10.0
    seed: int = 0

    @property
    def design(self) -> np.ndarray:
        return np.random.default_rng(self.seed).standard_normal((self.observations, self.features))

    def sample(self, seed: int) -> dict[str, np.ndarray]:
        """The response of one regression."""
        rng = np.random.default_rng((self.seed, seed))
        beta = rng.standard_normal(self.features)
        outlier = rng.uniform(size=self.observations) < self.outliers
        noise = np.where(outlier, self.outlier_scale * rng.uniform(size=self.observations), self.noise * rng.standard_normal(self.observations))
        return {"b": self.design @ beta + noise}

    def qp(self, values: dict[str, np.ndarray]) -> QP:
        n, m = self.features, self.observations
        P = np.zeros((n + 3 * m, n + 3 * m))
        P[n : n + m, n : n + m] = np.eye(m)
        q = np.concatenate([np.zeros(n + m), np.ones(2 * m)])
        A = np.block([[self.design, -np.eye(m), -np.eye(m), np.eye(m)], [np.zeros((2 * m, n + m)), np.eye(2 * m)]])
        l = np.concatenate([values["b"], np.zeros(2 * m)])
        u = np.concatenate([values["b"], np.full(2 * m, np.inf)])
        return QP(P, q, A, l, u)

    def cvxpy(self) -> cp.Problem:
        beta = cp.Variable(self.features, name="beta")
        u = cp.Variable(self.observations, name="u")
        r = cp.Variable(self.observations, name="r")
        s = cp.Variable(self.observations, name="s")
        b = cp.Parameter(self.observations, name="b")
        objective = 0.5 * cp.sum_squares(u) + cp.sum(r + s)
        return cp.Problem(cp.Minimize(objective), [self.design @ beta - u - r + s == b, r >= 0, s >= 0])

    def solution(self, problem: cp.Problem) -> np.ndarray:
        return np.concatenate([np.asarray(problem.var_dict[name].value) for name in ("beta", "u", "r", "s")])
