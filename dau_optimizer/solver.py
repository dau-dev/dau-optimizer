"""A CVXPY solver that runs the integer ADMM golden.

There is no card path yet, so every solve runs on the host and reports the
decision ``cpu`` with the reason in ``problem.solver_stats.extra_stats``.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from cvxpy import settings as s
from cvxpy.error import SolverError
from cvxpy.reductions.solution import Solution as CvxpySolution, failure_solution
from cvxpy.reductions.solvers import utilities
from cvxpy.reductions.solvers.qp_solvers.qp_solver import QpSolver

from .golden import ADMM, Solution
from .problems import QP

__all__ = ("DAU",)

NO_CARD = "no card path exists yet; the integer ADMM golden ran on the host"


class DAU(QpSolver):
    """``problem.solve(solver=DAU())`` for QPs with linear constraints.

    Runs :class:`~dau_optimizer.golden.ADMM` at the given iteration count and
    format. The status is ``optimal`` when both residuals against the true
    problem are at most ``tolerance``, ``optimal_inaccurate`` when they are
    not, and ``solver_error`` if the integer datapath overflowed. Settings go
    to the constructor; ``solve`` takes none.
    """

    def __init__(self, iterations: int = 100, word_bits: int = 32, fractional_bits: int = 20, rho: float = 1.0, tolerance: float = 1e-4) -> None:
        super().__init__()
        self.method = ADMM(iterations=iterations, word_bits=word_bits, fractional_bits=fractional_bits, rho=rho)
        self.tolerance = tolerance

    def name(self) -> str:
        return "DAU"

    def import_solver(self) -> None:
        pass

    def cite(self, data) -> str:
        return ""

    def solve_via_data(self, data, warm_start: bool, verbose: bool, solver_opts, solver_cache=None) -> Solution:
        if solver_opts:
            raise SolverError(f"DAU takes its settings in its constructor, got {sorted(solver_opts)}")
        A = sp.vstack([data[s.A], data[s.F]]).toarray()
        b, g = data[s.B], data[s.G]
        qp = QP(
            P=data[s.P].toarray(),
            q=np.asarray(data[s.Q], dtype=np.float64),
            A=A,
            l=np.concatenate([b, np.full(g.shape, -np.inf)]),
            u=np.concatenate([b, g]),
        )
        return self.method.solve(qp)

    def status(self, solution: Solution) -> str:
        """Classify a host solve using the same tolerance as CVXPY inversion."""
        if solution.overflow:
            return s.SOLVER_ERROR
        converged = max(solution.primal_residual, solution.dual_residual) <= self.tolerance
        return s.OPTIMAL if converged else s.OPTIMAL_INACCURATE

    def invert(self, solution: Solution, inverse_data) -> CvxpySolution:
        attr = {
            s.NUM_ITERS: solution.iterations,
            s.EXTRA_STATS: {
                "decision": "cpu",
                "reason": NO_CARD,
                "primal_residual": solution.primal_residual,
                "dual_residual": solution.dual_residual,
                "overflow": solution.overflow,
            },
        }
        status = self.status(solution)
        if status == s.SOLVER_ERROR:
            return failure_solution(status, attr)
        n_eq = inverse_data[self.DIMS].zero
        duals = utilities.get_dual_values(solution.y[:n_eq], utilities.extract_dual_value, inverse_data[self.EQ_CONSTR])
        duals.update(utilities.get_dual_values(solution.y[n_eq:], utilities.extract_dual_value, inverse_data[self.NEQ_CONSTR]))
        return CvxpySolution(
            status,
            solution.objective + inverse_data[s.OFFSET],
            {self.VAR_ID: solution.x},
            duals,
            attr,
        )
