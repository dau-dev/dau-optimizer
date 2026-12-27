"""Reference solutions from established solvers, through CVXPY.

The tolerances are stated here and are tighter than any golden run reaches,
so the reference stands in for the exact optimum.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np

from .problems import MPC, CondensedMPC, Huber, Lasso, Portfolio, Unmixing, assign

__all__ = ("TOLERANCES", "reference")

TOLERANCES: dict[str, dict] = {
    cp.OSQP: {"eps_abs": 1e-9, "eps_rel": 1e-9, "max_iter": 1_000_000, "polishing": True},
    cp.CLARABEL: {"tol_gap_abs": 1e-10, "tol_gap_rel": 1e-10, "tol_feas": 1e-10},
    cp.MOREAU: {},
}


def reference(
    family: Portfolio | MPC | CondensedMPC | Unmixing | Lasso | Huber, values: dict[str, np.ndarray], solver: str = cp.CLARABEL
) -> tuple[np.ndarray, float]:
    """Solve one instance with ``solver`` at :data:`TOLERANCES`; return the
    canonical decision vector and the objective value."""
    problem = family.cvxpy()
    assign(problem, values)
    problem.solve(solver=solver, **TOLERANCES[solver])
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f"{solver} returned {problem.status}")
    return family.solution(problem), float(np.asarray(problem.value))
