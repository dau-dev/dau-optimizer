"""Error of the golden methods against a reference, by iterations and fractional bits.

``python -m dau_optimizer.envelope`` prints the table for each family.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .golden import ADMM, FastGradient
from .problems import MPC, CondensedMPC, Huber, Lasso, Portfolio, Unmixing
from .reference import reference

__all__ = ("EnvelopeRow", "error_envelope", "format_envelope")


@dataclass(frozen=True)
class EnvelopeRow:
    """Worst case over the samples at one operating point.

    ``fractional_bits`` is ``None`` for the float64 run of the same iteration.
    ``objective_error`` is ``|f(x) - f*| / max(1, |f*|)``, ``solution_error`` is
    ``max |x - x*|``.
    """

    method: str
    iterations: int
    fractional_bits: int | None
    objective_error: float
    solution_error: float
    primal_residual: float
    dual_residual: float
    overflow: bool


def error_envelope(
    family: Portfolio | MPC | CondensedMPC | Unmixing | Lasso | Huber,
    method: type[ADMM | FastGradient],
    iterations: tuple[int, ...],
    fractional_bits: tuple[int, ...],
    samples: int = 4,
    word_bits: int = 32,
) -> list[EnvelopeRow]:
    """Run ``method`` on ``samples`` instances of ``family`` at every
    (iterations, fractional bits) pair and in float64, against Clarabel."""
    instances = []
    for seed in range(samples):
        values = family.sample(seed)
        instances.append((family.qp(values), *reference(family, values)))
    rows = []
    for count in iterations:
        for bits in (None, *fractional_bits):
            golden = method(iterations=count, word_bits=word_bits, fractional_bits=bits or 0)
            results = [(golden.solve(qp, exact=bits is not None), x_star, f_star) for qp, x_star, f_star in instances]
            rows.append(
                EnvelopeRow(
                    method=method.__name__,
                    iterations=count,
                    fractional_bits=bits,
                    objective_error=max(abs(r.objective - f) / max(1.0, abs(f)) for r, _, f in results),
                    solution_error=max(float(np.max(np.abs(r.x - x))) for r, x, _ in results),
                    primal_residual=max(r.primal_residual for r, _, _ in results),
                    dual_residual=max(r.dual_residual for r, _, _ in results),
                    overflow=any(r.overflow for r, _, _ in results),
                )
            )
    return rows


def format_envelope(rows: list[EnvelopeRow]) -> str:
    header = "| method | iterations | fractional bits | objective error | solution error | primal residual | dual residual | overflow |"
    lines = [header, "|" + "---|" * 8]
    for r in rows:
        bits = "float64" if r.fractional_bits is None else str(r.fractional_bits)
        lines.append(
            f"| {r.method} | {r.iterations} | {bits} | {r.objective_error:.1e} | {r.solution_error:.1e} "
            f"| {r.primal_residual:.1e} | {r.dual_residual:.1e} | {'yes' if r.overflow else 'no'} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    iterations, bits = (25, 50, 100, 200), (12, 16, 20, 24)
    families = (
        (Unmixing(), (FastGradient, ADMM)),
        (Unmixing(sum_to_one=False), (FastGradient, ADMM)),
        (Portfolio(n=50), (FastGradient, ADMM)),
        (Portfolio(n=200), (FastGradient, ADMM)),
        (CondensedMPC(), (FastGradient, ADMM)),
        (MPC(), (ADMM,)),
        (Lasso(), (ADMM,)),
        (Huber(), (ADMM,)),
    )
    for family, methods in families:
        for method in methods:
            print(f"\n{family}\n")
            print(format_envelope(error_envelope(family, method, iterations, bits)))
