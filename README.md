# dau optimizer

Batched convex optimization on dau FPGA cards

[![Build Status](https://github.com/dau-dev/dau-optimizer/actions/workflows/build.yaml/badge.svg?branch=main&event=push)](https://github.com/dau-dev/dau-optimizer/actions/workflows/build.yaml)
[![codecov](https://codecov.io/gh/dau-dev/dau-optimizer/branch/main/graph/badge.svg)](https://codecov.io/gh/dau-dev/dau-optimizer)
[![License](https://img.shields.io/github/license/dau-dev/dau-optimizer)](https://github.com/dau-dev/dau-optimizer)
[![PyPI](https://img.shields.io/pypi/v/dau-optimizer.svg)](https://pypi.python.org/pypi/dau-optimizer)

## Overview

`dau-optimizer` solves the same small convex QP many times with the structure fixed and the values changing per solve: a portfolio rebalance per day of a backtest, or an MPC step per measured state. The structure (sizes, sparsity, constraint kinds, word lengths) is what a card would be built for, and the values are what would be sent to it on each solve.

This release has no card path. It contains:

- Problem families with a seed: `Portfolio`, a long-only mean-variance QP with a factor-model covariance, a budget and per-asset bounds, and `MPC`, a linear MPC with box constraints on states and inputs. Each gives the canonical QP `minimize 1/2 x'Px + q'x subject to l <= Ax <= u` and a CVXPY problem whose per-solve values are `cp.Parameter`s.
- Golden models of two fixed-iteration methods in exact integer arithmetic, with the word length, fractional bits and iteration count as fields: `FastGradient` (box and budget constraints) and `ADMM` in the OSQP form (any linear constraints). Neither divides inside its loop; the host computes step sizes and the cached inverse once per structure. Each run reports primal and dual residuals against the true problem and an overflow flag, and `solve(qp, exact=False)` runs the same iteration in float64 so quantization error and iteration error can be told apart.
- `DAU`, a CVXPY solver that runs the integer ADMM golden on the host and reports the decision `cpu`.
- Reference solutions through CVXPY with Clarabel, OSQP and Moreau, and `python -m dau_optimizer.envelope`, which prints the error of each method against Clarabel by iteration count and fractional bits.
- `python -m dau_optimizer.bench`, which times a batch of solves (10,000 by default) of each family on a process pool over every core, warm, and prints microseconds per solve with the worst residuals and the error against Clarabel. It times OSQP updating its vectors with warm starts, OSQP's generated C, Clarabel updating in place, Moreau's CPU backend, and the two golden iterations in float64, vectorized across the batch with NumPy and compiled per solve with numba. Moreau and numba come with the `bench` extra; a solver that does not import or build is skipped.
- `dau_optimizer.large_portfolio`, long-only portfolios at 1,000 to 5,000 assets: mean-variance with a proportional transaction cost over a factor-model or dense covariance, and mean-CVaR over return scenarios. Host forms are Clarabel, OSQP, HiGHS and skfolio on the structure-exploiting formulations, and the first-order methods a card would run, compiled with numba: accelerated proximal gradient with adaptive restart (its prox is a soft threshold around the previous weights, clamped to the box, with the budget found by a Newton search) and restarted PDHG for CVaR. `fixed_point_fista` runs the factor method in integer arithmetic with a narrow data word and a wider iterate word. `python -m dau_optimizer.large_portfolio MODE` times one solve, a batch sharing the factor model, backtests chained through the previous weights, an efficient frontier, a factor model per solve, CVaR, or the fixed-point formats; `python -m dau_optimizer.model --large --platforms …` prices the same methods on each platform option given.
- `python -m dau_optimizer.model`, a rate and resource model for a card running a golden method: multiply-accumulates per iteration, DSP48 slices per engine, how many engines fit the part, cycles per solve, link time and the fixed job cost spread over the batch. Given the host's best measured rate (`--host-us portfolio-20=…`) it splits the batch between card and host, prices a build of the structure in solves and says whether the speedup reaches the margin to build. The part, clock, link rate and job cost are a platform option's (`--platform platforms/example/probe`, resolved by `dau-build`; `--config-dir` adds options of your own), so the model holds no board.

```python
from dau_optimizer import DAU, FastGradient, Portfolio, assign

family = Portfolio(n=50)
values = family.sample(0)  # expected returns and previous weights for one solve

problem = family.cvxpy()
assign(problem, values)
problem.solve(solver=DAU(iterations=100, word_bits=32, fractional_bits=20))
print(problem.status, problem.solver_stats.extra_stats["decision"])
# optimal cpu

result = FastGradient(iterations=100, word_bits=32, fractional_bits=20).solve(family.qp(values))
print(result.overflow, result.primal_residual < 1e-4, result.dual_residual < 1e-4)
# False True True
```

At 32-bit words with 20 fractional bits and 100 iterations, both methods land within about 1e-5 of Clarabel on these families. Each 4 fractional bits cut the error by about 16 until the iteration count binds. The status from `DAU` is `optimal` when both residuals are within its `tolerance` (default 1e-4), `optimal_inaccurate` when they are not, and `solver_error` when the integer datapath overflowed.

Supported: QPs with a positive semidefinite objective and linear equality and inequality constraints, through `DAU` or directly as a `QP`. `FastGradient` also needs a positive definite `P` and constraints that are a box, optionally with one budget row.

Not supported: second-order, exponential, power and semidefinite cones, integer variables, warm starts, adaptive step sizes, convergence tests (every solve runs its full iteration count) and gradients of the solution.

## Documentation

The full documentation is at
[dau-dev.github.io/dau-optimizer](https://dau-dev.github.io/dau-optimizer/).

- **Reference**: [Commands](docs/src/reference/commands.md) lists the options of the four command-line modules.
- **How-to guides**: [Develop and contribute](docs/src/how-to/develop.md).

## Installation

Requires Python 3.12 or newer.

```bash
pip install dau-optimizer
```

The benchmarks' optional solvers (Moreau, numba and skfolio) come with the `bench` extra:

```bash
pip install "dau-optimizer[bench]"
```

For development:

```bash
git clone https://github.com/dau-dev/dau-optimizer.git
cd dau-optimizer
pip install -e ".[develop]"
```

> [!NOTE]
> This library was generated using [copier](https://copier.readthedocs.io/en/stable/) from the [Base Python Project Template repository](https://github.com/python-project-templates/base).
