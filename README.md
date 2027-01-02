# dau optimizer

Batched convex optimization on dau FPGA cards

[![Build Status](https://github.com/dau-dev/dau-optimizer/actions/workflows/build.yaml/badge.svg?branch=main&event=push)](https://github.com/dau-dev/dau-optimizer/actions/workflows/build.yaml)
[![codecov](https://codecov.io/gh/dau-dev/dau-optimizer/branch/main/graph/badge.svg)](https://codecov.io/gh/dau-dev/dau-optimizer)
[![License](https://img.shields.io/github/license/dau-dev/dau-optimizer)](https://github.com/dau-dev/dau-optimizer)
[![PyPI](https://img.shields.io/pypi/v/dau-optimizer.svg)](https://pypi.python.org/pypi/dau-optimizer)

## Overview

`dau-optimizer` solves the same small convex QP many times with the structure fixed and the values changing per solve: the unmixing of each pixel of a hyperspectral image against one set of material spectra, an MPC step per measured state, a regression per group on one design matrix, or a portfolio rebalance per day of a backtest. The structure (sizes, sparsity, constraint kinds, word lengths) is what a card would be built for, and the values are what would be sent to it on each solve.

This release has no card path. It contains:

- `dau_optimizer.unmixing`, which unmixes a hyperspectral image of your own. `unmix(image, spectra)` fits each pixel as a non-negative combination of the material spectra you give it, and returns the fraction of each material, the brightness and the residual as maps. It solves each pixel exactly with an active-set method in NumPy. `python -m dau_optimizer.unmixing` does the same for files.
- Problem families with a seed. Each gives the canonical QP `minimize 1/2 x'Px + q'x subject to l <= Ax <= u` and a CVXPY problem whose per-solve values are `cp.Parameter`s.
  - `Unmixing`, linear spectral unmixing of one pixel: `minimize 1/2 ||E a - y||^2` over the abundances `a >= 0`, with `sum(a) == 1` (fully constrained least squares) or, with `sum_to_one=False`, without it (non-negative least squares). The endmember spectra in the columns of `E` are synthetic, drawn from the seed, and shared by every solve, so `P = E'E` is fixed and only `q = -E'y` changes with the pixel spectrum `y`. With the budget, the box is `0 <= a <= 1` (the upper bound follows from the other constraints) and the constraints have the shape of the long-only portfolio's, a box and one budget row, so `FastGradient` runs the family unchanged.
  - `MPC`, a linear MPC with box constraints on states and inputs.
  - `CondensedMPC`, the same regulator with bounds on the inputs only. The states are substituted out, so the QP is in the inputs alone over a box and `FastGradient` runs it. `P` is fixed by the dynamics and weights, and only `q`, which is linear in the measured initial state, changes per solve.
  - `Lasso` and `Huber`, regressions of one response per group on a design matrix shared by every group, in the QP forms of the OSQP benchmark suite. The residuals, and for the lasso a bound on each absolute coefficient, are variables, and the response sets the bounds of the equality rows. `P` is singular, so `ADMM` runs these families and `FastGradient` does not. At the default 10 features and 50 observations, the lasso QP has 70 variables and the Huber QP 160. Non-negative least squares on a shared matrix is `Unmixing(sum_to_one=False)`.
  - `Portfolio`, a long-only mean-variance QP with a factor-model covariance, a budget and per-asset bounds.
- Golden models of two fixed-iteration methods in exact integer arithmetic, with the word length, fractional bits and iteration count as fields: `FastGradient` (box and budget constraints) and `ADMM` in the OSQP form (any linear constraints). Neither divides inside its loop; the host computes step sizes and the cached inverse once per structure. Each run reports primal and dual residuals against the true problem and an overflow flag, and `solve(qp, exact=False)` runs the same iteration in float64 so quantization error and iteration error can be told apart.
- `DAU`, a CVXPY solver that runs the integer ADMM golden on the host and reports the decision `cpu`.
- Reference solutions through CVXPY with Clarabel, OSQP and Moreau, and `python -m dau_optimizer.envelope`, which prints the error of each method against Clarabel by iteration count and fractional bits.
- `python -m dau_optimizer.bench`, which times a batch of solves (10,000 by default) of each family on a process pool over every core, warm, and prints microseconds per solve with the worst residuals and the error against Clarabel. It times OSQP updating its vectors with warm starts, OSQP's generated C, Clarabel updating in place, Moreau's CPU backend, and the two golden iterations in float64, vectorized across the batch with NumPy and compiled per solve with numba. Moreau and numba come with the `bench` extra; a solver that does not import or build is skipped.
- `dau_optimizer.large_portfolio`, long-only portfolios at 1,000 to 5,000 assets: mean-variance with a proportional transaction cost over a factor-model or dense covariance, and mean-CVaR over return scenarios. Host forms are Clarabel, OSQP, HiGHS and skfolio on the structure-exploiting formulations, and the first-order methods a card would run, compiled with numba: accelerated proximal gradient with adaptive restart (its prox is a soft threshold around the previous weights, clamped to the box, with the budget found by a Newton search) and restarted PDHG for CVaR. `fixed_point_fista` runs the factor method in integer arithmetic with a narrow data word and a wider iterate word. `python -m dau_optimizer.large_portfolio MODE` times one solve, a batch sharing the factor model, backtests chained through the previous weights, an efficient frontier, a factor model per solve, CVaR, or the fixed-point formats; `python -m dau_optimizer.model --large --platforms …` prices the same methods on each platform option given.
- `python -m dau_optimizer.model`, a rate and resource model for a card running a golden method: multiply-accumulates per iteration, DSP48 slices per engine, how many engines fit the part, cycles per solve, link time and the fixed job cost spread over the batch. Given the host's best measured rate (`--host-us unmixing-5=…`) it splits the batch between card and host, prices a build of the structure in solves and says whether the speedup reaches the margin to build. The part, clock, link rate and job cost are a platform option's (`--platform platforms/example/probe`, resolved by `dau-build`; `--config-dir` adds options of your own), so the model holds no board.

```python
from dau_optimizer import DAU, FastGradient, Unmixing, assign

family = Unmixing(endmembers=5, bands=128)
values = family.sample(0)  # the spectrum of one pixel

problem = family.cvxpy()
assign(problem, values)
problem.solve(solver=DAU(iterations=100, word_bits=32, fractional_bits=20))
print(problem.status, problem.solver_stats.extra_stats["decision"])
# optimal cpu

result = FastGradient(iterations=1000, word_bits=32, fractional_bits=24).solve(family.qp(values))
print(result.overflow, result.primal_residual < 1e-4, result.dual_residual < 1e-4)
# False True True
```

At 32-bit words with 20 fractional bits and 100 iterations, ADMM lands within about 1e-5 of Clarabel on `MPC`, `CondensedMPC`, `Huber` and `Portfolio`, and on `Unmixing` with up to 10 endmembers, and the fast gradient method does on `Portfolio`. ADMM needs 300 iterations on `Lasso` for the same accuracy. Each 4 fractional bits cut the error by about 16 until the iteration count binds. Endmember spectra resemble one another, so `E'E` is ill-conditioned, and its condition number grows quickly with the number of endmembers. The fast gradient method needs more iterations and more fractional bits there: 1,000 iterations at 24 fractional bits land within about 1e-5 of Clarabel at 5 endmembers, and 3,000 reach a few 1e-4 at 20. At its default sizes, `CondensedMPC` has a `P` with a condition number of about 200, and the fast gradient method lands within about 1e-5 at 300 iterations and 24 fractional bits. Through `DAU`, CVXPY writes each input bound as two rows, and ADMM needs 200 iterations to reach the same accuracy. The status from `DAU` is `optimal` when both residuals are within its `tolerance` (default 1e-4), `optimal_inaccurate` when they are not, and `solver_error` when the integer datapath overflowed.

Supported: QPs with a positive semidefinite objective and linear equality and inequality constraints, through `DAU` or directly as a `QP`. `FastGradient` also needs a positive definite `P` and constraints that are a box, optionally with one budget row.

Not supported: second-order, exponential, power and semidefinite cones, integer variables, warm starts, adaptive step sizes, convergence tests (every solve runs its full iteration count) and gradients of the solution.

## Grouped solves

`solve_grouped` collects observations by key in first-seen order. It calls the problem builder once per key with NumPy columns in input order. The builder returns a `QP`. The default solver is `DAU()` on the CPU. `workers` defaults to one. With multiple workers the groups must be independent, since each worker builds and solves a complete problem.

```python
import numpy as np
from dau_optimizer import least_squares, solve_grouped

keys = ["b", "a", "b", "a"]
y = np.array([2, 3, 6, 12])
x = np.array([1, 1, 3, 4])
fits = solve_grouped(keys, least_squares, y, x, workers=2)
print(fits["b"].status, fits["b"].solution.x)
```

`least_squares(y, *features)` fits one coefficient per feature in argument order. It requires finite observations and adds no intercept. The objective omits the constant term in half the mean squared error.

The `polars` extra provides the dependency for `solve_expr`. Polars evaluates the input expressions and calls the same builder and CPU solver per group. The result is a struct with a decision vector `x` and a `status` string. Both functions return the same status and, unless the solve overflows, the same vector. On overflow, both report `solver_error`. `solve_expr` returns a null vector and `solve_grouped` retains the solver output with `solution.overflow` set. Polars solves rows with a null key as one group, while `solve_grouped` rejects a missing key.

Every grouped solve runs on the CPU, and `solve_grouped` does not need Polars. No operation can run on a card yet. Each group is one dependent solve, so work can be divided between workers or devices only at group boundaries.

`solve_grouped_split` divides the groups between two `DAU` solvers with `dau_scheduler.execute_split`. The `scheduler` extra provides `dau-scheduler`. The package imports it only when this function is called. The unit of the split is one complete group, never an observation row. The `device` solver takes the leading `device_share` of the groups in first-seen order, rounded to a whole group. The `host` solver takes the rest, and both arms run at the same time. Results keep first-seen key order and each group keeps its own solution, residuals and status, so an overflow in one group does not fail the others. A share strictly between 0 and 1 over a single group is refused before either solver runs. Both arms are CPU solvers here. `device` names the arm that would be a card, and no timing or speedup is claimed.

```python
from dau_optimizer import DAU, solve_grouped_split
from dau_scheduler import Posture, WorkSplit

split = WorkSplit(posture=Posture.COLLABORATIVE, device_share=0.5, rationale="half the groups to each solver")
fits = solve_grouped_split(keys, least_squares, y, x, split=split, host=DAU(iterations=300), device=DAU(iterations=100))
print({key: (fit.status, fit.solution.iterations) for key, fit in fits.items()})
```

```python
import polars as pl
from dau_optimizer import solve_expr

frame = pl.DataFrame({"key": keys, "x": x, "y": y})
fit = solve_expr(least_squares, "y", pl.col("x"))
print(frame.group_by("key", maintain_order=True).agg(fit.alias("fit")).unnest("fit"))
```

## Documentation

The full documentation is at
[dau-dev.github.io/dau-optimizer](https://dau-dev.github.io/dau-optimizer/).

- **Tutorial**: [Unmix a hyperspectral image](docs/src/tutorial/unmix-a-hyperspectral-image.md) finds the inks in printed squares and checks them against the known mixtures.
- **Reference**: [Commands](docs/src/reference/commands.md) lists the options of the five command-line modules.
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
