# Commands

The package has five command-line modules, run with `python -m`. Each prints
Markdown tables to standard output.

## `python -m dau_optimizer.envelope`

Prints the error of the golden methods against Clarabel for `Unmixing()` with
and without the sum-to-one row, `Portfolio(n=50)`, `Portfolio(n=200)` and
`CondensedMPC()` (`FastGradient` and `ADMM`) and for `MPC()`, `Lasso()` and
`Huber()` (`ADMM`), at 25, 50, 100 and 200 iterations and at 12, 16, 20 and 24
fractional bits, with a float64 row for each iteration count. Each row is the
worst case over four sampled solves with 32-bit words. It takes no arguments.

| Column            | Meaning                                                 |
| ----------------- | ------------------------------------------------------- |
| `objective error` | `abs(f(x) - f*) / max(1, abs(f*))`                      |
| `solution error`  | largest absolute difference from the reference solution |
| `primal residual` | largest primal residual against the true problem        |
| `dual residual`   | largest dual residual against the true problem          |
| `overflow`        | `yes` when any integer run overflowed its word          |

## `python -m dau_optimizer.bench`

Times a batch of solves of each family, warm, on a process pool, and prints
microseconds per solve with the worst residuals and the error against Clarabel.
Each solver is set up once per worker, outside the timed region.

| Option         | Default      | Meaning                                                                                                                                            |
| -------------- | ------------ | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--families`   | all          | `unmixing-5`, `unmixing-20`, `nnls-20`, `portfolio-20`, `portfolio-50`, `portfolio-100`, `portfolio-200`, `mpc`, `mpc-condensed`, `lasso`, `huber` |
| `--solvers`    | all          | `osqp`, `osqp-codegen`, `clarabel`, `moreau`, `fast-gradient`, `fast-gradient-numba`, `admm`, `admm-numba`                                         |
| `--solves`     | 10000        | solves in the batch                                                                                                                                |
| `--iterations` | 100          | iterations of `fast-gradient` and `admm`                                                                                                           |
| `--processes`  | one per core | worker processes                                                                                                                                   |

`osqp-codegen` needs a C compiler and CMake, `moreau` needs Moreau, and the
`-numba` solvers need numba. A solver whose dependency does not import or build
is skipped. Moreau and numba come with the `bench` extra
(`pip install "dau-optimizer[bench]"`).

## `python -m dau_optimizer.model`

Prints the rate and resource estimate of a card running each golden method on
each benchmark family: multiply-accumulates per iteration, DSP48 slices per
lane and per engine, engines that fit, the resource that limits them, cycles per
solve, compute and link time, and microseconds per solve over the batch.

The part, the clock, the host-to-card rate and the job cost come from a
platform option, which `dau-build` resolves (`pip install dau-build`). The
option must state `budget.dsp_multiplier_bits`, `host_link.h2c_bytes_per_s` and
`host_link.job_tail_seconds`; the clock is the fastest of its job clock tiers.

| Option            | Default   | Meaning                                                           |
| ----------------- | --------- | ----------------------------------------------------------------- |
| `--platform`      | required  | platform option, for example `platforms/example/probe`            |
| `--config-dir`    | none      | config directory holding platform options of your own             |
| `--batch`         | 10000     | solves in one job                                                 |
| `--iterations`    | 100       | iterations per solve                                              |
| `--word-bits`     | 32 18     | word lengths to estimate                                          |
| `--utilization`   | 1.0       | largest fraction of each resource the engines may take            |
| `--solves`        | one batch | solves of each structure over its life                            |
| `--build-minutes` | none      | time to build a design for one structure; needed with `--host-us` |
| `--margin`        | 1.5       | smallest speedup counted as a win                                 |
| `--host-us`       | none      | `FAMILY=US` pairs: the host's best microseconds per solve         |

With `--host-us`, each row for a listed family also shows the host rate, the
rate with the batch split between card and host, the speedup, the solves after
which the build pays for itself, and a verdict: `build` when the speedup reaches
`--margin` and the build pays for itself within `--solves`, otherwise `STOP`.

### `python -m dau_optimizer.model --large`

Prints the same estimate for the large portfolio families of
`dau_optimizer.large_portfolio` on each platform option given. A matrix that
does not fit on chip streams from the platform's memory tier, which must then
state `bandwidth_bytes_per_s`.

| Option                | Default        | Meaning                                                 |
| --------------------- | -------------- | ------------------------------------------------------- |
| `--platforms`         | required       | one or more platform options                            |
| `--config-dir`        | none           | config directory holding platform options of your own   |
| `--sizes`             | 1000 3000 5000 | assets                                                  |
| `--factors`           | 20 50 100      | factors of the factor model                             |
| `--scenarios`         | 1000 5000      | return scenarios of the CVaR family                     |
| `--factor-iterations` | 200            | iterations on the factor model                          |
| `--dense-iterations`  | 150            | iterations on the dense covariance                      |
| `--cvar-iterations`   | 15000          | iterations on the CVaR family                           |
| `--data-bits`         | 18             | data word length                                        |
| `--word-bits`         | 25             | iterate word length                                     |
| `--batch`             | 250            | solves in one job                                       |
| `--utilization`       | 0.8            | largest fraction of each resource the engines may take  |
| `--build-hours`       | none           | build time, one per platform; needed with `--host-us`   |
| `--host-us`           | none           | `CASE=US` pairs, `CASE` as printed in the `case` column |

## `python -m dau_optimizer.large_portfolio MODE`

Times host solvers on the large long-only portfolio families. `MODE` is one of:

| Mode             | Times                                                                       |
| ---------------- | --------------------------------------------------------------------------- |
| `single`         | one cold solve on one core, best of three (one when a solve takes over 5 s) |
| `throughput`     | independent solves sharing the structure and the data matrix, on every core |
| `backtest`       | backtests of `--days` days, each day starting from the day before's weights |
| `frontier`       | an efficient frontier of 50 risk aversions on one day's values              |
| `per-solve-data` | solves whose factor model differs per solve                                 |
| `cvar`           | the mean-CVaR family against HiGHS's simplex                                |
| `precision`      | the fixed-point factor method per data and iterate word length              |
| `host`           | the host's matrix-product rates and memory read rate                        |

| Option        | Default      | Meaning                                          |
| ------------- | ------------ | ------------------------------------------------ |
| `--n`         | 1000         | assets                                           |
| `--factors`   | 50           | factors of the factor model                      |
| `--dense`     | off          | use a dense shrunk sample covariance             |
| `--scenarios` | 2000         | return scenarios for `cvar`                      |
| `--solvers`   | per mode     | solver forms to time                             |
| `--solves`    | 64           | solves for `throughput` and `per-solve-data`     |
| `--days`      | 250          | days in each backtest                            |
| `--processes` | one per core | worker processes                                 |
| `--tol`       | 1e-9         | tolerance of the first-order methods             |
| `--json`      | none         | file to which results are appended as JSON lines |

skfolio, used by the `skfolio` forms, and numba come with the `bench` extra.

## `python -m dau_optimizer.unmixing IMAGE SPECTRA MAPS`

Fits each pixel of a hyperspectral image as a non-negative combination of the
spectra of known materials, and prints the mean fraction of each material over
the image. The same function in Python is `dau_optimizer.unmixing.unmix`.

| Argument       | Meaning                                                                                                                                          |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `IMAGE`        | `.npy` file with the bands on its last axis                                                                                                      |
| `SPECTRA`      | `.csv` file with a header row of material names, a column for each material and a row for each band, in the bands and units of the image         |
| `MAPS`         | `.npz` file to write                                                                                                                             |
| `--sum-to-one` | hold the coefficients of each pixel to a sum of one, which fits only an image lit like the spectra; without it their sum is the pixel brightness |

`MAPS` contains these arrays, each map with the shape of the image without its
bands:

| Array        | Meaning                                                                                    |
| ------------ | ------------------------------------------------------------------------------------------ |
| `materials`  | the names from the header of `SPECTRA`                                                     |
| `fractions`  | the fraction of each material, on a last axis that sums to one                             |
| `brightness` | the factor from the mixed material spectra to the pixel, 1 when it is lit like the spectra |
| `residual`   | the root mean square over the bands of the pixel minus its fit, in the units of the image  |

A pixel with a band that is not finite is NaN in the three maps, and a pixel of
brightness 0 has NaN fractions.

The spectra must be linearly independent, so there can be no more materials than
bands. A material that is not in `SPECTRA` raises the residual or is counted as
the materials it resembles.
Without `--sum-to-one`, a dark material left out of `SPECTRA` lowers the
brightness, as shade does.
