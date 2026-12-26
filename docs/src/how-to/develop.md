# Develop and contribute

Contributions are welcome under the
[Apache 2.0 license](https://github.com/dau-dev/dau-optimizer/blob/main/LICENSE).
Sign off every commit with a Developer Certificate of Origin line
(`git commit -s`).

## Set up

```bash
git clone https://github.com/dau-dev/dau-optimizer.git
cd dau-optimizer
make develop
```

`make develop` installs the package in editable mode with its development
dependencies, which include Moreau, numba and skfolio for the benchmarks. `make`
with no arguments lists the targets.

Nothing in this repository needs an FPGA card, Vivado or a simulator. The
`osqp-codegen` solver in `python -m dau_optimizer.bench` builds OSQP's
generated C as a Python extension and needs a C compiler and CMake. Without
them, that solver is skipped.

## Lint, type-check, test

```bash
make lint       # ruff, mdformat and codespell
make checks     # distribution check and ty
make coverage   # the suite, with coverage
```

Run `make lint`, `make checks` and `make coverage` before opening a pull
request. `make fix` applies ruff's and mdformat's fixes.

## Documentation

The pages under `docs/src` and the README make up the documentation site. It
is built with [yardang](https://github.com/python-project-templates/yardang)
from `[tool.yardang]` in `pyproject.toml`, which lists the pages in order, and
the docs workflow publishes it to GitHub Pages after each green build on
`main`. To build it locally:

```bash
uv pip install "yardang[themes]"
yardang build
```

The site is written to `docs/html`.

## Pull requests

Work on a fork and open a pull request against `main`. A draft is fine while
the change is in progress. Squash into logical commits, all signed. Open an
issue first for anything larger than a fix.
