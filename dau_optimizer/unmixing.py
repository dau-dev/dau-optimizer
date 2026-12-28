"""Unmix a hyperspectral image: how much of each material is in each pixel.

:func:`unmix` takes an image with a spectrum per pixel and the spectra of the
materials in the scene, and fits each pixel as a non-negative combination of
those spectra. It is the problem of :class:`~dau_optimizer.problems.Unmixing`
for an image of your own, solved exactly.

The solver is an active-set method run on many pixels at once. Each pixel
keeps the set of materials present in it, and the pixels with the same set
share one least-squares factorization per round. An image has many more
pixels than sets when the materials are few.

``python -m dau_optimizer.unmixing image.npy spectra.csv maps.npz`` does the
same for files.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

__all__ = ("Unmixed", "unmix")

CHUNK_PIXELS = 65_536
"""Pixels solved together: enough to share factorizations, and small enough
that a memory-mapped image is not read whole."""


@dataclass(frozen=True, eq=False)
class Unmixed:
    """The maps of an image, each with the image's shape without its bands.

    ``fractions`` has a last axis of materials and sums to one over it.
    ``brightness`` multiplies the fractions to give the fitted combination:
    1 is as bright as the material spectra. ``residual`` is the root mean
    square over the bands of the pixel minus its fit. All three are NaN where
    the pixel has a band that is not finite, and ``fractions`` is NaN where
    ``brightness`` is 0.
    """

    fractions: np.ndarray
    brightness: np.ndarray
    residual: np.ndarray


def unmix(image: np.ndarray, spectra: np.ndarray, sum_to_one: bool = False) -> Unmixed:
    """Fit each pixel of ``image`` as a non-negative combination of ``spectra``.

    ``image`` is ``(..., bands)`` and ``spectra`` ``(materials, bands)``, in
    the same units. The coefficients of a pixel are its brightness times its
    fractions, so a shaded pixel keeps its fractions. With ``sum_to_one`` the
    coefficients are held to a sum of one and the brightness is 1, which fits
    only an image lit like the spectra.
    """
    image, spectra = np.asarray(image), np.asarray(spectra, dtype=np.float64)
    materials, bands = spectra.shape
    if image.shape[-1] != bands:
        raise ValueError(f"the image has {image.shape[-1]} bands and the spectra {bands}")
    if np.linalg.matrix_rank(spectra) < materials:
        raise ValueError("the spectra are linearly dependent, so they do not determine the fractions")
    q, r = np.linalg.qr(spectra.T)
    pixels = image.reshape(-1, bands)
    x, residual = np.full((len(pixels), materials), np.nan), np.full(len(pixels), np.nan)
    for start in range(0, len(pixels), CHUNK_PIXELS):
        chunk = np.asarray(pixels[start : start + CHUNK_PIXELS], dtype=np.float64)
        finite = np.isfinite(chunk).all(axis=1)
        chunk, rows = chunk[finite], start + np.flatnonzero(finite)
        x[rows] = _active_set(r, chunk @ q, sum_to_one)
        residual[rows] = np.sqrt(np.mean((chunk - x[rows] @ spectra) ** 2, axis=1))
    brightness = x.sum(axis=1)
    fractions = np.divide(x, brightness[:, None], out=np.full_like(x, np.nan), where=brightness[:, None] > 0)
    shape = image.shape[:-1]
    return Unmixed(fractions.reshape(*shape, materials), brightness.reshape(shape), residual.reshape(shape))


def _active_set(r: np.ndarray, y: np.ndarray, sum_to_one: bool) -> np.ndarray:
    """``argmin ||r x - y||`` over ``x >= 0``, and ``sum(x) == 1`` if asked, per row of ``y``.

    Every iterate is feasible and no step raises the objective. A round
    solves each row over its present materials alone. If a coefficient comes
    out non-positive, the row moves toward that answer until the first one
    reaches zero, and drops it. Otherwise the row takes the answer and adds
    the material that lowers the objective fastest, or is done if none does.
    """
    n = r.shape[1]
    x = np.full((len(y), n), 1.0 / n)
    present = np.ones(x.shape, dtype=bool)
    norms = np.linalg.norm(r, axis=0)
    tolerance = 1e-12 * norms * (np.linalg.norm(y, axis=1, keepdims=True) + sum_to_one * norms.max())
    todo = np.arange(len(y))
    while len(todo):
        target = _solve_present(r, y[todo], present[todo], sum_to_one)
        at = x[todo]
        blocked = present[todo] & (target <= 0)
        ratio = np.divide(at, at - target, out=np.zeros_like(at), where=at > target)
        step = np.min(ratio, axis=1, initial=1.0, where=blocked, keepdims=True)
        at = np.where(blocked.any(axis=1, keepdims=True), np.maximum(at + step * (target - at), 0.0), target)
        at[blocked & (ratio <= step)] = 0.0
        x[todo] = at
        present[todo] = at > 0

        # A material just added that comes straight back out gains less than rounding.
        stalled = step[:, 0] == 0
        solved = ~blocked.any(axis=1)
        gradient = (at @ r.T - y[todo]) @ r
        if sum_to_one:
            gradient -= np.mean(gradient, axis=1, where=at > 0, keepdims=True)
        gradient[at > 0] = 0.0
        gradient[gradient >= -tolerance[todo]] = 0.0
        adding = solved & (gradient.min(axis=1) < 0)
        present[todo[adding], gradient[adding].argmin(axis=1)] = True
        todo = todo[adding | ~(solved | stalled)]
    return x


def _solve_present(r: np.ndarray, y: np.ndarray, present: np.ndarray, sum_to_one: bool) -> np.ndarray:
    """Least squares over each row's present materials, one factorization per distinct set."""
    out = np.zeros(present.shape)
    sets, group, counts = np.unique(present, axis=0, return_inverse=True, return_counts=True)
    for members, rows in zip(sets, np.split(np.argsort(group, kind="stable"), np.cumsum(counts)[:-1])):
        columns = np.flatnonzero(members)
        if sum_to_one:
            *free, last = columns
            base = r[:, last]
            solution = np.linalg.lstsq(r[:, free] - base[:, None], (y[rows] - base).T)[0].T
            out[rows[:, None], free] = solution
            out[rows, last] = 1.0 - solution.sum(axis=1)
        else:
            out[rows[:, None], columns] = np.linalg.lstsq(r[:, columns], y[rows].T)[0].T
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m dau_optimizer.unmixing", description=__doc__.splitlines()[0])
    parser.add_argument("image", help=".npy file, bands last")
    parser.add_argument("spectra", help=".csv file, a column per material under its name and a row per band")
    parser.add_argument("maps", help=".npz file to write")
    parser.add_argument("--sum-to-one", action="store_true", help="hold the coefficients of each pixel to a sum of one")
    args = parser.parse_args(argv)
    with open(args.spectra) as file:
        materials = [name.strip() for name in file.readline().split(",")]
        spectra = np.loadtxt(file, delimiter=",", ndmin=2).T
    result = unmix(np.load(args.image, mmap_mode="r"), spectra, args.sum_to_one)
    np.savez(args.maps, materials=materials, fractions=result.fractions, brightness=result.brightness, residual=result.residual)
    print("| material | mean fraction |\n|---|---|")
    for name, fraction in zip(materials, np.nanmean(result.fractions.reshape(-1, len(materials)), axis=0)):
        print(f"| {name} | {fraction:.3f} |")


if __name__ == "__main__":
    main()
