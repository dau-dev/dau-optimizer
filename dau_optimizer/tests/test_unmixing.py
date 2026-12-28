from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from dau_optimizer import Unmixing
from dau_optimizer.reference import reference
from dau_optimizer.unmixing import main, unmix


def _checkerboard():
    """The averaged squares of the checkerboard dataset (Haijen, Koirala and
    Scheunders, doi.org/10.5281/zenodo.15632215, CC BY 4.0) as a 7 by 14
    image, one row per light angle and one column per printed mixture, with
    the spectra of the three inks and the printed fractions."""
    data = loadmat(Path(__file__).parent / "checkerboard.mat", squeeze_me=True)["data"][()]
    return data["X"].T.reshape(7, 14, 130), data["E"].T, data["ground_truth"].T.reshape(7, 14, 3)


def _scene(materials, pixels, bands=60, seed=0):
    """Pixels that are far from any mixture, so that most fractions are zero."""
    rng = np.random.default_rng(seed)
    spectra = rng.uniform(0.1, 1.0, (materials, bands))
    return rng.dirichlet(np.full(materials, 0.3), pixels) @ spectra + 0.1 * rng.standard_normal((pixels, bands)), spectra


@pytest.mark.parametrize("sum_to_one", [True, False])
@pytest.mark.parametrize("materials", [2, 5, 12])
def test_matches_clarabel(materials, sum_to_one):
    family = Unmixing(endmembers=materials, sum_to_one=sum_to_one)
    values = [family.sample(seed) for seed in range(12)]
    result = unmix(np.stack([v["y"] for v in values]), family.dictionary.T, sum_to_one=sum_to_one)
    expected = np.stack([reference(family, v)[0] for v in values])
    np.testing.assert_allclose(result.fractions * result.brightness[:, None], expected, atol=1e-4)


@pytest.mark.parametrize("sum_to_one", [True, False])
@pytest.mark.parametrize("materials", [1, 3, 8, 20])
def test_every_pixel_is_optimal(materials, sum_to_one):
    """The optimality conditions of the convex problem, which only the
    minimum satisfies: the gradient is equal across the materials present
    (zero without the sum constraint) and no smaller for the others."""
    image, spectra = _scene(materials, 3000)
    result = unmix(image, spectra, sum_to_one=sum_to_one)
    x = np.nan_to_num(result.fractions * result.brightness[:, None])
    gradient = (x @ spectra - image) @ spectra.T
    present = x > 1e-9
    level = (gradient * present).sum(1) / np.maximum(present.sum(1), 1) if sum_to_one else np.zeros(len(x))
    excess = gradient - level[:, None]
    assert x.min() >= 0
    assert np.abs(excess[present]).max() < 1e-8
    assert excess.min() > -1e-8
    if sum_to_one:
        np.testing.assert_allclose(x.sum(1), 1.0, atol=1e-12)


def test_recovers_the_printed_fractions_under_any_light():
    image, spectra, printed = _checkerboard()
    result = unmix(image, spectra)
    assert result.fractions.shape == printed.shape
    assert np.abs(result.fractions - printed).mean() < 0.05
    assert np.all(np.diff(result.brightness.mean(axis=1)) < 0)
    assert np.abs(unmix(image, spectra, sum_to_one=True).fractions - printed).mean() > 0.2


def test_brightness_scales_and_fractions_do_not():
    image, spectra = _scene(4, 50)
    lit, shaded = unmix(image, spectra), unmix(0.25 * image, spectra)
    np.testing.assert_allclose(shaded.fractions, lit.fractions, atol=1e-10)
    np.testing.assert_allclose(shaded.brightness, 0.25 * lit.brightness)
    np.testing.assert_allclose(shaded.residual, 0.25 * lit.residual)


def test_residual_is_the_root_mean_square_over_the_bands():
    image, spectra = _scene(3, 20)
    result = unmix(image, spectra)
    fitted = (result.fractions * result.brightness[:, None]) @ spectra
    np.testing.assert_allclose(result.residual, np.sqrt(np.mean((image - fitted) ** 2, axis=1)))


def test_a_pixel_without_data_is_nan_and_leaves_the_others_alone():
    image, spectra = _scene(3, 6)
    masked = image.copy()
    masked[2, 5] = np.nan
    expected, result = unmix(image, spectra), unmix(masked, spectra)
    others = np.arange(6) != 2
    for name in ("fractions", "brightness", "residual"):
        assert np.isnan(getattr(result, name)[2]).all()
        np.testing.assert_allclose(getattr(result, name)[others], getattr(expected, name)[others])


def test_a_black_pixel_has_no_fractions():
    _, spectra = _scene(3, 1)
    result = unmix(np.zeros((1, 60)), spectra)
    assert np.isnan(result.fractions).all()
    assert result.brightness[0] == result.residual[0] == 0


def test_a_large_image_equals_its_pieces():
    image, spectra = _scene(3, 70_000, bands=10)
    whole = unmix(image, spectra)
    np.testing.assert_allclose(whole.fractions[-100:], unmix(image[-100:], spectra).fractions, atol=1e-12)


@pytest.mark.parametrize("sum_to_one", [True, False])
def test_integer_images_are_accepted(sum_to_one):
    image, spectra = _scene(3, 10)
    counts = np.round(1000 * np.abs(image)).astype(np.uint16)
    expected = unmix(counts.astype(np.float64), 1000 * spectra, sum_to_one=sum_to_one)
    np.testing.assert_array_equal(unmix(counts, 1000 * spectra, sum_to_one=sum_to_one).fractions, expected.fractions)


def test_mismatched_bands_are_refused():
    with pytest.raises(ValueError, match="the image has 60 bands and the spectra 59"):
        unmix(np.zeros((2, 60)), np.zeros((3, 59)))


def test_spectra_that_do_not_determine_the_fractions_are_refused():
    image, spectra = _scene(3, 2)
    with pytest.raises(ValueError, match="linearly dependent"):
        unmix(image, np.vstack([spectra, spectra[0] + spectra[1]]))


def test_command_writes_the_maps(tmp_path, capsys):
    image, spectra, _ = _checkerboard()
    np.save(tmp_path / "image.npy", image)
    np.savetxt(tmp_path / "spectra.csv", spectra.T, delimiter=",", header="red,blue,yellow", comments="")
    main([str(tmp_path / "image.npy"), str(tmp_path / "spectra.csv"), str(tmp_path / "maps.npz")])
    expected = unmix(image, spectra)
    with np.load(tmp_path / "maps.npz") as maps:
        assert maps["materials"].tolist() == ["red", "blue", "yellow"]
        np.testing.assert_allclose(maps["fractions"], expected.fractions, atol=1e-10)
        np.testing.assert_allclose(maps["brightness"], expected.brightness)
        np.testing.assert_allclose(maps["residual"], expected.residual)
    lines = capsys.readouterr().out.splitlines()
    assert lines[2] == f"| red | {expected.fractions[..., 0].mean():.3f} |"
