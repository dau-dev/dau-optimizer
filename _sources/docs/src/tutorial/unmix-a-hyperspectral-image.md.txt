# Tutorial: unmix a hyperspectral image

A hyperspectral image has a spectrum in each pixel instead of three colors. In
this tutorial we will take spectra of printed squares, each a mixture of red,
blue and yellow ink, and work out how much of each ink is in each square. The
mixtures are known, so we can check the answers.

You need `dau-optimizer` installed.

## Step 1: get the data

The measurements are from the
[checkerboard dataset](https://doi.org/10.5281/zenodo.15632215) by Haijen,
Koirala and Scheunders, published under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This repository has
an unmodified copy of its 78 KB sample file. Download it:

```bash
curl -LO https://raw.githubusercontent.com/dau-dev/dau-optimizer/main/dau_optimizer/tests/checkerboard.mat
```

Start Python in the same directory and load the file:

```python
import numpy as np
from scipy.io import loadmat

data = loadmat("checkerboard.mat", squeeze_me=True)["data"][()]
image = data["X"].T.reshape(7, 14, 130)
spectra = data["E"].T
printed = data["ground_truth"].T.reshape(7, 14, 3)
print(image.shape, spectra.shape, data["materials"])
```

You should see:

```
(7, 14, 130) (3, 130) ['red' 'blue' 'yellow']
```

We now have a small image of 7 rows and 14 columns, with 130 bands in each
pixel. Each column is one printed mixture. Each row is the same 14 mixtures
photographed with the light at a different angle. `spectra` has the spectrum of
each pure ink, measured in the light of the first row.

## Step 2: unmix the image

Pass the image and the ink spectra to `unmix`, and compare the first four
pixels with what was printed:

```python
from dau_optimizer.unmixing import unmix

result = unmix(image, spectra)
print(result.fractions[0, :4].round(2))
print(printed[0, :4])
```

The output should look like this:

```
[[0.23 0.54 0.23]
 [0.22 0.78 0.  ]
 [0.48 0.   0.52]
 [0.52 0.28 0.21]]
[[0.25 0.5  0.25]
 [0.25 0.75 0.  ]
 [0.5  0.   0.5 ]
 [0.5  0.25 0.25]]
```

The columns are red, blue and yellow. The first pixel was printed with 25% red,
50% blue and 25% yellow, and we found 23%, 54% and 23%. Notice that the inks
missing from the second and third pixels came out as exactly 0.

## Step 3: look at the light

Print the brightness of each row, and how far its fractions are from the
printed ones on average:

```python
print(result.brightness.mean(axis=1).round(2))
print(np.abs(result.fractions - printed).mean(axis=(1, 2)).round(3))
```

```
[0.97 0.78 0.58 0.44 0.35 0.28 0.2 ]
[0.021 0.02  0.025 0.053 0.05  0.056 0.07 ]
```

The last row has a fifth of the light of the first. Its fractions are still
within 0.07 of the printed ones on average, because `unmix` reports the light
separately as `brightness`.

## Step 4: see what happens without the brightness

Many unmixing methods require the coefficients of a pixel to sum to one, which
leaves no room for a change in the light. Try it:

```python
fixed = unmix(image, spectra, sum_to_one=True)
print(np.abs(fixed.fractions - printed).mean(axis=(1, 2)).round(3))
```

```
[0.035 0.152 0.274 0.343 0.392 0.413 0.417]
```

The first row is still close, since the ink spectra were measured in its light.
The error grows as the light fades.

The residual shows the problem without knowing the printed fractions. It is the
part of each spectrum that the inks do not explain:

```python
print(fixed.residual.mean(axis=1).round(3))
print(result.residual.mean(axis=1).round(3))
```

```
[0.015 0.097 0.185 0.244 0.288 0.321 0.36 ]
[0.006 0.004 0.006 0.007 0.007 0.007 0.007]
```

## Step 5: do it from the command line

Save the image as a `.npy` file and the spectra as a `.csv` file with a column
for each ink:

```python
np.save("image.npy", image)
np.savetxt("spectra.csv", spectra.T, delimiter=",", header="red,blue,yellow", comments="")
```

Leave Python and run:

```bash
python -m dau_optimizer.unmixing image.npy spectra.csv maps.npz
```

It prints the average over the image and writes the maps to `maps.npz`:

```
| material | mean fraction |
|---|---|
| red | 0.306 |
| blue | 0.355 |
| yellow | 0.339 |
```

You have now unmixed an image, checked it against known mixtures, and seen why
the brightness matters. To use an image of your own, you need the spectra of
its materials in the same bands and units. The
[command reference](../reference/commands.md) describes the files and what the
maps can and cannot tell apart.
