# depthwarp

Registration of thick, gel-embedded samples imaged over several rounds, from
fiducial bead stacks. Each round's drift changes with depth, in z and in xy,
and the gel can turn, stretch or bend across the frame. depthwarp measures that
drift plane by plane and fits it as smooth curves in depth: polynomials or
penalized splines, chosen separately for each step.

It is the registration behind `FiducialDepthWarp3D` in
[jiahaozhang2025/MERlin](https://github.com/jiahaozhang2025/MERlin), a research
fork of [MERlin](https://github.com/emanuega/MERlin). The functions work on
arrays (planes, or samples against depth) and do not import MERlin. MERlin's
side is `merlin/analysis/depth.py` (the tasks: run the steps per field of view
and write the tables) and `merlin/util/depth.py` (pick each step's curve type
from the options, read the bead planes, build the tables).

## Steps and modules

| Step | Module |
|---|---|
| Fiducial filter, ZNCC, bounded correlation peak, tile displacements | `correlation` |
| Rigid xy offset: 2D fiducial frame, walk into the bead stack | `rigid` |
| z shift per sample plane, gate, z curve | `zshift` |
| xy shift per sample plane, camera fixed-pattern locks, xy curves | `xyshift` |
| Linear part (stretch, shear, small turn) of one plane pair | `affine` |
| The linear part's elements as curves in depth | `affinedepth` |
| Smooth field across the frame of one plane pair (B-spline) | `bspline` |
| The field's coefficients as curves in depth | `bsplinedepth` |
| One in-plane angle per round | `roundangle` |

Depth curves, used by every step that fits something in depth:

- `polynomialcurve.PolynomialCurve`: a polynomial of a given order, fitted
  with iterative sigma trimming.
- `splinecurve.SplineCurve`: a cubic B-spline with equal intervals over the
  depth range and a second-difference penalty whose weight generalised
  cross-validation picks per curve (a straight line unless the samples call
  for more), in the same trimming.
- `endhold`: what a curve does beyond its samples (`StraightEndHold`, a
  polynomial continued as a straight line; `ClampEndHold`, held constant).

Both curve types have the same methods (`fit`, `evaluate`, `zero`,
`constant`, `refit`, `columns`, `from_row`), so a step is given whichever one
the caller chooses. The per-plane steps (`affine`, `bspline`) work on any pair
of 2D planes; `affinedepth` and `bsplinedepth` fit their samples across a
stack.

Also: `resample` (shift, turn, rigid and linear resampling of a plane),
`transforms` (`FieldTransform` and the transform of a transformation-table
row) and `splines` (the B-spline basis and the penalized fit, its weight
chosen by generalized cross-validation).

## Installation

Python 3.9 to 3.12.

```bash
git clone https://github.com/jiahaozhang2025/depthwarp.git
python -m pip install -e depthwarp
```

MERlin's `FiducialDepthWarp3D` imports it; MERlin's installation installs it.

## Example

The linear part between two bead planes that are already at the same depth:

```python
from functools import partial
from depthwarp import affine, correlation

def bead_filter(image):
    return correlation.filter_fiducial(image, highPassSigma=3,
                                       medianFilter=True, edgeWidth=20,
                                       zeroBelowPercentile=99)

fixed, moving = bead_filter(fixedPlane), bead_filter(movingPlane)
dy, dx, snr, onEdge = correlation.bounded_correlation_peak(
    fixed, moving, 0.0, 0.0, bound=500)
tileFit = partial(affine.affine_tile_fit, tiles=6, minSnr=8.0, minTiles=8,
                  bound=10)
record = affine.measure_affine_plane(fixed, moving, dy, dx, passes=1,
                                     tileFit=tileFit)
# record['dxx'], record['dxy'], record['dyx'], record['dyy']: L - I
```

## Credit

depthwarp was developed in the Xiaowei Zhuang laboratory as part of a research
fork of MERlin (George Emanuel, Stephen Eichhorn, Leonardo Sepulveda; Aaron
Halpern's fork). The round angle started from Lida Cheng's per-FOV rotation
correction. If you use it, cite MERlin:

> Emanuel, G., Eichhorn, S. W., and Zhuang, X. (2020). *MERlin — scalable and
> extensible MERFISH analysis software*, v0.1.6.
> [doi:10.5281/zenodo.3758540](https://doi.org/10.5281/zenodo.3758540)

## License

MIT, see [LICENSE](LICENSE).
