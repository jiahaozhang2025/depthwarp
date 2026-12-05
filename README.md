<h1 align="center">depth-warp</h1>

<p align="center">
  Registration of thick samples whose drift between imaging rounds changes with depth.
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
  <img alt="Python 3.9 to 3.12" src="https://img.shields.io/badge/python-3.9%E2%80%933.12-blue.svg">
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/depth-warp-schematic-dark.png">
    <img src="docs/depth-warp-schematic.png" width="88%" alt="Two rounds of a bead stack seen from the side, the second drifting more with depth, and one plane seen from above, where the second round is shifted, stretched and bent; shift, stretch and bend each measured plane by plane and fitted as a curve in depth, one sample trimmed and one curve held constant where the beads give out; the two rounds registered.">
  </picture>
</p>

Imaging a thick sample over many rounds, such as gel-embedded or expanded
tissue, moves it a little between rounds. That movement is rarely a single
offset: the gel swells or shrinks, so the shift changes with depth, and the
sample can turn, stretch or bend across the field of view. One rigid offset
per round leaves errors that grow with depth. Registering every plane on its
own is noisy, and fails outright on planes with little signal.

depth-warp measures the shift plane by plane from fiducial beads imaged in
every round, then fits each quantity as a smooth curve in depth. The curve
averages out per-plane noise, trims failed planes, and carries the
registration through planes where the beads give out.

## How it works

1. **Measure per plane.** At sample depths, the moving round's bead stack is
   searched in depth for the plane that matches the reference plane, then
   correlated in xy within a bounded window around a rigid offset.
2. **Fit in depth.** Each measured quantity becomes a curve in depth: a
   polynomial, or a cubic spline whose stiffness is chosen by
   cross-validation (a straight line unless the samples call for more).
   Samples that disagree with the curve are trimmed.
3. **Register.** The curves give every plane its transform, applied as one
   resampling.

Beyond a shift, the same measure-then-fit scheme handles one angle per round,
a linear part (stretch and shear) and a smooth field across the frame for a
gel that bends, each changing with depth. The round angle combines with
either the linear part or the field.

## Modules

| Step | Module |
|---|---|
| Fiducial filter, correlation, bounded peak search, tile displacements | `correlation` |
| Rigid offset | `rigid` |
| z shift per plane, and its curve in depth | `zshift` |
| xy shift per plane, and its curves in depth | `xyshift` |
| Linear part of one pair of planes, and its curves in depth | `affine`, `affinedepth` |
| Smooth field of one pair of planes, and its curves in depth | `bspline`, `bsplinedepth` |
| One angle per round | `roundangle` |
| Curves in depth: polynomial, spline, behavior beyond the samples | `polynomialcurve`, `splinecurve`, `endhold` |

Every function takes arrays (planes, or samples against depth), so the steps
can be combined in any pipeline. `PolynomialCurve` and `SplineCurve` have the
same methods, so each step can use either.

## Installation

Python 3.9 to 3.12.

```bash
pip install git+https://github.com/jiahaozhang2025/depth-warp.git
```

The package is imported as `depthwarp`.

## Example

The xy drift of a bead stack: measured plane by plane, then fitted as a curve
in depth.

```python
import numpy as np
from depthwarp import correlation
from depthwarp.polynomialcurve import PolynomialCurve

# fixedStack, movingStack: the same bead stack in two rounds, one plane per depth
depths = np.arange(len(fixedStack)) * 0.5        # um


def bead_filter(plane):
    return correlation.filter_fiducial(plane, highPassSigma=2, medianFilter=False,
                                       edgeWidth=10, zeroBelowPercentile=95)


# measure per plane: the shift that brings each moving plane onto the reference
shifts = np.array([
    correlation.bounded_correlation_peak(bead_filter(f), bead_filter(m), 0.0, 0.0,
                                         bound=15)[:2]
    for f, m in zip(fixedStack, movingStack)])

# fit in depth, trimming planes that disagree
curve = PolynomialCurve(2, trimIterations=3, trimSigma=3.0)
dyCurve, kept = curve.fit(depths, shifts[:, 0])
dxCurve, _ = curve.fit(depths, shifts[:, 1])
dyAtEveryPlane = curve.evaluate(dyCurve, depths)
dxAtEveryPlane = curve.evaluate(dxCurve, depths)
```

For drift that no low-order polynomial follows, `SplineCurve(domain=(depths[0],
depths[-1]), intervals=6, trimIterations=3, trimSigma=3.0)` is a drop-in
replacement.

## Used in

[MERlin](https://github.com/jiahaozhang2025/MERlin) (research fork), as the
`FiducialDepthWarp3D` analysis task for thick-tissue MERFISH.

## Acknowledgements

Developed in the Xiaowei Zhuang laboratory at Harvard University. The round
angle started from Lida Cheng's per-field rotation correction.

## License

MIT, see [LICENSE](LICENSE).
