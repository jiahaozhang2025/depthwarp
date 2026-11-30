"""depthwarp: depth-dependent registration of thick, gel-embedded samples from
fiducial bead stacks, as polynomial or spline curves in depth.

Each step is its own module, working on arrays (planes, or samples against
depth); a pipeline task reads the images, picks the curve type for each
step and calls them:

    correlation      fiducial filter, ZNCC, bounded correlation peak, tiles
    resample         shift, turn, rigid and linear resampling of a plane
    transforms       FieldTransform, and the transform of a table row
    splines          uniform cubic B-spline basis, penalized fit
    polynomialcurve  depth curves as polynomials (PolynomialCurve)
    splinecurve      depth curves as penalized splines (SplineCurve)
    endhold          what a depth curve does beyond its samples
    rigid            rigid offset: 2D frame, walk into the bead stack
    zshift           z offset per sample plane, gate, z curve
    xyshift          xy shift per sample plane, zero-shift locks, xy curves
    affine           linear part of one plane pair
    affinedepth      the linear part's elements as depth curves
    bspline          frame field of one plane pair
    bsplinedepth     the field's coefficients as depth curves
    roundangle       one in-plane angle per round
"""

__version__ = '0.1.0'
