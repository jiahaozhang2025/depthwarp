"""The z shift of a moving bead stack against the reference, as a curve in
depth.

At sample planes, the moving stack is searched in depth for the plane that
correlates best with the reference plane (measure_z_offset). The samples
pass a gate (z_sample_gate) and are fitted with a depth curve, a polynomial
(polynomialcurve) or a penalized spline (splinecurve), whichever the caller
passes (fit_z_curve). A stack with too few good samples gets no curve here;
its neighbors can lend theirs (neighbor_donors, donor_median_curve)."""

import numpy as np

from depthwarp.correlation import parabolic_vertex, zncc
from depthwarp.resample import shift_image


def plane_spacing(zPositions) -> float:
    """The stack's plane spacing.

    Args:
        zPositions: the stack's plane depths.
    Returns:
        the median step (1 for a single plane).
    """
    zPositions = np.asarray(zPositions, dtype=float)
    return float(np.median(np.diff(zPositions))) if len(zPositions) > 1 \
        else 1.0


def z_sample_planes(planeCount: int, searchRange: int, step: int) -> list:
    """The planes z is sampled at.

    Args:
        planeCount: the stack's planes.
        searchRange: the depth search's half-width, in planes.
        step: the sampling step, in planes.
    Returns:
        every step'th plane whose depth search stays inside the stack.
    """
    return list(range(searchRange + 1, planeCount - searchRange - 1, step))


def depth_score(fixedImage: np.ndarray, movingImage: np.ndarray,
                shiftY: float, shiftX: float, minimumOverlap: int) -> float:
    """ZNCC of the reference plane and a moving plane shifted by
    (shiftY, shiftX) (correlation.zncc)."""
    return zncc(fixedImage, shift_image(movingImage, shiftY, shiftX),
                minimumOverlap)


def peak_depth(scores, searchRange: int, planeSpacing: float):
    """The best of the scores of a depth search.

    Args:
        scores: the scores of planes -searchRange .. +searchRange;
            non-finite scores count as -1.
        searchRange: the search's half-width, in planes.
        planeSpacing: the plane spacing.
    Returns:
        (offset, score): the offset in depth units, refined by a parabola
        through the best score and its neighbors, and the best score.
    """
    scores = np.where(np.isfinite(scores), scores, -1.0)
    best = int(np.argmax(scores))
    sub = 0.0
    if 0 < best < len(scores) - 1:
        sub = parabolic_vertex(scores[best - 1], scores[best],
                               scores[best + 1])
    return (best - searchRange + sub) * planeSpacing, float(scores[best])


def measure_z_offset(fixedImage: np.ndarray, movingPlane, shiftY: float,
                     shiftX: float, searchRange: int, planeSpacing: float,
                     minimumOverlap: int):
    """The z offset of one sample plane.

    Args:
        fixedImage: the reference plane.
        movingPlane: delta -> the moving stack's plane delta planes from the
            sample plane, for delta in -searchRange .. +searchRange.
        shiftY, shiftX: the xy shift applied to each moving plane.
        searchRange: the search's half-width, in planes.
        planeSpacing: the plane spacing.
        minimumOverlap: as in correlation.zncc.
    Returns:
        (offset, score), see peak_depth.
    """
    scores = []
    for delta in range(-searchRange, searchRange + 1):
        scores.append(depth_score(fixedImage, movingPlane(delta), shiftY,
                                  shiftX, minimumOverlap))
    return peak_depth(scores, searchRange, planeSpacing)


def z_sample_gate(offsets: np.ndarray, scores: np.ndarray, ceiling: float,
                  minScore, rejectAtSearchLimit: bool) -> np.ndarray:
    """Which z samples may enter the fit.

    The score alone does not catch a railed search: a railed argmax is
    still scored against whatever sits at the edge of the search, which can
    correlate perfectly well.

    Args:
        offsets, scores: the samples.
        ceiling: the search's half-width, in depth units.
        minScore: the score a sample needs (0 or None: any).
        rejectAtSearchLimit: drop samples on the +-ceiling (an argmax that
            railed rather than found a peak).
    Returns:
        boolean, one per sample: finite and through both tests.
    """
    good = np.isfinite(offsets) & np.isfinite(scores)
    minScore = float(minScore or 0.0)
    if minScore > 0:
        good &= scores >= minScore
    if rejectAtSearchLimit and ceiling > 0:
        good &= np.abs(offsets) < ceiling - 1e-6
    return good


def fit_z_curve(curve, gate: np.ndarray, sampleZ: np.ndarray,
                sampleOffset: np.ndarray, minGoodSamples):
    """The z curve of one stack from its gated samples.

    Args:
        curve: a polynomialcurve.PolynomialCurve or splinecurve.SplineCurve.
        gate: the samples through z_sample_gate.
        sampleZ, sampleOffset: the samples.
        minGoodSamples: with fewer samples through the gate nothing is
            fitted: the curve is zero (no depth information) and the caller
            may substitute the neighbors' curve.
    Returns:
        (nGood, fitted, coefficients, kept), kept one flag per sample (a
        gated-out sample reads as not kept).
    """
    good = int(gate.sum())
    fitted = good >= int(minGoodSamples or 0)
    if fitted:
        coefficients, gateKept = curve.fit(sampleZ[gate], sampleOffset[gate])
        # gateKept indexes the gated subset; lift it back so the QC table
        # keeps one row per sample and a gated-out sample reads as not kept
        # rather than vanishing.
        kept = np.zeros(len(gate), bool)
        kept[np.flatnonzero(gate)] = gateKept
    else:
        coefficients = curve.zero()
        kept = np.zeros(len(gate), bool)
    return good, fitted, coefficients, kept


def neighbor_donors(fov, dataChannel, usable, fovXY, minDonors: int,
                    rings):
    """The fovs that may lend their z curve to (fov, dataChannel).

    Args:
        fov, dataChannel: the stack without a curve.
        usable: the (fov, dataChannel) pairs that may donate.
        fovXY: {fov: (x, y)}.
        minDonors: the donors a ring must hold.
        rings: radii, ascending.
    Returns:
        (donors, ring): the fovs within the first ring that holds minDonors
        usable stacks, else whatever the widest ring holds.
    """
    tx, ty = fovXY[fov]
    donors, usedRing = [], rings[-1]
    for ring in rings:
        donors = [f for f in fovXY
                  if f != fov and (f, dataChannel) in usable
                  and np.hypot(fovXY[f][0] - tx, fovXY[f][1] - ty) <= ring]
        if len(donors) >= minDonors:
            usedRing = ring
            break
    return donors, usedRing


def donor_median_curve(curves) -> np.ndarray:
    """The pointwise median of the donors' curves.

    Args:
        curves: each donor's curve evaluated at the same depths.
    Returns:
        the median at those depths; refit it with the curve's refit() at
        the task's own order.
    """
    return np.median(np.vstack(curves), axis=0)
