"""The xy shift of a moving bead stack against the reference, as curves in
depth (y and x).

At sample planes, the moving plane at the depth the z curve gives is
correlated with the reference plane, its peak searched within a bound of
the rigid offset (measure_xy_shift). Samples that are the camera's fixed
pattern rather than the beads can be dropped (is_zero_lock,
keep_near_zero_locks). The samples are fitted with depth curves, polynomials
(polynomialcurve, optionally held straight beyond the kept samples by
endhold.StraightEndHold) or penalized splines (splinecurve), whichever the
caller passes (fit_xy_curves)."""

import numpy as np

from depthwarp.correlation import bounded_correlation_peak


def xy_sample_planes(planeCount: int, step: int) -> list:
    """The planes xy is sampled at.

    Args:
        planeCount: the stack's planes.
        step: the sampling step, in planes.
    Returns:
        every step'th plane but the first and last.
    """
    return list(range(1, planeCount - 1, step))


def is_zero_lock(zero, rigidY: float, rigidX: float, reachPx: float,
                 minRigidPx: float) -> bool:
    """Is an xy sample the camera's fixed pattern?

    Two frames from the same camera share it, and it correlates at exactly
    zero shift whatever the sample did.

    Args:
        zero: (zeroBest, peakDistance) from
            correlation.bounded_correlation_peak.
        rigidY, rigidX: the rigid offset, the search window's center.
        reachPx: how close to zero shift the window's best pixel must be.
        minRigidPx: how far from zero the rigid offset must be (a stack
            that really sits near zero keeps its samples).
    Returns:
        true when the correlation at zero shift is at least the window's
        best, the window's best pixel is within reachPx of zero shift, and
        the rigid offset is more than minRigidPx from zero.
    """
    zeroBest, peakDistance = zero
    return bool(
        zeroBest
        and peakDistance <= float(reachPx)
        and np.hypot(rigidY, rigidX) > float(minRigidPx))


def measure_xy_shift(fixedImage: np.ndarray, movingImage: np.ndarray,
                     rigidY: float, rigidX: float, bound: int,
                     zeroLock=None, fixedFft=None):
    """The xy shift of one sample plane.

    Args:
        fixedImage: the reference plane.
        movingImage: the moving plane, already at the fitted depth.
        rigidY, rigidX: the rigid offset, the search window's center.
        bound: the search window's half-width, in px.
        zeroLock: None (no test), or (reachPx, minRigidPx) of is_zero_lock.
        fixedFft: as in correlation.bounded_correlation_peak.
    Returns:
        (dy, dx, snr, onEdge, lock).
    """
    if zeroLock is None:
        dy, dx, snr, onEdge = bounded_correlation_peak(
            fixedImage, movingImage, rigidY, rigidX, bound,
            fixedFft=fixedFft)
        return dy, dx, snr, onEdge, False
    dy, dx, snr, onEdge, zero = bounded_correlation_peak(
        fixedImage, movingImage, rigidY, rigidX, bound, zeroShift=True,
        fixedFft=fixedFft)
    return dy, dx, snr, onEdge, is_zero_lock(zero, rigidY, rigidX,
                                             *zeroLock)


def keep_near_zero_locks(sampleZ, sampleY, sampleX, zeroLock,
                         keepPx: float):
    """Keep the flagged samples that lie on their neighbors' line.

    A stack whose xy drifts through zero has samples flagged as locks that
    are measurements. A flagged sample is kept when it lies within keepPx of
    the straight line between the nearest unflagged finite samples above and
    below it in depth; a block of flags with no unflagged sample beyond it
    stays flagged.

    Args:
        sampleZ, sampleY, sampleX: the samples.
        zeroLock: the flags.
        keepPx: the distance, in px (0: keep none).
    Returns:
        (locks, kept): the flags without the kept samples, and the kept
        samples.
    """
    lock = np.asarray(zeroLock, dtype=bool).copy()
    kept = np.zeros(len(lock), bool)
    reach = float(keepPx)
    if reach <= 0 or not lock.any():
        return lock, kept
    z = np.asarray(sampleZ, dtype=float)
    y = np.asarray(sampleY, dtype=float)
    x = np.asarray(sampleX, dtype=float)
    finite = np.isfinite(z) & np.isfinite(y) & np.isfinite(x)
    anchor = np.flatnonzero(~lock & finite)
    anchor = anchor[np.argsort(z[anchor], kind='stable')]
    za = z[anchor]
    for i in np.flatnonzero(lock & finite):
        below = np.flatnonzero(za < z[i])
        above = np.flatnonzero(za > z[i])
        if not len(below) or not len(above):
            continue
        j, k = anchor[below[-1]], anchor[above[0]]
        t = (z[i] - z[j]) / (z[k] - z[j])
        lineY = y[j] + t * (y[k] - y[j])
        lineX = x[j] + t * (x[k] - x[j])
        if np.hypot(y[i] - lineY, x[i] - lineX) <= reach:
            kept[i] = True
    return lock & ~kept, kept


def hold_kept_range(curve, sampleZ, fit):
    """Append the depth range of the kept samples to a held curve.

    Args:
        curve: the xy curve; only an endhold.StraightEndHold is held.
        sampleZ: the samples' depths.
        fit: (coefficients, kept) from its fit.
    Returns:
        (coefficients with the kept samples' depth range appended, or
        unbounded if none kept, kept) for a held curve; fit unchanged
        otherwise.
    """
    if not curve.held:
        return fit
    coefficients, kept = fit
    depths = np.asarray(sampleZ, dtype=float)[np.asarray(kept, bool)]
    lo, hi = ((float(depths.min()), float(depths.max())) if len(depths)
              else (-np.inf, np.inf))
    return curve.hold(coefficients, lo, hi), kept


def fit_xy_curves(curve, sampleZ, sampleY, sampleX, zeroLock,
                  rigidY: float, rigidX: float, rejectZeroLock: bool):
    """The y and x curves through the xy samples.

    Args:
        curve: a polynomialcurve.PolynomialCurve (optionally in an
            endhold.StraightEndHold) or a splinecurve.SplineCurve.
        sampleZ, sampleY, sampleX: the samples.
        zeroLock: the zero-shift locks.
        rigidY, rigidX: the rigid offset, in the frame the samples are in.
        rejectZeroLock: leave the locks out. If fewer than
            curve.minimumPoints samples remain, no curve can be fitted and
            the curves are the constant rigid offset.
    Returns:
        ((yCoefficients, yKept), (xCoefficients, xKept), rigidFallback);
        with the rigid fallback, kept is all false.
    """
    if not rejectZeroLock:
        return (hold_kept_range(curve, sampleZ,
                                curve.fit(sampleZ, sampleY)),
                hold_kept_range(curve, sampleZ,
                                curve.fit(sampleZ, sampleX)), False)
    usable = (~np.asarray(zeroLock, dtype=bool)
              & np.isfinite(sampleZ) & np.isfinite(sampleY)
              & np.isfinite(sampleX))
    if int(usable.sum()) < curve.minimumPoints:
        nothing = np.zeros(len(sampleZ), bool)
        return ((curve.constant(rigidY), nothing),
                (curve.constant(rigidX), nothing.copy()), True)
    return (hold_kept_range(curve, sampleZ,
                            curve.fit(sampleZ, sampleY, usable)),
            hold_kept_range(curve, sampleZ,
                            curve.fit(sampleZ, sampleX, usable)), False)


def shift_at(curve, shiftCoefficients, rigidY: float, rigidX: float,
             zPosition: float):
    """The (dy, dx) a moving plane is shifted by when sampled at a depth.

    Args:
        curve: the xy curve.
        shiftCoefficients: (y, x) curves, or None.
        rigidY, rigidX: the rigid offset.
        zPosition: the depth.
    Returns:
        the rigid offset, or, given curves, the xy fit at that depth.
    """
    if shiftCoefficients is None:
        return rigidY, rigidX
    yCoefficients, xCoefficients = shiftCoefficients
    return (float(curve.evaluate(yCoefficients, float(zPosition))),
            float(curve.evaluate(xCoefficients, float(zPosition))))
