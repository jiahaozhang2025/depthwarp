"""Uniform cubic B-splines and the penalized least squares they are fitted
with. Shared by the spline depth curves (splinecurve) and the frame field
across the image (bspline)."""

import numpy as np
from scipy.interpolate import BSpline


# Penalty weights tried by penalized_fit, smallest to largest. The fit's
# basis values are at most 1 and its targets are in pixels or microns, so the
# range covers an interpolating curve at the bottom and the penalty's null
# space (a straight line, or a bilinear field on the frame) at the top.
PENALTY_GRID = 10.0 ** np.arange(-4.0, 9.01, 0.5)


def uniform_knots(lo: float, hi: float, intervals: int,
                  degree: int = 3) -> np.ndarray:
    """Knots of a uniform B-spline basis on [lo, hi].

    Args:
        lo, hi: the ends of the domain.
        intervals: the number of equal intervals on [lo, hi].
        degree: the degree of the spline.
    Returns:
        the knots, extended by degree knots on each side (intervals +
        degree basis functions).
    """
    step = (float(hi) - float(lo)) / int(intervals)
    return float(lo) + step * np.arange(-degree, int(intervals) + degree + 1)


def bspline_basis(values, lo: float, hi: float, intervals: int,
                  degree: int = 3) -> np.ndarray:
    """Design matrix of the uniform B-spline basis on [lo, hi].

    Args:
        values: the points to evaluate the basis at. They are clipped into
            [lo, hi], so a curve is constant beyond its domain.
        lo, hi, intervals, degree: the basis, as in uniform_knots.
    Returns:
        an (n, intervals + degree) array. Its rows sum to 1, so a constant
        curve has every coefficient equal to that constant.
    """
    knots = uniform_knots(lo, hi, intervals, degree)
    values = np.clip(np.asarray(values, dtype=float).ravel(),
                     knots[degree], knots[-degree - 1])
    return BSpline.design_matrix(values, knots, degree,
                                 extrapolate=False).toarray()


def second_difference_penalty(count: int) -> np.ndarray:
    """D'D for the second differences of count coefficients.

    Args:
        count: the number of coefficients.
    Returns:
        a (count, count) array, zero exactly for coefficients on a straight
        line.
    """
    difference = np.diff(np.eye(count), 2, axis=0)
    return difference.T @ difference


def penalized_fit(design: np.ndarray, target: np.ndarray,
                  penalty: np.ndarray, weight: np.ndarray = None,
                  gamma: float = 1.4):
    """Penalized least squares with its weight chosen by generalized
    cross-validation.

    Minimizes sum w (target - design c)^2 + lam c'Pc over the lam of
    PENALTY_GRID that minimizes n RSS_w / (n - gamma tr(H))^2.

    Args:
        design: the (n, k) design matrix.
        target: the n values to fit.
        penalty: the (k, k) penalty P.
        weight: the n weights w (None: all 1).
        gamma: the usual guard (> 1) against cross-validation choosing too
            wiggly a fit on few points.
    Returns:
        (c, lam, edf): the coefficients, the chosen weight and the fit's
        effective number of parameters, tr(H).
    """
    n = len(target)
    w = np.ones(n) if weight is None else np.asarray(weight, dtype=float)
    weighted = design * w[:, None]
    gram = design.T @ weighted
    moment = weighted.T @ target
    best = None
    for lam in PENALTY_GRID:
        system = gram + lam * penalty + 1e-12 * np.eye(len(gram))
        coefficients = np.linalg.solve(system, moment)
        edf = float(np.trace(np.linalg.solve(system, gram)))
        if n - gamma * edf <= 0.5:
            continue
        rss = float(np.sum(w * (target - design @ coefficients) ** 2))
        score = n * rss / (n - gamma * edf) ** 2
        if best is None or score < best[0]:
            best = (score, coefficients, float(lam), edf)
    if best is None:
        # too few points for any penalty weight to leave slack: the
        # penalty's null space
        lam = float(PENALTY_GRID[-1])
        system = gram + lam * penalty + 1e-12 * np.eye(len(gram))
        coefficients = np.linalg.solve(system, moment)
        return coefficients, lam, float(np.trace(np.linalg.solve(system, gram)))
    return best[1], best[2], best[3]
