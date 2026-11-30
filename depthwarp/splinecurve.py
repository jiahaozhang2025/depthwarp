"""Spline depth curves: a quantity measured at sample depths as a cubic
B-spline with equal intervals over a depth range and a second-difference
penalty whose weight generalized cross-validation picks per curve (a
straight line unless the samples call for more), inside the same iterative
sigma trimming as the polynomial fit.

A curve is its spline coefficient array. SplineCurve has the same methods
as polynomialcurve.PolynomialCurve, so a step can be given either one. A
penalized spline is local: at the ends of the samples it follows the last
few of them and continues their slope."""

import numpy as np

from depthwarp.splines import (bspline_basis, penalized_fit,
                               second_difference_penalty)


class SplineCurve:

    """Depth curves that are penalized cubic splines."""

    # the value of MERlin's depth_fit option that picks it
    name = 'pspline'
    held = False
    # the penalty's null space is a straight line: two points fix it, and
    # the trimming needs slack on top
    minimumPoints = 4

    def __init__(self, domain, intervals: int, gamma: float = 1.4,
                 trimIterations: int = None, trimSigma: float = None):
        """
        Args:
            domain: (lo, hi), the depth range the basis covers (every depth
                a curve is evaluated at), or a function returning it, called
                when first needed.
            intervals: equal intervals over the domain (intervals + 3
                coefficients).
            gamma: the cross-validation guard against too wiggly a fit on
                few points (> 1).
            trimIterations, trimSigma: the robust fit's sigma trimming; only
                fit() uses them.
        """
        self._domain = domain
        self.intervals = int(intervals)
        self.gamma = gamma
        self.trimIterations = trimIterations
        self.trimSigma = trimSigma

    @property
    def domain(self):
        """(lo, hi)."""
        if callable(self._domain):
            self._domain = self._domain()
        return self._domain

    @property
    def size(self) -> int:
        """Coefficients per curve."""
        return self.intervals + 3

    def basis(self, z) -> np.ndarray:
        """The basis at depths z (splines.bspline_basis)."""
        lo, hi = self.domain
        return bspline_basis(z, lo, hi, self.intervals)

    def zero(self) -> np.ndarray:
        """The zero curve."""
        return np.zeros(self.size)

    def constant(self, value: float) -> np.ndarray:
        """The constant curve of this value: every coefficient is the value
        (the basis sums to 1)."""
        return np.full(self.size, float(value))

    def fit(self, z, values, usable=None):
        """Robust fit: the iterative sigma trimming of
        polynomialcurve.robust_polyfit around a penalized spline whose
        weight cross-validation picks.

        Args:
            z, values: the samples.
            usable: boolean, one per sample (None: all); the others are left
                out of the fit.
        Returns:
            (coefficients, kept): the curve (zero with fewer than
            minimumPoints finite usable samples) and the samples it is based
            on.
        """
        z = np.asarray(z, dtype=float)
        values = np.asarray(values, dtype=float)
        finite = np.isfinite(z) & np.isfinite(values)
        if usable is not None:
            finite &= np.asarray(usable, dtype=bool)
        minPoints = self.minimumPoints
        if finite.sum() < minPoints:
            return np.zeros(self.size), finite
        count = self.size
        penalty = second_difference_penalty(count)
        gamma = float(self.gamma)

        def fit(mask):
            return penalized_fit(self.basis(z[mask]), values[mask],
                                 penalty, gamma=gamma)[0]

        kept = finite.copy()
        for _ in range(self.trimIterations):
            if kept.sum() < minPoints:
                break
            coefficients = fit(kept)
            residuals = np.full(len(z), np.inf)
            residuals[finite] = values[finite] - self.basis(
                z[finite]) @ coefficients
            scale = 1.4826 * np.median(
                np.abs(residuals[kept] - np.median(residuals[kept]))) + 1e-9
            candidate = finite & (np.abs(residuals)
                                  < self.trimSigma * scale)
            if candidate.sum() < minPoints:
                break
            kept = candidate
        if kept.sum() < minPoints:
            kept = finite
        return fit(kept), kept

    def refit(self, z, values) -> np.ndarray:
        """A curve through a densely given curve: least squares, no
        trimming, no penalty.

        Args:
            z, values: the curve's values at depths z.
        Returns:
            the coefficients.
        """
        coefficients, *_ = np.linalg.lstsq(self.basis(z), values, rcond=None)
        return coefficients

    def evaluate(self, coefficients, z):
        """The curve at depth(s) z; constant beyond the domain.

        Args:
            coefficients: the curve.
            z: a depth or an array of depths.
        Returns:
            a float for a scalar z, else an array.
        """
        scalar = np.ndim(z) == 0
        values = self.basis(np.atleast_1d(z)) @ np.asarray(
            coefficients, dtype=float)
        return float(values[0]) if scalar else values

    def columns(self, prefix: str, coefficients) -> dict:
        """The coefficient-table columns of a curve.

        Args:
            prefix: the curve's name in the table.
            coefficients: the curve.
        Returns:
            {'<prefix>_s<k>': coefficient}, k the basis index.
        """
        coefficients = np.asarray(coefficients, dtype=float)
        return {'%s_s%d' % (prefix, k): float(v)
                for k, v in enumerate(coefficients)}

    def from_row(self, row, prefix: str) -> np.ndarray:
        """The inverse of columns().

        Args:
            row: a coefficient-table row.
            prefix: the curve's name in the table.
        Returns:
            the curve.
        """
        return np.array([float(row['%s_s%d' % (prefix, k)])
                         for k in range(self.size)])
