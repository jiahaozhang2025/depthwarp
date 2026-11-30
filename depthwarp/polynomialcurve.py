"""Polynomial depth curves: a quantity measured at sample depths (z offset,
xy shift, an element of the linear part, a frame-field coefficient) as a
polynomial in depth, fitted with iterative sigma trimming.

A curve is its coefficient array in np.polyval order. PolynomialCurve has
the same methods as splinecurve.SplineCurve, so a step can be given either
one."""

import numpy as np


def robust_polyfit(z: np.ndarray, values: np.ndarray, order: int,
                   trimIterations: int, trimSigma: float, usable=None):
    """Polynomial fit with iterative sigma trimming.

    Args:
        z, values: the samples.
        order: the polynomial's order.
        trimIterations: the trimming passes.
        trimSigma: the cut, in robust sd of the residuals.
        usable: boolean, one per sample (None: all); the others are left out
            of the fit altogether, as if they were not finite.
    Returns:
        (coefficients, kept): the coefficients in np.polyval order (zero
        with fewer than order + 2 finite usable samples), and the samples
        the fit is based on (those that survive the trimming).
    """
    z = np.asarray(z, dtype=float)
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(z) & np.isfinite(values)
    if usable is not None:
        finite &= np.asarray(usable, dtype=bool)
    if finite.sum() < order + 2:
        return np.zeros(order + 1), finite

    kept = finite.copy()
    for _ in range(trimIterations):
        if kept.sum() < order + 2:
            break
        coefficients = np.polyfit(z[kept], values[kept], order)
        residuals = values - np.polyval(coefficients, z)
        scale = 1.4826 * np.median(
            np.abs(residuals[kept] - np.median(residuals[kept]))) + 1e-9
        candidate = finite & (np.abs(residuals) < trimSigma * scale)
        if candidate.sum() < order + 2:
            break
        kept = candidate

    if kept.sum() < order + 2:
        kept = finite
    return np.polyfit(z[kept], values[kept], order), kept


class PolynomialCurve:

    """Depth curves that are polynomials of one order."""

    name = 'polynomial'
    held = False

    def __init__(self, order: int, trimIterations: int = None,
                 trimSigma: float = None):
        """
        Args:
            order: the polynomial's order.
            trimIterations, trimSigma: the robust fit's sigma trimming
                (robust_polyfit); only fit() uses them.
        """
        self.order = order
        self.trimIterations = trimIterations
        self.trimSigma = trimSigma

    @property
    def size(self) -> int:
        """Coefficients per curve."""
        return int(self.order) + 1

    @property
    def minimumPoints(self) -> int:
        """Samples the robust fit needs to trim anything."""
        return self.order + 2

    def zero(self) -> np.ndarray:
        """The zero curve."""
        return np.zeros(self.size)

    def constant(self, value: float) -> np.ndarray:
        """The constant curve of this value."""
        return np.r_[np.zeros(int(self.order)), float(value)]

    def fit(self, z, values, usable=None):
        """Robust fit (robust_polyfit).

        Args:
            z, values: the samples.
            usable: as in robust_polyfit.
        Returns:
            (coefficients, kept).
        """
        return robust_polyfit(z, values, self.order, self.trimIterations,
                              self.trimSigma, usable)

    def refit(self, z, values) -> np.ndarray:
        """A curve through a densely given curve: least squares, no
        trimming.

        Args:
            z, values: the curve's values at depths z.
        Returns:
            the coefficients.
        """
        return np.polyfit(z, values, self.order)

    def evaluate(self, coefficients, z):
        """The curve at depth(s) z.

        Args:
            coefficients: the curve.
            z: a depth or an array of depths.
        Returns:
            a float for a scalar z, else an array.
        """
        scalar = np.ndim(z) == 0
        values = np.polyval(coefficients, z)
        return float(values) if scalar else values

    def columns(self, prefix: str, coefficients) -> dict:
        """The coefficient-table columns of a curve.

        Args:
            prefix: the curve's name in the table.
            coefficients: the curve.
        Returns:
            {'<prefix>_c<k>': coefficient}, k the power of z.
        """
        coefficients = np.asarray(coefficients, dtype=float)
        return {'%s_c%d' % (prefix, k): float(v)
                for k, v in enumerate(coefficients[::-1])}

    def from_row(self, row, prefix: str) -> np.ndarray:
        """The inverse of columns().

        Args:
            row: a coefficient-table row.
            prefix: the curve's name in the table.
        Returns:
            the curve; powers the row does not have are left out.
        """
        return np.array([float(row['%s_c%d' % (prefix, k)])
                         for k in range(int(self.order), -1, -1)
                         if '%s_c%d' % (prefix, k) in row])
