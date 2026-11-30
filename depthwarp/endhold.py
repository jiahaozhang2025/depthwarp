"""What a depth curve does beyond the depths its samples covered.

A held curve carries that depth range as two trailing entries, (lo, hi),
after the curve's own coefficients; (-inf, inf) holds nothing. Both
wrappers take a PolynomialCurve or SplineCurve and have the same methods,
with fit() returning the bare curve and hold() appending the range."""

import numpy as np


class _Held:

    held = True

    def __init__(self, curve):
        """
        Args:
            curve: the PolynomialCurve or SplineCurve to hold.
        """
        self.curve = curve

    @property
    def name(self) -> str:
        return self.curve.name

    @property
    def size(self) -> int:
        """Coefficients of the bare curve (without the range)."""
        return self.curve.size

    @property
    def minimumPoints(self) -> int:
        return self.curve.minimumPoints

    @staticmethod
    def hold(coefficients, lo: float, hi: float) -> np.ndarray:
        """A bare curve with its held range appended.

        Args:
            coefficients: the bare curve.
            lo, hi: the depth range beyond which it is held.
        Returns:
            the held curve.
        """
        return np.r_[np.asarray(coefficients, dtype=float), lo, hi]

    def zero(self) -> np.ndarray:
        """The zero curve, holding nothing."""
        return np.r_[self.curve.zero(), -np.inf, np.inf]

    def constant(self, value: float) -> np.ndarray:
        """The constant curve of this value, holding nothing."""
        return np.r_[self.curve.constant(value), -np.inf, np.inf]

    def fit(self, z, values, usable=None):
        """The bare curve's robust fit, (coefficients, kept), no range."""
        return self.curve.fit(z, values, usable)

    def columns(self, prefix: str, coefficients) -> dict:
        """The bare curve's columns, then '<prefix>_hold_lo' and
        '<prefix>_hold_hi'."""
        coefficients = np.asarray(coefficients, dtype=float)
        held = {'%s_hold_lo' % prefix: float(coefficients[-2]),
                '%s_hold_hi' % prefix: float(coefficients[-1])}
        columns = self.curve.columns(prefix, coefficients[:-2])
        columns.update(held)
        return columns

    def from_row(self, row, prefix: str) -> np.ndarray:
        """The inverse of columns()."""
        return np.r_[self.curve.from_row(row, prefix),
                     float(row['%s_hold_lo' % prefix]),
                     float(row['%s_hold_hi' % prefix])]


class ClampEndHold(_Held):

    """Constant beyond the range: the curve evaluated at the depth clipped
    into (lo, hi). For a frame field (MERlin's bspline_end_hold), whose
    depth curves would otherwise run on across planes no sample saw."""

    def evaluate(self, coefficients, z):
        """The held curve at depth(s) z (a float for a scalar z)."""
        coefficients = np.asarray(coefficients, dtype=float)
        lo, hi = coefficients[-2], coefficients[-1]
        coefficients = coefficients[:-2]
        z = np.clip(np.asarray(z, dtype=float), lo, hi)
        return self.curve.evaluate(coefficients, z)


class StraightEndHold(_Held):

    """A straight line beyond the range, with the polynomial's value and
    slope at the range's end (MERlin's xy_end_hold). Polynomials only: a
    penalized spline already continues straight."""

    def __init__(self, curve):
        """
        Args:
            curve: the PolynomialCurve to hold.
        """
        if curve.name != 'polynomial':
            raise ValueError('StraightEndHold holds a polynomial curve, '
                             'not %s' % curve.name)
        super().__init__(curve)

    def evaluate(self, coefficients, z):
        """The held curve at depth(s) z (a float for a scalar z)."""
        scalar = np.ndim(z) == 0
        coefficients = np.asarray(coefficients, dtype=float)
        polynomial, (lo, hi) = coefficients[:-2], coefficients[-2:]
        depth = np.asarray(z, dtype=float)
        inside = np.clip(depth, lo, hi)
        values = (np.polyval(polynomial, inside)
                  + np.polyval(np.polyder(polynomial), inside)
                  * (depth - inside))
        return float(values) if scalar else values
