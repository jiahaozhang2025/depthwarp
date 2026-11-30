"""depthwarp on synthetic bead images and samples with known answers.

Run with `python -m unittest discover tests` from the repository root.
"""
import unittest
from functools import partial

import cv2
import numpy as np

from depthwarp import (affine, bspline, correlation, resample, roundangle,
                    xyshift, zshift)
from depthwarp.polynomialcurve import PolynomialCurve
from depthwarp.splinecurve import SplineCurve
from depthwarp.endhold import ClampEndHold, StraightEndHold
from depthwarp.transforms import FieldTransform, row_transform

SIZE = 256
_rng = np.random.default_rng(3)
BEADS = _rng.uniform(4, SIZE - 4, (700, 2))


def beads(points, size=SIZE, sigma=1.3):
    """Gaussian beads at (row, col) points."""
    image = np.zeros((size, size))
    yy, xx = np.mgrid[-5:6, -5:6]
    for y, x in points:
        iy, ix = int(round(y)), int(round(x))
        if 5 <= iy < size - 5 and 5 <= ix < size - 5:
            image[iy - 5:iy + 6, ix - 5:ix + 6] += 1000 * np.exp(
                -((yy + iy - y) ** 2 + (xx + ix - x) ** 2) / (2 * sigma ** 2))
    return image


def bead_filter(image):
    return correlation.filter_fiducial(image, 2, False, 6, 50)


class Curves(unittest.TestCase):

    def test_polynomial_recovers_a_cubic_and_trims_an_outlier(self):
        z = np.linspace(0, 40, 30)
        truth = np.array([1e-4, -3e-3, 0.2, 1.5])
        values = np.polyval(truth, z)
        values[7] += 25.0
        curve = PolynomialCurve(3, trimIterations=3, trimSigma=3.0)
        coefficients, kept = curve.fit(z, values)
        self.assertFalse(kept[7])
        self.assertEqual(kept.sum(), 29)
        np.testing.assert_allclose(coefficients, truth, atol=1e-8)
        self.assertIsInstance(curve.evaluate(coefficients, 3.0), float)

    def test_polynomial_columns_round_trip(self):
        curve = PolynomialCurve(2)
        coefficients = np.array([0.5, -1.0, 2.0])
        columns = curve.columns('x', coefficients)
        self.assertEqual(columns, {'x_c0': 2.0, 'x_c1': -1.0, 'x_c2': 0.5})
        np.testing.assert_array_equal(curve.from_row(columns, 'x'),
                                      coefficients)

    def test_spline_fits_a_line_as_a_line(self):
        z = np.linspace(0, 50, 25)
        values = 0.3 * z - 2.0 + _rng.normal(0, 0.01, len(z))
        calls = []

        def domain():
            calls.append(1)
            return (0.0, 50.0)

        curve = SplineCurve(domain, 4, gamma=1.4, trimIterations=3,
                             trimSigma=3.0)
        self.assertEqual(calls, [])          # the domain is read lazily
        coefficients, kept = curve.fit(z, values)
        fitted = curve.evaluate(coefficients, z)
        self.assertLess(np.max(np.abs(fitted - (0.3 * z - 2.0))), 0.02)
        self.assertEqual(len(coefficients), curve.size)
        self.assertEqual(len(calls), 1)
        np.testing.assert_array_equal(curve.constant(4.0),
                                      np.full(curve.size, 4.0))
        np.testing.assert_allclose(curve.evaluate(curve.constant(4.0), z), 4.0)

    def test_spline_columns_round_trip(self):
        curve = SplineCurve((0.0, 1.0), 2)
        coefficients = np.arange(curve.size, dtype=float)
        np.testing.assert_array_equal(
            curve.from_row(curve.columns('z', coefficients), 'z'),
            coefficients)

    def test_straight_end_hold(self):
        curve = StraightEndHold(PolynomialCurve(2))
        held = curve.hold([1.0, 0.0, 0.0], 0.0, 2.0)       # z^2 on [0, 2]
        self.assertEqual(curve.evaluate(held, 1.0), 1.0)
        # beyond 2: the value 4 and slope 4 at z = 2, continued straight
        self.assertEqual(curve.evaluate(held, 3.0), 8.0)
        self.assertEqual(curve.evaluate(held, -1.0), 0.0)
        columns = curve.columns('y', held)
        self.assertEqual((columns['y_hold_lo'], columns['y_hold_hi']),
                         (0.0, 2.0))
        np.testing.assert_array_equal(curve.from_row(columns, 'y'), held)
        with self.assertRaises(ValueError):
            StraightEndHold(SplineCurve((0.0, 1.0), 2))

    def test_clamp_end_hold(self):
        curve = ClampEndHold(PolynomialCurve(1))
        held = curve.hold([2.0, 1.0], 0.0, 5.0)
        np.testing.assert_array_equal(
            curve.evaluate(held, np.array([-3.0, 2.0, 9.0])),
            [1.0, 5.0, 11.0])
        np.testing.assert_array_equal(curve.zero(), [0.0, 0.0, -np.inf,
                                                     np.inf])


class Correlation(unittest.TestCase):

    def test_bounded_peak_finds_a_subpixel_shift(self):
        fixed = bead_filter(beads(BEADS))
        moving = bead_filter(beads(BEADS + [3.4, -6.7]))
        dy, dx, snr, onEdge = correlation.bounded_correlation_peak(
            fixed, moving, 0.0, 0.0, 20)
        self.assertAlmostEqual(dy, -3.4, delta=0.15)
        self.assertAlmostEqual(dx, 6.7, delta=0.15)
        self.assertFalse(onEdge)
        self.assertGreater(snr, 10)

    def test_peak_stays_within_the_bound(self):
        fixed = bead_filter(beads(BEADS))
        moving = bead_filter(beads(BEADS + [30.0, 0.0]))
        dy, dx, *_ = correlation.bounded_correlation_peak(fixed, moving, 0.0,
                                                          0.0, 10)
        self.assertLessEqual(max(abs(dy), abs(dx)), 11)
        dy, dx, *_ = correlation.bounded_correlation_peak(fixed, moving, 0.0,
                                                          0.0, 40)
        self.assertAlmostEqual(dy, -30.0, delta=0.2)

    def test_zncc_of_identical_planes(self):
        image = bead_filter(beads(BEADS))
        self.assertAlmostEqual(correlation.zncc(image, image, 100), 1.0)
        self.assertTrue(np.isnan(correlation.zncc(image, image,
                                                  image.size + 1)))


class Steps(unittest.TestCase):

    def test_z_offset_of_a_shifted_stack(self):
        depth = np.linspace(-3, 3, 13)                     # 0.5 um planes
        points = np.c_[BEADS, _rng.uniform(-3, 3, len(BEADS))]

        def plane(z):
            weight = np.exp(-(points[:, 2] - z) ** 2 / 0.5)
            keep = weight > 0.05
            return bead_filter(beads(points[keep, :2]))

        fixed = plane(0.0)
        # the moving stack's plane i shows depth depth[i] + 1.0
        offset, score = zshift.measure_z_offset(
            fixed, lambda delta: plane(depth[6 + delta] + 1.0), 0.0, 0.0, 4,
            0.5, 100)
        self.assertAlmostEqual(offset, -1.0, delta=0.15)
        self.assertGreater(score, 0.8)

    def test_z_gate(self):
        good = zshift.z_sample_gate(np.array([0.1, 2.0, 0.2, np.nan]),
                                     np.array([0.9, 0.9, 0.1, 0.9]), 2.0,
                                     0.5, True)
        np.testing.assert_array_equal(good, [True, False, False, False])

    def test_xy_rigid_fallback_when_every_sample_locks(self):
        z = np.linspace(0, 20, 8)
        fits = xyshift.fit_xy_curves(PolynomialCurve(3, 3, 3.0), z,
                                      np.zeros(8), np.zeros(8),
                                      np.ones(8, bool), 7.0, -4.0, True)
        (yCurve, yKept), (xCurve, _), fallback = fits
        self.assertTrue(fallback)
        self.assertFalse(yKept.any())
        self.assertEqual(PolynomialCurve(3).evaluate(yCurve, 11.0), 7.0)
        self.assertEqual(PolynomialCurve(3).evaluate(xCurve, 11.0), -4.0)

    def test_affine_plane_recovers_a_stretch(self):
        center = (SIZE - 1) / 2.0
        linear = np.array([[1.01, 0.004], [-0.003, 0.992]])   # on (x, y)
        xy = BEADS[:, ::-1] - center
        moved = (xy @ linear.T + center)[:, ::-1]
        fixed = bead_filter(beads(BEADS))
        moving = bead_filter(beads(moved))
        dy, dx, *_ = correlation.bounded_correlation_peak(fixed, moving, 0.0,
                                                          0.0, 20)
        tileFit = partial(affine.affine_tile_fit, tiles=4, minSnr=4.0,
                          minTiles=6, bound=8)
        record = affine.measure_affine_plane(fixed, moving, dy, dx, 1,
                                             tileFit)
        self.assertTrue(record['ok'], record['reason'])
        measured = np.array([[record['dxx'], record['dxy']],
                             [record['dyx'], record['dyy']]])
        np.testing.assert_allclose(measured, linear - np.eye(2), atol=1.5e-3)

    def test_bspline_plane_of_a_pure_shift_is_flat(self):
        fixed = bead_filter(beads(BEADS))
        moving = bead_filter(beads(BEADS + [2.0, 1.0]))
        dy, dx, *_ = correlation.bounded_correlation_peak(fixed, moving, 0.0,
                                                          0.0, 20)
        tileFit = partial(bspline.bspline_tile_fit, tiles=4, minSnr=4.0,
                          minTiles=6, bound=8, gamma=1.4, intervals=2,
                          frameSize=(SIZE, SIZE))
        record = bspline.measure_bspline_plane(fixed, moving, dy, dx, 1,
                                               tileFit, 2, (SIZE, SIZE))
        self.assertTrue(record['ok'], record['reason'])
        count = bspline.coefficient_count(2)
        field = FieldTransform(0, 0, [record['gx_%d' % k] for k in range(count)],
                               [record['gy_%d' % k] for k in range(count)],
                               2, SIZE, SIZE)
        gx, gy = field.border_displacement()
        self.assertLess(np.max(np.hypot(gx, gy)), 0.2)

    def test_round_angle_of_a_turned_plane(self):
        theta = np.radians(0.4)
        image = beads(BEADS, size=SIZE)
        turned = resample.resample_rigid(image.astype(np.float32), -theta,
                                         0.0, 0.0)
        fixed, moving = bead_filter(image), bead_filter(turned)
        tileFit = partial(roundangle.rotation_tile_fit, tiles=4, minSnr=4.0,
                          minTiles=6, bound=8)
        columns, reasons, fit, aligned = roundangle.fit_rotation(
            fixed, moving, 0.0, 0.0, 1, 1.0, tileFit, 100)
        self.assertEqual(reasons, [])
        self.assertAlmostEqual(columns['angle_radians'], theta,
                               delta=0.05 * theta)
        self.assertGreater(aligned, 0.8)

    def test_round_statistics(self):
        angle, sd, se, threshold = roundangle.round_angle_statistics(
            np.array([0.01, 0.011, 0.009, 0.010, 0.05]), 1e-4, 4.0)
        self.assertEqual(angle, 0.01)
        _, deviating = roundangle.fov_deviation(0.05, True, angle, threshold)
        self.assertTrue(deviating)


class Transforms(unittest.TestCase):

    def test_row_transform_of_a_translation(self):
        t = row_transform({'xshift': 2.5, 'yshift': -1.0})
        np.testing.assert_allclose(t([[10.0, 20.0]]), [[12.5, 19.0]])

    def test_zero_field_is_the_translation(self):
        count = bspline.coefficient_count(2)
        field = FieldTransform(1.0, 2.0, np.zeros(count), np.zeros(count), 2,
                               64, 48)
        np.testing.assert_allclose(field([[5.0, 6.0]]), [[6.0, 8.0]])
        rows, cols = field.coordinate_map((48, 64))
        self.assertEqual(rows[0, 0], 2.0)
        self.assertEqual(cols[0, 0], 1.0)

    def test_shift_image_moves_content(self):
        image = np.zeros((32, 32), np.float32)
        image[10, 12] = 1.0
        shifted = resample.shift_image(image, 3.0, -2.0)
        self.assertEqual(np.unravel_index(np.argmax(shifted), shifted.shape),
                         (13, 10))
        self.assertIsNotNone(cv2)


if __name__ == '__main__':
    unittest.main()
