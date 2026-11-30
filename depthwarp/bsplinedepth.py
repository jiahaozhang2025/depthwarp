"""The frame field of a bead stack as curves in depth.

Each coefficient of g = F - F(c), measured plane by plane (bspline), is
fitted as a depth curve, a polynomial or a penalized spline, whichever the
caller passes, optionally held constant beyond the depths of the stack's
good samples (endhold.ClampEndHold). The stack's xy samples, which measure
the shift a whole-frame correlation averages, are then moved to the frame
center with the fitted field."""

import numpy as np

from depthwarp.transforms import FieldTransform


def bspline_curves_at(curve, curves, zPositions) -> np.ndarray:
    """One component of the field at each depth.

    Args:
        curve: the curve type of the coefficients' curves.
        curves: the component's curve per coefficient.
        zPositions: the depths.
    Returns:
        an (n, count) array of coefficients.
    """
    zPositions = np.asarray(zPositions, dtype=float)
    return np.column_stack([curve.evaluate(c, zPositions) for c in curves]) \
        if len(curves) else np.zeros((len(zPositions), 0))


def zero_field(curve, count: int) -> dict:
    """No field: {'x': [zero curve] * count, 'y': [...]}.

    Args:
        curve: the curve type of the coefficients' curves.
        count: coefficients per component.
    """
    return {axis: [curve.zero() for _ in range(count)]
            for axis in ('x', 'y')}


def fit_bspline_depth(samples, curve, count: int, minSamples: int) -> dict:
    """Fit every coefficient of the field in depth and move the xy samples
    to the frame center.

    Args:
        samples: one bspline.measure_bspline_plane record per sample depth,
            with zPos. The records of a fitted stack gain kept_fraction (the
            share of the coefficient curves that kept the sample) and
            centre_shift_y / _x (the bspline_samples column names):
            s = s_w + <g_z>, the frame shift plus the mean of the fitted
            field weighted as the frame correlation weighs it.
        curve: a polynomialcurve.PolynomialCurve or splinecurve.SplineCurve,
            or either in an endhold.ClampEndHold, which holds every
            coefficient of the stack beyond the depths of its good samples.
        count: coefficients per component.
        minSamples: with fewer usable samples nothing is fitted: g is zero.
    Returns:
        a dict: source ('fit' or 'identity'), fitted, n_samples, n_good,
        reason, coefficients ({'x': [curve per coefficient], 'y': [...]}),
        samples and, if fitted, residual_px (the largest median
        |sample - curve| over the coefficients) and centre_y / centre_x.
    """
    z = np.array([s['zPos'] for s in samples], dtype=float)
    good = np.array([bool(s['ok']) for s in samples], dtype=bool)
    nGood = int(good.sum())
    fitted = nGood >= minSamples
    info = {'source': 'fit' if fitted else 'identity', 'fitted': fitted,
            'n_samples': len(samples), 'n_good': nGood, 'reason': '',
            'coefficients': zero_field(curve, count), 'samples': samples}
    if not fitted:
        info['reason'] = ('only %d of %d samples usable (min %d)'
                          % (nGood, len(samples), minSamples))
        return info
    coefficients = {'x': [], 'y': []}
    keptCount = np.zeros(len(samples))
    residuals = []
    # a held curve: every coefficient of the stack is held beyond the same
    # depths, those of its good samples
    held = ((float(z[good].min()), float(z[good].max()))
            if curve.held else None)
    for axis in ('x', 'y'):
        for k in range(count):
            values = np.array([s['g%s_%d' % (axis, k)] for s in samples],
                              dtype=float)
            coefficientCurve, goodKept = curve.fit(z[good], values[good])
            if held is not None:
                coefficientCurve = curve.hold(coefficientCurve, *held)
            coefficients[axis].append(coefficientCurve)
            kept = np.zeros(len(samples), bool)
            kept[np.flatnonzero(good)] = goodKept
            keptCount += kept
            fitValues = curve.evaluate(coefficientCurve, z)
            residuals.append(np.median(np.abs(values[kept]
                                              - fitValues[kept])))
    for record, n in zip(samples, keptCount):
        record['kept_fraction'] = float(n) / (2 * count)
    info['coefficients'] = coefficients
    info['residual_px'] = float(max(residuals)) if residuals else np.nan
    # the frame shift is the displacement the frame correlation averages,
    # weighted by each pixel's contribution to it; the translation of the
    # model p + g(p) - s is s = s_w + <g_z>, g_z the depth-fitted field (for
    # a linear field <g> is g at the beads' centroid)
    fieldX = bspline_curves_at(curve, coefficients['x'], z)
    fieldY = bspline_curves_at(curve, coefficients['y'], z)
    centerY, centerX = [], []
    for i, record in enumerate(samples):
        mean = record.get('_basis_mean')
        if mean is not None:
            gx, gy = float(mean @ fieldX[i]), float(mean @ fieldY[i])
        else:
            gx, gy = 0.0, 0.0
        record['centre_shift_x'] = record['frame_shift_x'] + gx
        record['centre_shift_y'] = record['frame_shift_y'] + gy
        centerX.append(record['centre_shift_x'])
        centerY.append(record['centre_shift_y'])
    info['centre_y'] = np.array(centerY)
    info['centre_x'] = np.array(centerX)
    return info


def bspline_fit_summary(info: dict, curve, zPositions, intervals: int,
                        width: int, height: int) -> dict:
    """QC of a stack's field.

    Args:
        info: fit_bspline_depth's result.
        curve: the curve type of the coefficients' curves.
        zPositions: the depths the registration is applied at.
        intervals: B-spline intervals per side.
        width, height: the frame's size.
    Returns:
        a dict: z_min_good_um / z_max_good_um (the depth range of the good
        samples) and, if fitted, kept_fraction (the median over samples of
        the share of the coefficient curves that kept it), residual_px and
        max_border_px (the largest |g| on the frame border over zPositions).
    """
    summary = {}
    good = [s for s in info['samples'] if s['ok']]
    if good:
        summary.update(z_min_good_um=min(s['zPos'] for s in good),
                       z_max_good_um=max(s['zPos'] for s in good))
    if info['fitted']:
        intervals = int(intervals)
        fieldX = bspline_curves_at(curve, info['coefficients']['x'],
                                   zPositions)
        fieldY = bspline_curves_at(curve, info['coefficients']['y'],
                                   zPositions)
        border = 0.0
        for cx, cy in zip(fieldX, fieldY):
            gx, gy = FieldTransform(0.0, 0.0, cx, cy, intervals, width,
                                    height).border_displacement(32)
            border = max(border, float(np.max(np.hypot(gx, gy))))
        summary.update(kept_fraction=float(np.median(
            [s['kept_fraction'] for s in good])),
            residual_px=info['residual_px'], max_border_px=border)
    return summary
