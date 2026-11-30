"""The linear part of a bead stack as curves in depth.

Each element of D = L - I, measured plane by plane (affine), is fitted as a
depth curve, a polynomial or a penalized spline, whichever the caller
passes. The stack's xy samples, which measure the shift where the frame's
beads are, are then moved to the frame center with the fitted L."""

import numpy as np

from depthwarp.affine import ELEMENT_INDEX, ELEMENTS


def affine_matrices(curve, coefficients, zPositions) -> np.ndarray:
    """D(z) = L(z) - I at each depth.

    Args:
        curve: the curve type of the elements' curves.
        coefficients: {element: curve}.
        zPositions: the depths.
    Returns:
        an (n, 2, 2) array, acting on (x, y).
    """
    zPositions = np.asarray(zPositions, dtype=float)
    matrices = np.zeros((len(zPositions), 2, 2))
    for (i, j), name in zip(ELEMENT_INDEX, ELEMENTS):
        matrices[:, i, j] = curve.evaluate(coefficients[name], zPositions)
    return matrices


def fit_affine_depth(samples, curve, minSamples: int, width: int,
                     height: int) -> dict:
    """Fit the elements of D in depth and move the xy samples to the frame
    center.

    Args:
        samples: one affine.measure_affine_plane record per sample depth,
            with zPos. The records gain fit_d<element>, kept_d<element> and
            centre_shift_y / _x (the affine_samples column names): the frame
            shift s_w moved from the beads' centroid b to the frame center
            c, s_w + D(z) (b - c) (the frame shift itself where nothing is
            fitted).
        curve: a polynomialcurve.PolynomialCurve or splinecurve.SplineCurve.
        minSamples: with fewer usable samples nothing is fitted: D is zero
            (L the identity).
        width, height: the frame's size.
    Returns:
        a dict: source ('fit' or 'identity'), fitted, n_samples, n_good,
        reason, coefficients ({element: curve}), samples and, if fitted,
        centre_y / centre_x (the moved xy samples).
    """
    z = np.array([s['zPos'] for s in samples], dtype=float)
    good = np.array([bool(s['ok']) for s in samples], dtype=bool)
    nGood = int(good.sum())
    fitted = nGood >= minSamples
    info = {'source': 'fit' if fitted else 'identity', 'fitted': fitted,
            'n_samples': len(samples), 'n_good': nGood, 'reason': '',
            'coefficients': None, 'samples': samples}
    if not fitted:
        info['reason'] = ('only %d of %d samples usable (min %d)'
                          % (nGood, len(samples), minSamples))
    coefficients = {}
    for name in ELEMENTS:
        values = np.array([s['d' + name] for s in samples], dtype=float)
        kept = np.zeros(len(samples), bool)
        if fitted:
            coefficients[name], goodKept = curve.fit(z[good], values[good])
            kept[np.flatnonzero(good)] = goodKept
        else:
            coefficients[name] = curve.zero()
        fitValues = curve.evaluate(coefficients[name], z)
        for record, value, isKept in zip(samples, fitValues, kept):
            record['fit_d' + name] = float(value) if fitted else np.nan
            record['kept_d' + name] = bool(isKept)
    info['coefficients'] = coefficients
    if fitted:
        # the frame shift is the displacement where the frame's beads are
        # (their centroid b); at the frame center it is s_w + D(z) (b - c)
        center = np.array([(width - 1) / 2.0, (height - 1) / 2.0])
        matrices = affine_matrices(curve, coefficients, z)
        centerY, centerX = [], []
        for record, matrix in zip(samples, matrices):
            b = np.array([record['centroid_x'], record['centroid_y']])
            correction = matrix @ (b - center) if np.all(np.isfinite(b)) \
                else np.zeros(2)
            record['centre_shift_x'] = record['frame_shift_x'] \
                + float(correction[0])
            record['centre_shift_y'] = record['frame_shift_y'] \
                + float(correction[1])
            centerX.append(record['centre_shift_x'])
            centerY.append(record['centre_shift_y'])
        info['centre_y'] = np.array(centerY)
        info['centre_x'] = np.array(centerX)
    else:
        for record in samples:
            record['centre_shift_x'] = record['frame_shift_x']
            record['centre_shift_y'] = record['frame_shift_y']
    return info


def affine_fit_summary(info: dict, curve, zPositions, width: int,
                       height: int) -> dict:
    """QC of a stack's linear part.

    Args:
        info: fit_affine_depth's result.
        curve: the curve type of the elements' curves.
        zPositions: the depths the registration is applied at.
        width, height: the frame's size.
    Returns:
        a dict: z_min_good_um / z_max_good_um (the depth range of the usable
        samples; a fitted L is extrapolated beyond it) and, if fitted,
        kept_fraction (the smallest fraction of usable samples the depth fit
        kept, over the elements), residual_ppm (the largest, over the
        elements, median |sample - fit| of the kept samples, in ppm) and
        max_corner_px (the largest displacement D(z) gives a frame corner at
        any of zPositions).
    """
    summary = {}
    good = [s for s in info['samples'] if s['ok']]
    if good:
        summary.update(z_min_good_um=min(s['zPos'] for s in good),
                       z_max_good_um=max(s['zPos'] for s in good))
    if info['fitted']:
        keptFraction, residual = [], []
        for name in ELEMENTS:
            kept = [s for s in good if s['kept_d' + name]]
            keptFraction.append(len(kept) / float(len(good)))
            residual.append(np.median(np.abs(
                [s['d' + name] - s['fit_d' + name] for s in kept])))
        corners = np.array([[0.0, 0.0], [width - 1.0, 0.0],
                            [0.0, height - 1.0],
                            [width - 1.0, height - 1.0]]) \
            - np.array([(width - 1) / 2.0, (height - 1) / 2.0])
        matrices = affine_matrices(curve, info['coefficients'], zPositions)
        summary.update(kept_fraction=float(min(keptFraction)),
                       residual_ppm=float(1e6 * max(residual)),
                       max_corner_px=float(np.max(np.hypot(
                           *np.einsum('nij,kj->ink', matrices, corners)))))
    return summary
