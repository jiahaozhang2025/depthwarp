"""The in-plane angle of a round: the sample turning about the optical axis
between rounds, taken to come from the stage, so every fov of a round turns
by the same angle.

A fov's angle is measured on one pair of planes (rotation_tile_fit,
fit_rotation): tile displacements fitted with a translation and a small
turn about the frame center, with residual passes. The round's angle is the
median over its trusted fovs, and fovs that deviate from it are flagged
(round_angle_statistics, fov_deviation)."""

import numpy as np

from depthwarp.correlation import robust_tile_lstsq, tile_displacements, zncc
from depthwarp.resample import resample_rigid, rotate_vector, shift_image


def rotation_tile_fit(fixedImage: np.ndarray, movingImage: np.ndarray,
                      tiles: int, minSnr: float, minTiles: int,
                      bound: int) -> dict:
    """Rigid fit (translation + small rotation about the frame center) to
    the tile displacements of movingImage against fixedImage, weighted by
    tile snr, with robust trimming; plus a similarity fit (one more
    parameter, an isotropic scale) on the kept tiles, as a diagnostic.

    Args:
        fixedImage, movingImage: the two planes.
        tiles: tiles per side.
        minSnr: the snr a tile needs.
        minTiles: the tiles a fit needs (positions at the tile centers).
        bound: the half-width of each tile's search window, in px.
    Returns:
        a dict: ok, reason, n_tiles, n_measured (both sides of the tile
        non-empty), n_usable (peak inside the window, snr high enough),
        n_used (kept by the trimming), theta, tx, ty (displacement sense:
        the content at reference p sits in movingImage at
        c + R(theta) (p - c) + t), rms_px (snr-weighted rms tile residual of
        the rigid fit) and scale_ppm (of the similarity fit).
    """
    n = int(tiles)
    minSnr = float(minSnr)
    minTiles = int(minTiles)
    vx, vy, dx, dy, weight, measured = tile_displacements(
        fixedImage, movingImage, n, minSnr, bound)
    result = {'ok': False, 'reason': '', 'n_tiles': n * n,
              'n_measured': measured, 'n_usable': len(vx), 'n_used': 0,
              'theta': np.nan, 'tx': np.nan, 'ty': np.nan,
              'rms_px': np.nan, 'scale_ppm': np.nan}
    if len(vx) < minTiles:
        result['reason'] = ('only %d of %d tiles usable (min %d)'
                            % (len(vx), n * n, minTiles))
        return result
    k = len(vx)
    # d = t + theta * (-v_y, v_x): rows 0..k-1 are x, k..2k-1 are y
    design = np.zeros((2 * k, 3))
    design[:k, 0] = 1.0
    design[k:, 1] = 1.0
    design[:k, 2] = -vy
    design[k:, 2] = vx
    solution, keep, rms, solve = robust_tile_lstsq(
        design, np.r_[dx, dy], weight, minTiles)
    # diagnostic: d = t + theta * (-v_y, v_x) + kappa * (v_x, v_y),
    # scale = 1 + kappa
    similarity = np.zeros((2 * k, 4))
    similarity[:, :3] = design
    similarity[:k, 3] = vx
    similarity[k:, 3] = vy
    similaritySolution, _ = solve(similarity, keep)
    result.update(ok=True, theta=float(solution[2]),
                  tx=float(solution[0]), ty=float(solution[1]),
                  n_used=int(keep.sum()), rms_px=rms,
                  scale_ppm=float(similaritySolution[3] * 1e6))
    return result


def fit_rotation(fixedImage: np.ndarray, movingImage: np.ndarray,
                 coarseY: float, coarseX: float, refinePasses: int,
                 maxDegrees: float, tileFit, minimumOverlap: int):
    """The angle of one plane pair.

    The tile fit of the coarse-shifted moving plane, residual passes on the
    moving plane resampled by the fit so far, and how well the final fit
    aligns the planes.

    Args:
        fixedImage, movingImage: the two planes.
        coarseY, coarseX: the coarse shift of the moving plane.
        refinePasses: the residual passes.
        maxDegrees: an angle beyond this is not to be trusted.
        tileFit: (fixed, moving) -> fit dict, e.g. rotation_tile_fit with
            its settings bound.
        minimumOverlap: as in correlation.zncc, for the alignment check.
    Returns:
        (columns, reasons, firstFit, alignedScore): columns, the measurement
        (first_pass_radians, first_pass_tiles_used, first_pass_residual_px,
        scale_ppm; angle_radians, angle_deg, xshift, yshift if the first
        pass fitted; n_tiles, n_tiles_usable, n_tiles_used, residual_px of
        the last pass); reasons, why the angle is not to be trusted (empty
        if it is); firstFit, the first pass's fit; alignedScore, the ZNCC of
        the planes aligned by the final fit (NaN if none).
    """
    columns, reasons = {}, []
    fit = tileFit(fixedImage, shift_image(movingImage, coarseY, coarseX))
    columns.update(first_pass_radians=fit['theta'],
                   first_pass_tiles_used=fit['n_used'],
                   first_pass_residual_px=fit['rms_px'],
                   scale_ppm=fit['scale_ppm'])
    final, alignedScore = fit, np.nan
    if not fit['ok']:
        reasons.append('first pass: ' + fit['reason'])
    else:
        # the shifted plane holds moving(q - coarse): t - coarse is the
        # displacement of the center in the moving plane itself
        theta = fit['theta']
        tx, ty = fit['tx'] - coarseX, fit['ty'] - coarseY
        # residual passes on the plane resampled by the fit so far
        for _ in range(int(refinePasses)):
            residualFit = tileFit(
                fixedImage, resample_rigid(movingImage, theta, tx, ty))
            if not residualFit['ok']:
                reasons.append('residual pass: ' + residualFit['reason'])
                final = residualFit
                break
            # content at p sits at c + R(theta) R(r) (p - c)
            #                       + R(theta) t_r + t
            rx, ry = rotate_vector(
                (residualFit['tx'], residualFit['ty']), theta)
            final = residualFit
            theta += residualFit['theta']
            tx, ty = tx + rx, ty + ry
        columns.update(angle_radians=theta,
                       angle_deg=float(np.degrees(theta)),
                       xshift=float(tx), yshift=float(ty))
        # how well the final rigid fit aligns the two planes
        alignedScore = zncc(fixedImage,
                            resample_rigid(movingImage, theta, tx, ty),
                            minimumOverlap)
        if abs(np.degrees(theta)) > float(maxDegrees):
            reasons.append('angle %.3f deg beyond rotation_max_degrees'
                           % np.degrees(theta))
    columns.update(n_tiles=final['n_tiles'], n_tiles_usable=final['n_usable'],
                   n_tiles_used=final['n_used'], residual_px=final['rms_px'])
    return columns, reasons, fit, alignedScore


def round_angle_statistics(angles, minDeviation: float, sdFactor: float):
    """The round's angle from its trusted fovs' angles.

    Args:
        angles: the trusted fovs' angles, in radians.
        minDeviation: the smallest deviation threshold, in radians.
        sdFactor: the threshold in robust sd.
    Returns:
        (angle, robustSd, standardError, threshold): the median angle,
        1.4826 x the median absolute deviation, the standard error of the
        median (1.2533 robustSd / sqrt(n)), and the deviation beyond which a
        fov is flagged, max(minDeviation, sdFactor x robustSd). With no
        angle: NaN for the first three, minDeviation for the threshold.
    """
    count = len(angles)
    if count:
        roundAngle = float(np.median(angles))
        robustSd = float(1.4826 * np.median(np.abs(angles - roundAngle)))
        standardError = 1.2533 * robustSd / np.sqrt(count)
        threshold = max(minDeviation, sdFactor * robustSd)
    else:
        roundAngle = robustSd = standardError = np.nan
        threshold = minDeviation
    return roundAngle, robustSd, standardError, threshold


def fov_deviation(angle: float, trusted: bool, roundAngle: float,
                  threshold: float):
    """A fov's angle against its round's.

    Args:
        angle: the fov's angle.
        trusted: whether the fov's angle is trusted.
        roundAngle, threshold: from round_angle_statistics.
    Returns:
        (deviation, deviating): the angle minus the round's, and whether a
        trusted fov is beyond the threshold.
    """
    deviation = float(angle) - roundAngle
    deviating = bool(trusted and np.isfinite(deviation)
                     and abs(deviation) > threshold)
    return deviation, deviating
