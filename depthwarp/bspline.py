"""A smooth field across the frame between two planes (a gel that bends),
measured on one pair of 2D planes.

The field F (the content at reference p sits in the moving plane at
p + F(p)) is a uniform cubic tensor B-spline with intervals intervals per
side, fitted to tile displacements by penalized least squares
(bspline_tile_fit). measure_bspline_plane adds the moving plane's frame
shift and residual passes. It works on any pair of planes; bsplinedepth fits
the samples of a bead stack as curves in depth.

frameSize (height, width) is the frame the field is defined on; the planes
are that size."""

import cv2
import numpy as np

from depthwarp.correlation import (correlation_centroid, kept_tile_spread,
                                   minimum_spread, tile_displacements)
from depthwarp.resample import shift_image
from depthwarp.splines import (bspline_basis, penalized_fit,
                               second_difference_penalty)
from depthwarp.transforms import FieldTransform


def coefficient_count(intervals: int) -> int:
    """Coefficients per component of the field, (intervals + 3) ** 2."""
    return (int(intervals) + 3) ** 2


def frame_design(x, y, frameSize, intervals: int) -> np.ndarray:
    """Tensor B-spline design matrix of the field.

    Args:
        x, y: the points.
        frameSize: (height, width).
        intervals: B-spline intervals per side.
    Returns:
        an (n, count) array, coefficient k = (iy, ix) as in FieldTransform.
    """
    height, width = frameSize
    intervals = int(intervals)
    bx = bspline_basis(x, 0.0, width - 1.0, intervals)
    by = bspline_basis(y, 0.0, height - 1.0, intervals)
    return (by[:, :, None] * bx[:, None, :]).reshape(len(bx), -1)


def frame_penalty(intervals: int) -> np.ndarray:
    """Second differences along x and along y of the coefficient grid.

    Args:
        intervals: B-spline intervals per side.
    Returns:
        the penalty, zero on span{1, x, y, xy}, so a heavily penalized field
        is bilinear (which holds every linear map).
    """
    count = int(intervals) + 3
    dd = second_difference_penalty(count)
    identity = np.eye(count)
    return np.kron(dd, identity) + np.kron(identity, dd)


def frame_field(coefficientsX, coefficientsY, x, y, frameSize,
                intervals: int):
    """The field's components at points (x, y).

    Args:
        coefficientsX, coefficientsY: the field.
        x, y: the points.
        frameSize, intervals: as in frame_design.
    Returns:
        (Fx, Fy), arrays.
    """
    design = frame_design(x, y, frameSize, intervals)
    return design @ coefficientsX, design @ coefficientsY


def resample_field(image: np.ndarray, coefficientsX, coefficientsY,
                   shiftX: float, shiftY: float,
                   intervals: int) -> np.ndarray:
    """A moving plane put onto the reference by a field F and the shift s it
    is measured about: out(q) = image(q + F(q) - s).

    Args:
        image: the plane.
        coefficientsX, coefficientsY: the field.
        shiftX, shiftY: the frame shift s, in the sense of
            correlation.bounded_correlation_peak.
        intervals: B-spline intervals per side.
    Returns:
        the resampled plane, float32, filled with zeros.
    """
    height, width = image.shape
    transform_ = FieldTransform(-shiftX, -shiftY, coefficientsX,
                                coefficientsY, int(intervals), width, height)
    rows, cols = transform_.coordinate_map(image.shape)
    return cv2.remap(np.ascontiguousarray(image, dtype=np.float32),
                     cols.astype(np.float32), rows.astype(np.float32),
                     interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def correlation_basis_mean(fixedImage: np.ndarray, movingImage: np.ndarray,
                           intervals: int):
    """The mean of each basis function of the field over the image, weighted
    by each pixel's contribution to the correlation of the two aligned
    planes (their product).

    Args:
        fixedImage, movingImage: the two aligned planes.
        intervals: B-spline intervals per side.
    Returns:
        the means, such that <g> = means . (g's coefficients) is the shift a
        whole-frame correlation measures under a field g; None if the
        products do not sum to a positive value.
    """
    product = (np.asarray(fixedImage, dtype=np.float64)
               * np.asarray(movingImage, dtype=np.float64))
    total = float(product.sum())
    if not total > 0:
        return None
    height, width = product.shape
    intervals = int(intervals)
    bx = bspline_basis(np.arange(width), 0.0, width - 1.0, intervals)
    by = bspline_basis(np.arange(height), 0.0, height - 1.0, intervals)
    return (by.T @ product @ bx).ravel() / total


def bspline_tile_fit(fixedImage: np.ndarray, movingImage: np.ndarray,
                     tiles: int, minSnr: float, minTiles: int, bound: int,
                     gamma: float, intervals: int, frameSize,
                     weightedPosition: bool = True) -> dict:
    """The field fitted to the tile displacements of movingImage against
    fixedImage.

    Each component is fitted by penalized least squares weighted by tile
    snr, its penalty weight picked by cross-validation. Tiles whose residual
    is more than 3 robust sd are dropped and the fit repeated, twice at most.
    The kept tiles must spread over the frame
    (correlation.MIN_SPREAD_TILES).

    Args:
        fixedImage, movingImage: the two planes.
        tiles: tiles per side.
        minSnr: the snr a tile needs.
        minTiles: the fewest tiles the fit may keep (at least 4).
        bound: the half-width of each tile's search window, in px.
        gamma: the cross-validation guard (splines.penalized_fit).
        intervals: B-spline intervals per side.
        frameSize: (height, width) of the frame the field is defined on.
        weightedPosition: a tile's position is where its beads are, not its
            center.
    Returns:
        a dict: ok, reason, n_measured, n_usable, n_used, spread_px, rms_px
        (snr-weighted rms tile residual), cx / cy (the coefficients of F's
        components) and edf (the x and y fits' effective number of
        parameters, summed).
    """
    tiles = int(tiles)
    minTiles = max(int(minTiles), 4)
    vx, vy, dx, dy, weight, measured = tile_displacements(
        fixedImage, movingImage, tiles, float(minSnr), bound,
        weightedPosition=weightedPosition)
    result = {'ok': False, 'reason': '', 'n_measured': measured,
              'n_usable': len(vx), 'n_used': 0, 'spread_px': np.nan,
              'rms_px': np.nan, 'cx': None, 'cy': None, 'edf': np.nan}
    if len(vx) < minTiles:
        result['reason'] = ('only %d of %d tiles usable (min %d)'
                            % (len(vx), tiles * tiles, minTiles))
        return result
    height, width = fixedImage.shape
    x = vx + (width - 1) / 2.0
    y = vy + (height - 1) / 2.0
    design = frame_design(x, y, frameSize, intervals)
    penalty = frame_penalty(intervals)
    gamma = float(gamma)

    def fit(keep):
        cx, _, edfX = penalized_fit(design[keep], dx[keep], penalty,
                                    weight[keep], gamma)
        cy, _, edfY = penalized_fit(design[keep], dy[keep], penalty,
                                    weight[keep], gamma)
        residual = np.hypot(dx - design @ cx, dy - design @ cy)
        return cx, cy, edfX + edfY, residual

    keep = np.ones(len(vx), bool)
    for _ in range(2):
        _, _, _, residual = fit(keep)
        scale = 1.4826 * np.median(residual[keep]) + 1e-6
        good = residual < 3.0 * scale
        if good.sum() < minTiles:
            break
        keep = good
    cx, cy, edf, residual = fit(keep)
    rms = float(np.sqrt(np.sum(weight[keep] * residual[keep] ** 2)
                        / np.sum(weight[keep])))
    spread = kept_tile_spread(vx, vy, weight, keep)
    minSpread = minimum_spread(height, width, tiles)
    result.update(n_used=int(keep.sum()), spread_px=spread, rms_px=rms,
                  edf=edf)
    if spread < minSpread:
        result['reason'] = ('kept tiles spread %.0f px, below %.0f px: '
                            'field not determined' % (spread, minSpread))
        return result
    result.update(ok=True, cx=cx, cy=cy)
    return result


def measure_bspline_plane(fixedImage: np.ndarray, movingImage: np.ndarray,
                          frameY: float, frameX: float, passes: int,
                          tileFit, intervals: int, frameSize) -> dict:
    """The field of one plane pair, relative to the frame center.

    The moving plane is shifted by its frame shift and the field is fitted;
    then residual passes on the moving plane resampled by the field so far,
    whose fields add (first order in their size, which is sub-pixel).

    Args:
        fixedImage: the reference plane.
        movingImage: the moving plane, already at the reference plane's
            depth.
        frameY, frameX: its whole-frame shift onto fixedImage (the xy
            sample).
        passes: the residual passes.
        tileFit: (fixed, moving) -> fit dict, e.g. bspline_tile_fit with its
            settings bound.
        intervals: B-spline intervals per side.
        frameSize: (height, width).
    Returns:
        a dict: ok, reason, frame_shift_y / _x, edf, centroid_x / _y,
        _basis_mean (correlation_basis_mean of the shifted planes), the tile
        counts, spread_px, rms_px, gx_<k> / gy_<k> (the field's coefficients
        relative to the frame center, g = F - F(c)) and tile_shift_y / _x
        (the frame shift minus F(c)).
    """
    height, width = frameSize
    centerX, centerY = (width - 1) / 2.0, (height - 1) / 2.0
    count = coefficient_count(intervals)
    record = dict(ok=False, reason='', frame_shift_y=frameY,
                  frame_shift_x=frameX, edf=np.nan)
    # the moving plane shifted by its own frame shift
    shifted = shift_image(movingImage, frameY, frameX)
    record['centroid_x'], record['centroid_y'] = \
        correlation_centroid(fixedImage, shifted)
    # where the frame correlation measures: the mean of each basis function
    # over the frame, weighted by each pixel's contribution to the
    # correlation
    record['_basis_mean'] = correlation_basis_mean(fixedImage, shifted,
                                                   intervals)
    # field fit on the shifted plane: the content at reference p sits in the
    # moving plane at p + F(p) - s_w
    fit = tileFit(fixedImage, shifted)
    prefix = 'first pass: '
    if fit['ok']:
        cx, cy = fit['cx'].copy(), fit['cy'].copy()
        # residual passes on the plane resampled by the field so far; a
        # residual field R composes, to first order in its size, as
        # F <- F + R
        for _ in range(passes):
            prefix = 'residual pass: '
            residual = tileFit(
                fixedImage, resample_field(movingImage, cx, cy, frameX,
                                           frameY, intervals))
            fit = residual
            if not residual['ok']:
                break
            cx, cy = cx + residual['cx'], cy + residual['cy']
    record.update(n_measured=fit['n_measured'],
                  n_usable=fit['n_usable'], n_used=fit['n_used'],
                  spread_px=fit['spread_px'], rms_px=fit['rms_px'],
                  edf=fit['edf'])
    for axis in ('x', 'y'):
        for k in range(count):
            record['g%s_%d' % (axis, k)] = np.nan
    record.update(tile_shift_y=np.nan, tile_shift_x=np.nan)
    if not fit['ok']:
        record['reason'] = prefix + fit['reason']
        return record
    # g = F - F(c): the basis sums to 1, so subtracting a constant from
    # every coefficient subtracts it from the field
    fx, fy = frame_field(cx, cy, [centerX], [centerY], frameSize, intervals)
    for k in range(count):
        record['gx_%d' % k] = float(cx[k] - fx[0])
        record['gy_%d' % k] = float(cy[k] - fy[0])
    record.update(ok=True, tile_shift_x=frameX - float(fx[0]),
                  tile_shift_y=frameY - float(fy[0]))
    return record
