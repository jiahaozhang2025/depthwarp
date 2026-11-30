"""A linear part between two planes (stretch, shear and a small turn about
the frame center), measured on one pair of 2D planes.

The planes are cut into tiles, each tile pair is correlated, and a
translation and a linear part are fitted to the tile displacements
(affine_tile_fit). measure_affine_plane adds the moving plane's frame shift
and residual passes. It works on any pair of planes; affinedepth fits the
samples of a bead stack as curves in depth."""

import numpy as np

from depthwarp.correlation import (correlation_centroid, kept_tile_spread,
                                   minimum_spread, robust_tile_lstsq,
                                   tile_displacements)
from depthwarp.resample import resample_affine, shift_image


# Elements of the linear part, L = [[xx, xy], [yx, yy]], acting on (x, y).
ELEMENTS = ('xx', 'xy', 'yx', 'yy')
ELEMENT_INDEX = ((0, 0), (0, 1), (1, 0), (1, 1))


def affine_tile_fit(fixedImage: np.ndarray, movingImage: np.ndarray,
                    tiles: int, minSnr: float, minTiles: int, bound: int,
                    weightedPosition: bool = True) -> dict:
    """Translation and linear part fitted to the tile displacements of
    movingImage against fixedImage.

    d(v) = t + D v, v the tile position relative to the frame center, so
    the content at reference p sits in movingImage at c + (I + D)(p - c) + t.
    The tiles are correlation.tile_displacements', the snr-weighted robust
    fit correlation.robust_tile_lstsq.

    Args:
        fixedImage, movingImage: the two planes.
        tiles: tiles per side.
        minSnr: the snr a tile needs.
        minTiles: the fewest tiles the fit may keep (at least 3).
        bound: the half-width of each tile's search window, in px.
        weightedPosition: a tile's position is where its beads are, not its
            center.
    Returns:
        a dict: ok, reason, n_measured, n_usable, n_used, spread_px (see
        correlation.MIN_SPREAD_TILES), rms_px (snr-weighted rms tile
        residual), D (2x2, acting on (x, y)) and tx, ty.
    """
    tiles = int(tiles)
    minTiles = int(minTiles)
    vx, vy, dx, dy, weight, measured = tile_displacements(
        fixedImage, movingImage, tiles, float(minSnr), bound,
        weightedPosition=weightedPosition)
    result = {'ok': False, 'reason': '', 'n_measured': measured,
              'n_usable': len(vx), 'n_used': 0, 'spread_px': np.nan,
              'rms_px': np.nan, 'D': None, 'tx': np.nan, 'ty': np.nan}
    # six unknowns: fewer tiles than that cannot be fitted at all
    if len(vx) < max(minTiles, 3):
        result['reason'] = ('only %d of %d tiles usable (min %d)'
                            % (len(vx), tiles * tiles, minTiles))
        return result
    k = len(vx)
    # dx = tx + Dxx vx + Dxy vy; dy = ty + Dyx vx + Dyy vy
    design = np.zeros((2 * k, 6))
    design[:k, 0] = 1.0
    design[k:, 1] = 1.0
    design[:k, 2] = vx
    design[:k, 3] = vy
    design[k:, 4] = vx
    design[k:, 5] = vy
    solution, keep, rms, _ = robust_tile_lstsq(
        design, np.r_[dx, dy], weight, max(minTiles, 3))
    spread = kept_tile_spread(vx, vy, weight, keep)
    height, width = fixedImage.shape
    minSpread = minimum_spread(height, width, tiles)
    result.update(n_used=int(keep.sum()), spread_px=spread, rms_px=rms)
    if spread < minSpread:
        result['reason'] = ('kept tiles spread %.0f px, below %.0f px: '
                            'linear part not determined'
                            % (spread, minSpread))
        return result
    result.update(ok=True, tx=float(solution[0]), ty=float(solution[1]),
                  D=np.array([[solution[2], solution[3]],
                              [solution[4], solution[5]]]))
    return result


def measure_affine_plane(fixedImage: np.ndarray, movingImage: np.ndarray,
                         frameY: float, frameX: float, passes: int,
                         tileFit) -> dict:
    """The linear part of one plane pair.

    The moving plane is shifted by its frame shift and the tiles are fitted;
    then residual passes on the moving plane resampled by the fit so far are
    composed in (a single fit of sub-pixel tile displacements reads a few
    percent short).

    Args:
        fixedImage: the reference plane.
        movingImage: the moving plane, already at the reference plane's
            depth.
        frameY, frameX: its whole-frame shift onto fixedImage (the xy
            sample).
        passes: the residual passes.
        tileFit: (fixed, moving) -> fit dict, e.g. affine_tile_fit with its
            settings bound.
    Returns:
        a dict: ok, reason, frame_shift_y / _x, centroid_x / _y (where the
        frame's correlation measures: the centroid of each pixel's
        contribution to it), the tile counts, spread_px, rms_px, d<element>
        (the elements of D = L - I), first_d<element> (before the residual
        passes) and tile_shift_y / _x (the fit's own shift of the frame
        center, in the sense of the xy sample).
    """
    record = dict(ok=False, reason='', frame_shift_y=frameY,
                  frame_shift_x=frameX)
    # the moving plane shifted by its own frame shift
    shifted = shift_image(movingImage, frameY, frameX)
    record['centroid_x'], record['centroid_y'] = \
        correlation_centroid(fixedImage, shifted)
    fit = tileFit(fixedImage, shifted)
    prefix = 'first pass: '
    first = fit
    if fit['ok']:
        # content at reference p sits in the moving plane at
        # c + (I + D)(p - c) + t - s_w: center shift s = s_w - t
        linear = np.eye(2) + fit['D']
        shift = np.array([frameX - fit['tx'], frameY - fit['ty']])
        # residual passes on the plane resampled by the fit so far; the
        # residual (D_r, t_r) composes as L <- L (I + D_r), s <- s - L t_r
        for _ in range(passes):
            prefix = 'residual pass: '
            residual = tileFit(
                fixedImage, resample_affine(
                    movingImage, linear, shift[0], shift[1]))
            fit = residual
            if not residual['ok']:
                break
            shift = shift - linear @ np.array(
                [residual['tx'], residual['ty']])
            linear = linear @ (np.eye(2) + residual['D'])
    record.update(n_measured=fit['n_measured'],
                  n_usable=fit['n_usable'], n_used=fit['n_used'],
                  spread_px=fit['spread_px'], rms_px=fit['rms_px'])
    for name in ELEMENTS:
        record['d' + name] = np.nan
        record['first_d' + name] = np.nan
    record.update(tile_shift_y=np.nan, tile_shift_x=np.nan)
    if first['ok']:
        for (i, j), name in zip(ELEMENT_INDEX, ELEMENTS):
            record['first_d' + name] = float(first['D'][i, j])
    if not fit['ok']:
        record['reason'] = prefix + fit['reason']
        return record
    deformation = linear - np.eye(2)
    for (i, j), name in zip(ELEMENT_INDEX, ELEMENTS):
        record['d' + name] = float(deformation[i, j])
    record.update(ok=True, tile_shift_x=float(shift[0]),
                  tile_shift_y=float(shift[1]))
    return record
