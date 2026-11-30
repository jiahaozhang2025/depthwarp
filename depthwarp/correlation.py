"""Fiducial filtering and the correlation measurements every step uses: the
normalized cross-correlation of two planes (depth search), the bounded peak
of their cross-correlation (xy shift), and the per-tile displacements with
their robust fit (round angle, affine and B-spline frame fits).

All correlations are plain cross-correlation rather than phase correlation.
Whitening the spectrum amplifies the high-frequency noise that dominates
deep, dim planes."""

import cv2
import numpy as np


# A kept tile set counts only if its tiles spread over the frame in both
# directions: the snr-weighted standard deviation of their positions, along
# the direction where it is smallest, must be at least this many tile sizes.
# Below it (every tile in one row, say) a linear part or a field is not
# determined by the tiles.
MIN_SPREAD_TILES = 0.5


def filter_fiducial(inputImage: np.ndarray, highPassSigma,
                    medianFilter: bool, edgeWidth: int,
                    zeroBelowPercentile) -> np.ndarray:
    """High-pass a fiducial frame and suppress everything that does not
    carry alignable texture.

    Args:
        inputImage: the raw frame.
        highPassSigma: the sigma of the Gaussian high-pass (None: none).
        medianFilter: whether to apply a 3x3 median first.
        edgeWidth: the width, in px, zeroed along the border.
        zeroBelowPercentile: every pixel below this percentile of the
            filtered frame is set to zero (None or 0: none).
    Returns:
        the filtered frame, float64.
    """
    image = np.asarray(inputImage)

    if medianFilter:
        image = cv2.medianBlur(image.astype(np.uint16), ksize=3)

    if highPassSigma is None:
        filtered = image.astype(np.float64)
    else:
        filterSize = int(2 * np.ceil(2 * highPassSigma) + 1)
        filtered = image.astype(np.float64) - cv2.GaussianBlur(
            image, (filterSize, filterSize), highPassSigma,
            borderType=cv2.BORDER_REPLICATE)

    if edgeWidth > 0:
        filtered[:edgeWidth] = 0
        filtered[-edgeWidth:] = 0
        filtered[:, :edgeWidth] = 0
        filtered[:, -edgeWidth:] = 0

    percentile = zeroBelowPercentile
    if percentile is not None and percentile > 0:
        filtered[filtered < np.percentile(filtered, percentile)] = 0

    return filtered


def zncc(first: np.ndarray, second: np.ndarray,
         minimumOverlap: int) -> float:
    """Normalized cross-correlation over the jointly non-zero pixels.

    Args:
        first, second: two images of the same shape.
        minimumOverlap: the number of jointly non-zero pixels needed.
    Returns:
        the correlation, NaN with fewer than minimumOverlap such pixels.
    """
    overlap = (first != 0) & (second != 0)
    if overlap.sum() < minimumOverlap:
        return np.nan
    a = first[overlap] - first[overlap].mean()
    b = second[overlap] - second[overlap].mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def parabolic_vertex(left: float, center: float, right: float) -> float:
    """Sub-sample offset of the vertex of the parabola through three
    equally spaced samples.

    Args:
        left, center, right: the samples.
    Returns:
        the offset from the center sample, clipped to [-1, 1].
    """
    denominator = left - 2 * center + right
    if abs(denominator) < 1e-12:
        return 0.0
    return float(np.clip(0.5 * (left - right) / denominator, -1, 1))


def bounded_correlation_peak(fixedImage: np.ndarray,
                             movingImage: np.ndarray,
                             centerY: float, centerX: float, bound: int,
                             zeroShift: bool = False, fixedFft=None):
    """Peak of the cross-correlation of two frames, searched only within
    bound pixels of (centerY, centerX).

    An unbounded search on a dense, self-similar bead field regularly locks
    onto a secondary maximum of the autocorrelation hundreds of pixels away.

    Args:
        fixedImage, movingImage: the two frames.
        centerY, centerX: the center of the search window.
        bound: the half-width of the search window, in px.
        zeroShift: also describe zero shift (see Returns).
        fixedFft: np.fft.rfft2(fixedImage), if the caller has it (it is the
            same for every channel compared with one reference plane).
    Returns:
        (dy, dx, snr, onEdge): (dy, dx) is the shift to apply to movingImage
        to bring it onto fixedImage, refined by a parabola when the peak is
        inside the window; onEdge says it is on the window's edge. With
        zeroShift, a fifth element (zeroBest, peakDistance): zeroBest is true
        when the correlation at zero shift is at least the window's best
        (whether zero shift lies in the window or not), peakDistance is the
        distance of the window's best pixel (before the sub-pixel step) from
        zero shift.
    """
    # Without fixedFft its transform is a temporary of the product, which
    # numpy multiplies into in place (temporary elision); that rounds
    # differently from the product into a new array that a fixedFft held by
    # the caller gives. Both are kept as they were in MERlin's
    # FiducialPolynomialWarp3D, so its results are reproduced bit for bit.
    if fixedFft is None:
        correlation = np.fft.irfft2(
            np.fft.rfft2(fixedImage) * np.conj(np.fft.rfft2(movingImage)),
            s=fixedImage.shape)
    else:
        correlation = np.fft.irfft2(
            fixedFft * np.conj(np.fft.rfft2(movingImage)),
            s=fixedImage.shape)
    height, width = correlation.shape

    rows = np.arange(int(np.floor(centerY)) - bound,
                     int(np.ceil(centerY)) + bound + 1)
    columns = np.arange(int(np.floor(centerX)) - bound,
                        int(np.ceil(centerX)) + bound + 1)
    window = correlation[np.mod(rows, height)[:, None],
                         np.mod(columns, width)[None, :]]

    i, j = np.unravel_index(np.argmax(window), window.shape)
    peakY, peakX = rows[i], columns[j]

    # Refine against the full surface so the parabola is not distorted by
    # the window edge, but only when the peak is interior to the window.
    subY = subX = 0.0
    if 0 < i < window.shape[0] - 1:
        subY = parabolic_vertex(
            correlation[(peakY - 1) % height, peakX % width],
            correlation[peakY % height, peakX % width],
            correlation[(peakY + 1) % height, peakX % width])
    if 0 < j < window.shape[1] - 1:
        subX = parabolic_vertex(
            correlation[peakY % height, (peakX - 1) % width],
            correlation[peakY % height, peakX % width],
            correlation[peakY % height, (peakX + 1) % width])

    snr = float((window.max() - correlation.mean())
                / (correlation.std() + 1e-12))
    onEdge = bool(i in (0, window.shape[0] - 1)
                  or j in (0, window.shape[1] - 1))
    if zeroShift:
        zeroBest = bool(correlation[0, 0] >= window[i, j])
        peakDistance = float(np.hypot(peakY, peakX))
        return (peakY + subY, peakX + subX, snr, onEdge,
                (zeroBest, peakDistance))
    return peakY + subY, peakX + subX, snr, onEdge


def correlation_centroid(fixedImage: np.ndarray, movingImage: np.ndarray):
    """Where a correlation of two aligned images measures its shift.

    The centroid of each pixel's contribution to the correlation, their
    product: where the shift varies across the image, this is where the
    correlation measures it. The product is signed: in bead-free pixels the
    two rounds' noise is independent, so its product averages to zero there
    (clipping it at zero would give those pixels a positive weight and pull
    the centroid toward the image center).

    Args:
        fixedImage, movingImage: the two aligned images.
    Returns:
        (x, y) in pixels of the image, clipped to the image; (NaN, NaN) if
        the products do not sum to a positive value.
    """
    product = (np.asarray(fixedImage, dtype=np.float64)
               * np.asarray(movingImage, dtype=np.float64))
    total = float(product.sum())
    if not total > 0:
        return np.nan, np.nan
    height, width = product.shape
    x = float(product.sum(axis=0) @ np.arange(width)) / total
    y = float(product.sum(axis=1) @ np.arange(height)) / total
    return (float(np.clip(x, 0, width - 1)),
            float(np.clip(y, 0, height - 1)))


def tile_displacements(fixedImage: np.ndarray, movingImage: np.ndarray,
                       tiles: int, minSnr: float, bound: int,
                       weightedPosition: bool = False):
    """Displacements of the tiles of movingImage against fixedImage, for the
    round angle and the affine and B-spline frame fits.

    Each tile pair is correlated with its peak searched within bound px of
    zero (bounded_correlation_peak). A tile is dropped if either side is
    empty, if its peak lies on the edge of the search window or if its snr
    is below minSnr.

    Args:
        fixedImage, movingImage: the two planes.
        tiles: tiles per side.
        minSnr: the snr a tile needs.
        bound: the half-width of each tile's search window, in px.
        weightedPosition: a tile's position is the centroid of each pixel's
            contribution to its correlation (correlation_centroid) instead
            of its center. A tile only partly covered by beads measures the
            displacement where its beads are, not at its center; the two
            differ wherever the displacement varies across the frame.
    Returns:
        (vx, vy, dx, dy, weight, measured), one entry per usable tile:
        (vx, vy) its position relative to the frame center, (dx, dy) its
        displacement (the content at reference position p sits in
        movingImage at p + d, i.e. minus the measured shift), weight its
        snr; measured is the number of tile pairs with both sides
        non-empty.
    """
    height, width = fixedImage.shape
    cy, cx = (height - 1) / 2.0, (width - 1) / 2.0
    rows = np.linspace(0, height, tiles + 1).astype(int)
    cols = np.linspace(0, width, tiles + 1).astype(int)
    vx, vy, dx, dy, weight = [], [], [], [], []
    measured = 0
    for i in range(tiles):
        for j in range(tiles):
            f = fixedImage[rows[i]:rows[i + 1], cols[j]:cols[j + 1]]
            m = movingImage[rows[i]:rows[i + 1], cols[j]:cols[j + 1]]
            if not f.any() or not m.any():
                continue
            measured += 1
            sy, sx, snr, onEdge = bounded_correlation_peak(
                f, m, 0.0, 0.0, bound)
            if onEdge or not np.isfinite(snr) or snr < minSnr:
                continue
            px = 0.5 * (cols[j] + cols[j + 1] - 1)
            py = 0.5 * (rows[i] + rows[i + 1] - 1)
            if weightedPosition:
                wx, wy = correlation_centroid(f, m)
                if np.isfinite(wx):
                    px, py = cols[j] + wx, rows[i] + wy
            vx.append(px - cx)
            vy.append(py - cy)
            dx.append(-sx)          # displacement = minus the shift
            dy.append(-sy)
            weight.append(snr)
    return (np.asarray(vx), np.asarray(vy), np.asarray(dx),
            np.asarray(dy), np.asarray(weight), measured)


def robust_tile_lstsq(design: np.ndarray, target: np.ndarray,
                      weight: np.ndarray, minTiles: int):
    """Weighted least squares of tile displacements with robust trimming.

    Tiles whose residual (the length of the tile's residual vector) is more
    than 3 robust sd (1.4826 x the median residual) are dropped and the fit
    repeated, twice at most, never keeping fewer than minTiles tiles.

    Args:
        design: 2k rows, the k tiles' x rows then their y rows.
        target: (dx..., dy...).
        weight: the tiles' snr.
        minTiles: the fewest tiles the trimming may keep.
    Returns:
        (solution, keep, rms, solve): the fit, the kept tiles, the
        snr-weighted rms residual of the kept tiles, and solve(matrix, keep),
        which fits another design to the same tiles.
    """
    k = len(weight)
    rootWeight = np.sqrt(np.r_[weight, weight])

    def solve(matrix, keep):
        rowsKept = np.r_[keep, keep]
        solution, *_ = np.linalg.lstsq(
            matrix[rowsKept] * rootWeight[rowsKept, None],
            target[rowsKept] * rootWeight[rowsKept], rcond=None)
        residual = target - matrix @ solution
        return solution, np.hypot(residual[:k], residual[k:])

    keep = np.ones(k, bool)
    for _ in range(2):
        _, tileResidual = solve(design, keep)
        scale = 1.4826 * np.median(tileResidual) + 1e-6
        good = tileResidual < 3.0 * scale
        if good.sum() < minTiles:
            break
        keep = good
    solution, tileResidual = solve(design, keep)
    rms = float(np.sqrt(np.sum(weight[keep] * tileResidual[keep] ** 2)
                        / np.sum(weight[keep])))
    return solution, keep, rms, solve


def kept_tile_spread(vx: np.ndarray, vy: np.ndarray, weight: np.ndarray,
                     keep: np.ndarray) -> float:
    """How far the kept tiles spread over the frame (see MIN_SPREAD_TILES).

    Args:
        vx, vy, weight: the tiles' positions and snr, as from
            tile_displacements.
        keep: the kept tiles.
    Returns:
        the snr-weighted standard deviation of the kept tiles' positions
        along the direction where it is smallest, in px.
    """
    w = weight[keep] / np.sum(weight[keep])
    px, py = vx[keep], vy[keep]
    px, py = px - np.sum(w * px), py - np.sum(w * py)
    covariance = np.array([[np.sum(w * px * px), np.sum(w * px * py)],
                           [np.sum(w * px * py), np.sum(w * py * py)]])
    return float(np.sqrt(max(np.linalg.eigvalsh(covariance)[0], 0.0)))


def minimum_spread(height: int, width: int, tiles: int) -> float:
    """The spread kept tiles need, in px: MIN_SPREAD_TILES tile sizes.

    Args:
        height, width: the frame's size.
        tiles: tiles per side.
    """
    return MIN_SPREAD_TILES * min(height, width) / tiles
