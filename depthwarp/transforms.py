"""The registration of one plane as an image transform: FieldTransform for a
frame field, and row_transform, which builds the transform of one row of a
transformation table (translation, round angle, linear part or field)."""

import numpy as np
from skimage import transform

from depthwarp.splines import bspline_basis


class FieldTransform:

    """The output->input map of a transformation-table row with a frame
    field:

        input = p + g(p) + t

    t = (xshift, yshift), the table's translation, and g a smooth field over
    the frame, a uniform cubic tensor B-spline with intervals intervals per
    side on [0, width - 1] x [0, height - 1]; coefficient k of each component
    belongs to basis function (iy, ix) = divmod(k, intervals + 3).

    Callable like a skimage transform (coords (n, 2) as (x, y) in, input
    coordinates out), so transform.warp() and point mapping work. There is no
    3x3 matrix: a consumer that reads .params fails loudly rather than
    silently dropping g. Resample through coordinate_map(); a crop that has
    to cover the field reads border_displacement().
    """

    def __init__(self, xshift: float, yshift: float, coefficientsX,
                 coefficientsY, intervals: int, width: int, height: int):
        """
        Args:
            xshift, yshift: the translation t.
            coefficientsX, coefficientsY: the (intervals + 3) ** 2
                coefficients of each component of g.
            intervals: B-spline intervals per side.
            width, height: the frame's size.
        """
        self.translation = np.array([float(xshift), float(yshift)])
        self.intervals = int(intervals)
        self.width, self.height = int(width), int(height)
        count = self.intervals + 3
        self.coefficientsX = np.asarray(coefficientsX, dtype=float) \
            .reshape(count, count)
        self.coefficientsY = np.asarray(coefficientsY, dtype=float) \
            .reshape(count, count)
        if not (np.all(np.isfinite(self.coefficientsX))
                and np.all(np.isfinite(self.coefficientsY))
                and np.all(np.isfinite(self.translation))):
            raise ValueError('transformation row with a non-finite frame '
                             'B-spline or translation')

    def _basis_x(self, x):
        return bspline_basis(x, 0.0, self.width - 1.0, self.intervals)

    def _basis_y(self, y):
        return bspline_basis(y, 0.0, self.height - 1.0, self.intervals)

    def field(self, x, y):
        """g at points (x, y).

        Args:
            x, y: the points' coordinates.
        Returns:
            (gx, gy), arrays.
        """
        bx, by = self._basis_x(x), self._basis_y(y)
        return (np.einsum('ni,ij,nj->n', by, self.coefficientsX, bx),
                np.einsum('ni,ij,nj->n', by, self.coefficientsY, bx))

    def __call__(self, coords):
        coords = np.atleast_2d(np.asarray(coords, dtype=float))
        gx, gy = self.field(coords[:, 0], coords[:, 1])
        return coords + np.column_stack([gx, gy]) + self.translation

    def inverse(self, coords):
        raise NotImplementedError('FieldTransform has no closed-form inverse')

    def coordinate_map(self, shape) -> np.ndarray:
        """The input coordinates of every output pixel.

        Args:
            shape: the image's (rows, cols).
        Returns:
            a (2, rows, cols) array of input (row, col), for
            transform.warp(image, map).
        """
        rows, cols = int(shape[0]), int(shape[1])
        bx = self._basis_x(np.arange(cols))
        by = self._basis_y(np.arange(rows))
        gx = by @ self.coefficientsX @ bx.T
        gy = by @ self.coefficientsY @ bx.T
        rowGrid, colGrid = np.mgrid[0:rows, 0:cols].astype(np.float64)
        return np.stack([rowGrid + gy + self.translation[1],
                         colGrid + gx + self.translation[0]])

    def border_displacement(self, step: int = 8):
        """input - output along the frame border: what a crop of the
        registered frame must cover.

        Args:
            step: the spacing of the border points, in px (the corners are
                always included).
        Returns:
            (dx, dy), arrays.
        """
        xs = np.unique(np.r_[np.arange(0, self.width, step), self.width - 1])
        ys = np.unique(np.r_[np.arange(0, self.height, step),
                             self.height - 1])
        x = np.r_[xs, xs, np.zeros(len(ys)), np.full(len(ys), self.width - 1)]
        y = np.r_[np.zeros(len(xs)), np.full(len(xs), self.height - 1), ys, ys]
        gx, gy = self.field(x, y)
        return gx + self.translation[0], gy + self.translation[1]


def row_transform(row):
    """The output->input map of one transformation-table row.

    input = c + R(theta) (p - c) + t, t = (xshift, yshift); a table without
    rotation columns, or with theta 0, gives exactly the plain translation
    of a table without rotation. With a linear part the row also holds L
    (affine_xx, affine_xy, affine_yx, affine_yy, acting on (x, y)) and its
    center, and input = c + R(theta) L (p - c) + t: L is applied in the
    measurement frame (planes turned back by theta), then the round angle,
    as the measurement composed them. A row whose L is exactly the identity
    gives exactly the transform of a row without it.

    Args:
        row: a transformation-table row (a dict or a pandas row).
    Returns:
        a FieldTransform for a row with a frame field (bspline_intervals),
        else a skimage SimilarityTransform or AffineTransform.
    """
    theta = float(row['rotation_radians']) \
        if 'rotation_radians' in row else 0.0
    if 'bspline_intervals' in row:
        intervals = int(row['bspline_intervals'])
        count = (intervals + 3) ** 2
        return FieldTransform(
            float(row['xshift']), float(row['yshift']),
            [float(row['bspline_x_%d' % k]) for k in range(count)],
            [float(row['bspline_y_%d' % k]) for k in range(count)],
            intervals, int(row['bspline_width']),
            int(row['bspline_height']))
    if 'affine_xx' in row:
        linear = np.array([
            [float(row['affine_xx']), float(row['affine_xy'])],
            [float(row['affine_yx']), float(row['affine_yy'])]])
        if not np.all(np.isfinite(linear)):
            raise ValueError('transformation row with a non-finite '
                             'linear part: %s' % linear.tolist())
        if not np.array_equal(linear, np.eye(2)):
            if not np.isfinite(theta):
                theta = 0.0
            c, s = np.cos(theta), np.sin(theta)
            matrix = np.array([[c, -s], [s, c]]) @ linear
            center = np.array([float(row['affine_center_x']),
                               float(row['affine_center_y'])])
            offset = center - matrix @ center + np.array(
                [float(row['xshift']), float(row['yshift'])])
            return transform.AffineTransform(matrix=np.array([
                [matrix[0, 0], matrix[0, 1], offset[0]],
                [matrix[1, 0], matrix[1, 1], offset[1]],
                [0.0, 0.0, 1.0]]))
    if not np.isfinite(theta) or theta == 0.0:
        return transform.SimilarityTransform(
            translation=[row['xshift'], row['yshift']])
    cx = float(row['rotation_center_x'])
    cy = float(row['rotation_center_y'])
    c, s = np.cos(theta), np.sin(theta)
    return transform.AffineTransform(matrix=np.array([
        [c, -s, cx - c * cx + s * cy + float(row['xshift'])],
        [s, c, cy - s * cx - c * cy + float(row['yshift'])],
        [0.0, 0.0, 1.0]]))
