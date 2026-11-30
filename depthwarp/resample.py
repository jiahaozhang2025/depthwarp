"""Resampling of one plane by a shift, a turn, a rigid transform or a linear
part about the frame center, and turning a measured shift between frames.
The frame field's resampling is bspline.resample_field."""

import cv2
import numpy as np


def shift_image(image: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Translate an image.

    Args:
        image: the image.
        dy, dx: the shift, in px.
    Returns:
        the shifted image, float32, filled with zeros.
    """
    return cv2.warpAffine(
        np.ascontiguousarray(image, dtype=np.float32),
        np.float32([[1, 0, dx], [0, 1, dy]]),
        (image.shape[1], image.shape[0]),
        flags=cv2.INTER_LINEAR, borderValue=0)


def rotate_about_center(image: np.ndarray, theta: float) -> np.ndarray:
    """A moving plane put back into the reference orientation:
    out(q) = image(c + R(theta) (q - c)), c the frame center.

    Args:
        image: the plane.
        theta: the angle, in radians.
    Returns:
        the turned plane, float32, filled with zeros.
    """
    height, width = image.shape
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    c, s = np.cos(theta), np.sin(theta)
    matrix = np.float32([[c, -s, cx - c * cx + s * cy],
                         [s, c, cy - s * cx - c * cy]])
    return cv2.warpAffine(
        np.ascontiguousarray(image, dtype=np.float32), matrix,
        (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderValue=0)


def rotate_vector(vector, theta: float):
    """R(theta) applied to an (x, y) pair (or to coefficient arrays).

    Args:
        vector: (x, y).
        theta: the angle, in radians.
    Returns:
        the turned (x, y).
    """
    x, y = vector
    c, s = np.cos(theta), np.sin(theta)
    return c * x - s * y, s * x + c * y


def to_moving_frame(shiftY: float, shiftX: float, angle: float):
    """A shift measured on planes turned back by angle, re-expressed in the
    moving frame: s = R(angle) s'.

    Args:
        shiftY, shiftX: the shift measured on the turned-back planes.
        angle: the angle they were turned back by, in radians.
    Returns:
        (shiftY, shiftX) in the moving frame; unchanged when angle is 0.
    """
    if angle == 0.0:
        return shiftY, shiftX
    x, y = rotate_vector((shiftX, shiftY), angle)
    return float(y), float(x)


def resample_rigid(image: np.ndarray, theta: float, tx: float,
                   ty: float) -> np.ndarray:
    """A moving plane put into the reference frame by a rigid transform:
    out(p) = image(c + R(theta) (p - c) + t), c the frame center.

    Args:
        image: the plane.
        theta: the angle, in radians.
        tx, ty: the translation t, in px.
    Returns:
        the resampled plane, float32, filled with zeros.
    """
    height, width = image.shape
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    c, s = np.cos(theta), np.sin(theta)
    matrix = np.float32([[c, -s, cx - c * cx + s * cy + tx],
                         [s, c, cy - s * cx - c * cy + ty]])
    return cv2.warpAffine(
        np.ascontiguousarray(image, dtype=np.float32), matrix,
        (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderValue=0)


def resample_affine(image: np.ndarray, linear: np.ndarray,
                    shiftX: float, shiftY: float) -> np.ndarray:
    """A moving plane put onto the reference by a linear part about the
    center and a center shift: out(q) = image(c + linear (q - c) - s).

    Args:
        image: the plane.
        linear: the 2x2 linear part, acting on (x, y).
        shiftX, shiftY: the center shift s, in the sense of
            correlation.bounded_correlation_peak (the shift applied to the
            moving plane).
    Returns:
        the resampled plane, float32, filled with zeros.
    """
    height, width = image.shape
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    (a, b), (c, d) = linear
    matrix = np.array([[a, b, cx - a * cx - b * cy - shiftX],
                       [c, d, cy - c * cx - d * cy - shiftY]],
                      dtype=np.float64)
    return cv2.warpAffine(
        np.ascontiguousarray(image, dtype=np.float32), matrix,
        (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderValue=0)
