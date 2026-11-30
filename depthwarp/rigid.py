"""The rigid xy offset of a moving stack: from the 2D fiducial frame, refined
or overruled by a walk into the bead stack.

The search is bounded about zero. An unbounded peak search on a dense
self-similar bead field regularly locks onto a secondary maximum of the
autocorrelation, hundreds of px from the true offset; bounding alone
recovers some of these and turns the others into an honest zero."""

import numpy as np

from depthwarp.correlation import bounded_correlation_peak


# A peak this close to zero shift, in px, can be the camera's fixed pattern,
# which two frames from the same camera share (walk confirmation).
ZERO_LOCK_PX = 1.0


def confirm_first_walk_plane(planePair, plane: int, y: float, x: float,
                             record: dict, answer2D, planeSearch: int,
                             planeCount, searchBound: int, walkBound,
                             snrRatio: float) -> bool:
    """Does a wide search on the next walk plane confirm the first walk
    plane's answer?

    It confirms only if its peak (searched within searchBound of zero) lands
    within walkBound of (y, x), has snr above snrRatio x the 2D snr (the
    test the first plane itself had to pass), and is not a zero-shift lock
    (within ZERO_LOCK_PX of zero while the 2D answer is more than walkBound
    from zero).

    Args:
        planePair: plane -> (reference plane, moving plane).
        plane: the plane to search.
        y, x: the first walk plane's answer.
        record: the walk's record; the confirming peak is added to it
            (confirm_plane, y_confirm, x_confirm, snr_confirm) when searched.
        answer2D: (dy, dx, snr) of the 2D frame.
        planeSearch: the walk's planes (planes below it).
        planeCount: the planes both stacks have, or a function returning it.
        searchBound, walkBound, snrRatio: as in rigid_offset.
    Returns:
        whether it confirms; false without a search when plane is outside
        the walk or the stacks have no such plane.
    """
    if plane >= int(planeSearch):
        return False
    if callable(planeCount):
        planeCount = planeCount()
    if plane >= planeCount:
        return False
    try:
        f, m = planePair(plane)
    except Exception:
        return False
    py, px, psnr, _ = bounded_correlation_peak(f, m, 0.0, 0.0, searchBound)
    record.update(confirm_plane=int(plane), y_confirm=py, x_confirm=px,
                  snr_confirm=psnr)
    dy, dx, snr2D = answer2D
    zeroLock = bool(np.hypot(py, px) <= ZERO_LOCK_PX
                    and np.hypot(dy, dx) > walkBound)
    return bool(np.hypot(py - y, px - x) <= walkBound
                and psnr > float(snrRatio) * snr2D
                and not zeroLock)


def rigid_offset(fixed2D: np.ndarray, moving2D: np.ndarray, planePair,
                 planeCount, searchBound: int, walk: bool, planeSearch: int,
                 planeStep: int, snrRatio: float, walkBound,
                 confirm: bool, recordKeys=None):
    """The rigid offset of one moving stack.

    The 2D answer is the correlation peak of the 2D fiducial frames,
    searched within searchBound of zero. With walk, the walk then goes into
    the bead stacks from plane 0, every planeStep'th plane below
    planeSearch. The first plane searches wide about zero, not about the 2D
    answer, so that it can overrule a bad 2D answer; every later plane
    searches within walkBound of the running best, because consecutive
    planes must agree (without that cap each step could move a full
    searchBound and the walk drifts). A plane replaces the running best
    while its snr is more than snrRatio x the running best's; a plane that
    cannot be read ends the walk. With confirm, a first-plane answer more
    than walkBound from the 2D answer must be confirmed by the next walk
    plane (confirm_first_walk_plane); otherwise it is a ghost peak and the
    2D answer is kept.

    Args:
        fixed2D, moving2D: the filtered 2D fiducial frames (the moving one
            turned back by a round angle, if any).
        planePair: plane -> (reference plane, moving plane).
        planeCount: the planes both stacks have, or a function returning it.
        searchBound: the half-width of the 2D and first-plane searches, px.
        walk: whether to walk into the bead stacks.
        planeSearch, planeStep: the walk's planes.
        snrRatio: how much better a plane must be to replace the running
            best.
        walkBound: the half-width of the later planes' searches, px.
        confirm: whether a far first-plane answer must be confirmed.
        recordKeys: entries (e.g. fov and data channel) the record starts
            with.
    Returns:
        (best, snr2D, record): best = (y, x, snr, plane), plane -1 for the
        2D answer; snr2D the 2D answer's snr; record the branch taken
        ('off' no walk planes, '2d', 'agree', 'confirmed', 'rejected';
        'frame' without walk) and the peaks behind it.
    """
    search = int(planeSearch) if walk else 0
    step = max(1, int(planeStep))
    ratio = float(snrRatio)
    dy, dx, snr, _ = bounded_correlation_peak(
        fixed2D, moving2D, 0.0, 0.0, searchBound)
    best = (dy, dx, snr, -1)
    record = dict(recordKeys or {})
    record.update({'branch': ('2d' if search else 'off') if walk
                   else 'frame',
                   'y_2d': dy, 'x_2d': dx, 'snr_2d': snr,
                   'y_first': np.nan, 'x_first': np.nan,
                   'snr_first': np.nan, 'confirm_plane': -1,
                   'y_confirm': np.nan, 'x_confirm': np.nan,
                   'snr_confirm': np.nan})
    plane = 0
    first = True
    while search and plane < search:
        try:
            f, m = planePair(plane)
        except Exception:
            break
        if first:
            cy, cx, csnr, _ = bounded_correlation_peak(
                f, m, 0.0, 0.0, searchBound)
            if confirm:
                record.update(y_first=cy, x_first=cx, snr_first=csnr)
                if csnr > ratio * best[2]:
                    if np.hypot(cy - dy, cx - dx) <= walkBound:
                        record['branch'] = 'agree'
                    elif confirm_first_walk_plane(
                            planePair, plane + step, cy, cx, record,
                            (dy, dx, snr), planeSearch, planeCount,
                            searchBound, walkBound, snrRatio):
                        record['branch'] = 'confirmed'
                    else:
                        # a ghost: keep the 2D answer, stop walking
                        record['branch'] = 'rejected'
                        break
        else:
            cy, cx, csnr, _ = bounded_correlation_peak(
                f, m, best[0], best[1], walkBound)
        if csnr <= ratio * best[2]:
            break            # no longer clearly better: stop walking
        best = (cy, cx, csnr, plane)
        first = False
        plane += step
    if confirm:
        record.update(plane=best[3], rigid_y=float(best[0]),
                      rigid_x=float(best[1]), snr=best[2])
    return best, snr, record
