"""Draws docs/depthwarp-schematic.png (and -dark.png).

Two rounds of a bead stack seen from the side, drifting more with depth; one
plane seen from above, where round 2 is shifted, stretched and bent (a
smooth B-spline field); each quantity measured plane by plane and fitted as
a curve in depth (one sample trimmed, one curve held where the beads give
out); the stack registered.

usage: python docs/schematic.py [outdir]"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from scipy.interpolate import CubicSpline

LIGHT = dict(paper='white', ink='#222222', frame='#555555', faint='#dcdcdc',
             grey='#9a9a9a', reference='#0072B2', moving='#E69F00')
DARK = dict(paper='#0d1117', ink='#e6e6e6', frame='#b0b0b0', faint='#30363d',
            grey='#7d8590', reference='#56B4E9', moving='#E69F00')

TOP, HEIGHT = 5.2, 3.9                       # stacks: depth 0 at TOP
PLANES = np.linspace(0.08, 0.92, 7)          # sampled planes (depth 0..1)
FOCUS = 3                                    # the plane shown from above


def y_of(depth):
    return TOP - HEIGHT * np.asarray(depth)


def drift(depth):
    """Round 2's xy shift at a depth: grows with depth (fraction of width)."""
    return 0.05 + 0.22 * np.asarray(depth) ** 2


def field(u, v):
    """Round 2's displacement across the focus plane (u, v in 0..1, v down):
    a shift, a stretch and a smooth bend."""
    fx = 0.12 + 0.16 * (u - 0.5) + 0.08 * np.sin(np.pi * v)
    fy = -0.02 + 0.08 * (v - 0.5) + 0.05 * np.sin(np.pi * u)
    return fx, -fy


def spaced(rng, n, w, h, minDist, margin=(0.12, 0.07)):
    pts = []
    while len(pts) < n:
        p = np.array([rng.uniform(margin[0], 1 - margin[0]),
                      rng.uniform(margin[1], 1 - margin[1])])
        if all(np.hypot((p[0] - q[0]) * w, (p[1] - q[1]) * h) > minDist
               for q in pts):
            pts.append(p)
    return np.array(pts)


def draw(c, path):
    fig = plt.figure(figsize=(13.2, 6.0), dpi=100)
    fig.patch.set_facecolor(c['paper'])
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 6.0)
    ax.set_aspect('equal')
    ax.axis('off')
    rng = np.random.default_rng(11)

    def frame(x0, y0, w, h):
        ax.add_patch(FancyBboxPatch(
            (x0, y0), w, h, boxstyle='round,pad=0,rounding_size=0.08',
            fill=False, lw=2.0, ec=c['frame'], zorder=2))

    def arrow(xa, xb, y):
        ax.add_patch(FancyArrowPatch(
            (xa, y), (xb, y), arrowstyle='-|>,head_width=0.3,head_length=0.5',
            lw=2.4, color=c['grey'], mutation_scale=20))

    def axis_arrow(p0, p1, lw=1.6):
        ax.annotate('', xy=p1, xytext=p0, arrowprops=dict(
            arrowstyle='-|>,head_width=0.15,head_length=0.3', lw=lw,
            color=c['frame'], shrinkA=0, shrinkB=0))

    def bead(x, y, dx=0.0, dy=0.0, s=(85, 220), lw=2.1):
        ax.scatter(x, y, s=s[0], color=c['reference'], zorder=3,
                   edgecolors='none')
        ax.scatter(x + dx, y + dy, s=s[1], facecolors='none',
                   edgecolors=c['moving'], linewidths=lw, zorder=4)

    # ---- side view of the stack, drift growing with depth --------------
    w1 = 1.75
    beads = spaced(rng, 10, w1, HEIGHT, 0.6)

    def side(x0, registered):
        for i, d in enumerate(PLANES):
            s = 0 if registered else drift(d) * w1
            focus = (i == FOCUS) and not registered
            ax.plot([x0 + 0.05, x0 + w1 + s - 0.05], [y_of(d)] * 2,
                    lw=1.8 if focus else 1.0,
                    color=c['frame'] if focus else c['faint'], zorder=1)
        frame(x0, y_of(1), w1, HEIGHT)
        if not registered:
            d = np.linspace(0, 1, 60)
            left = x0 + drift(d) * w1
            dashed = dict(ls=(0, (4, 3)), lw=1.9, color=c['moving'], zorder=2)
            ax.plot(left, y_of(d), **dashed)
            ax.plot(left + w1, y_of(d), **dashed)
        for bx, d in beads:
            bead(x0 + bx * w1, y_of(d),
                 0.0 if registered else drift(d) * w1)

    x1 = 0.45
    side(x1, registered=False)

    # ---- the focus plane from above: shift, stretch and bend -----------
    s2 = 2.2
    x2, yc = 3.05, y_of(PLANES[FOCUS])
    y2 = yc - s2 / 2
    # guide lines from the focus plane to its top view
    xr = x1 + w1 + drift(PLANES[FOCUS]) * w1
    for yy in (y2 + s2, y2):
        ax.plot([xr + 0.05, x2 - 0.08], [yc, yy], lw=1.0, color=c['grey'],
                ls=(0, (2, 2)), zorder=1)
    frame(x2, y2, s2, s2)
    g = np.linspace(0, 1, 5)
    t = np.linspace(0, 1, 40)
    for gg in g[1:-1]:                     # reference grid
        ax.plot(x2 + gg * s2 + 0 * t, y2 + t * s2, lw=0.9, color=c['faint'],
                zorder=1)
        ax.plot(x2 + t * s2, y2 + gg * s2 + 0 * t, lw=0.9, color=c['faint'],
                zorder=1)

    def warped(u, v):
        fx, fy = field(u, v)
        return x2 + u * s2 + fx * s2 * 0.5, y2 + (1 - v) * s2 + fy * s2 * 0.5

    for gg in g:                           # round 2's grid, bent
        edge = gg in (0, 1)
        style = dict(lw=1.9 if edge else 1.0, color=c['moving'],
                     alpha=1.0 if edge else 0.55, zorder=2,
                     ls=(0, (4, 3)) if edge else '-')
        ax.plot(*warped(gg + 0 * t, t), **style)
        ax.plot(*warped(t, gg + 0 * t), **style)
    topBeads = spaced(rng, 8, s2, s2, 0.55, margin=(0.12, 0.12))
    for u, v in topBeads:
        px, py = x2 + u * s2, y2 + (1 - v) * s2
        wx, wy = warped(u, v)
        bead(px, py, wx - px, wy - py)

    # ---- fit in depth: one curve per quantity --------------------------
    arrow(5.76, 6.21, yc)
    xa = 6.85
    colW, gap = 0.9, 0.3
    cols = [xa + 0.15 + k * (colW + gap) for k in range(3)]
    axis_arrow((xa, TOP), (xa, y_of(1) - 0.12))
    ax.text(xa - 0.14, y_of(0.5), 'depth', rotation=90, ha='right',
            va='center', fontsize=16, color=c['frame'])
    for d in PLANES:
        ax.plot([xa, xa + 0.1], [y_of(d)] * 2, lw=1.2, color=c['frame'])
    dd = np.linspace(0, 1, 120)

    def curve_col(k, label, curveX, samples, trimmed=None, held=None):
        x0 = cols[k]
        axis_arrow((x0, TOP), (x0 + colW, TOP), lw=1.3)
        if k > 0:
            ax.plot([x0, x0], [TOP, y_of(1)], lw=1.0, color=c['faint'],
                    zorder=0)
        ax.text(x0 + colW / 2, TOP + 0.14, label, ha='center', va='bottom',
                fontsize=16, color=c['frame'])
        if held is None:
            ax.plot(x0 + curveX(dd), y_of(dd), lw=2.6, color=c['ink'],
                    solid_capstyle='round', zorder=2)
        else:
            lo, hi = held
            inside = dd[(dd >= lo) & (dd <= hi)]
            ax.plot(x0 + curveX(inside), y_of(inside), lw=2.6, color=c['ink'],
                    solid_capstyle='round', zorder=2)
            for a, b in ((0, lo), (hi, 1)):
                v = curveX(lo if b == lo else hi)
                ax.plot([x0 + v] * 2, [y_of(a), y_of(b)], lw=2.0,
                        color=c['ink'], ls=(0, (2, 2.2)), zorder=2)
        for i, (d, v) in enumerate(samples):
            if trimmed is not None and i == trimmed:
                ax.scatter(x0 + v, y_of(d), s=90, marker='x',
                           color=c['grey'], linewidths=2.2, zorder=3)
            else:
                ax.scatter(x0 + v, y_of(d), s=100, color=c['moving'],
                           zorder=3, edgecolors=c['paper'], linewidths=1.1)

    # shift: grows with depth; one sample trimmed
    shiftX = lambda d: 0.08 + 3.0 * drift(d) - 0.15
    sh = [(d, shiftX(d) + rng.normal(0, 0.015)) for d in PLANES]
    sh[5] = (PLANES[5], shiftX(PLANES[5]) - 0.32)
    curve_col(0, 'shift', shiftX, sh, trimmed=5)
    # stretch: cross-validation keeps a straight line
    stretchX = lambda d: 0.2 + 0.55 * np.asarray(d)
    curve_col(1, 'stretch', stretchX,
              [(d, stretchX(d) + rng.normal(0, 0.03)) for d in PLANES])
    # bend (one field coefficient): a spline, held where the beads give out
    good = PLANES[:5]
    bendSpline = CubicSpline(good, [0.32, 0.6, 0.66, 0.42, 0.5],
                             bc_type='natural')
    bendX = lambda d: bendSpline(np.clip(d, good[0], good[-1]))
    curve_col(2, 'bend', bendX,
              [(d, bendX(d) + rng.normal(0, 0.02)) for d in good],
              held=(good[0], good[-1]))

    # ---- registered -----------------------------------------------------
    x4 = 11.1
    arrow(cols[-1] + colW + 0.18, x4 - 0.2, yc)
    side(x4, registered=True)

    for x, label in (((x1 + x2 + s2) / 2, 'measure per plane'),
                     ((xa + cols[-1] + colW) / 2, 'fit in depth'),
                     (x4 + w1 / 2, 'register')):
        ax.text(x, 0.25, label, ha='center', va='bottom', fontsize=20,
                color=c['ink'])
    fig.savefig(path, facecolor=c['paper'])
    plt.close(fig)


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(
        os.path.abspath(__file__))
    draw(LIGHT, os.path.join(out, 'depthwarp-schematic.png'))
    draw(DARK, os.path.join(out, 'depthwarp-schematic-dark.png'))
