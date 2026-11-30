"""Draws docs/depthwarp-schematic.png (and -dark.png): bead stacks of two
rounds that drift more with depth, the per-plane shifts with the smooth
curve fitted through them, and the stacks registered.

usage: python docs/schematic.py"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE = '#0072B2'      # round 1: filled dots
MOVING = '#E69F00'         # round 2: rings
SAMPLE = '#009E73'         # measured shifts
OUTLIER = '#D55E00'


def drift(depth):
    """Round 2's shift at a depth (0 top, 1 bottom): grows with depth."""
    return 0.05 + 0.22 * depth ** 2


def draw(ink, paper, path, reference=REFERENCE):
    fig = plt.figure(figsize=(12, 6.0), dpi=100)
    fig.patch.set_facecolor(paper)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.25, 5.75)
    ax.set_aspect('equal')
    ax.axis('off')
    rng = np.random.default_rng(4)

    # slab geometry: top at y 5, depth 1 = 4 units down
    top, height, width = 5.0, 4.0, 2.3

    def y_of(depth):
        return top - height * depth

    def slab(x0, moving, shifted):
        # the gel slab's outline; round 2's outline follows the drift
        depth = np.linspace(0, 1, 50)
        if shifted:
            left = x0 + drift(depth) * width
            dashed = dict(ls=(0, (3, 2.5)), lw=3.5, color=MOVING)
            ax.plot(left, y_of(depth), **dashed)
            ax.plot(left + width, y_of(depth), **dashed)
            ax.plot([left[0], left[0] + width], [top, top], **dashed)
            ax.plot([left[-1], left[-1] + width], [y_of(1)] * 2, **dashed)
        else:
            ax.add_patch(FancyBboxPatch(
                (x0, y_of(1)), width, height,
                boxstyle='round,pad=0,rounding_size=0.12', fill=False,
                lw=5, ec=ink, joinstyle='round'))

    beads = np.c_[rng.uniform(0.12, 0.88, 26), rng.uniform(0.04, 0.96, 26)]

    def stack(x0, registered):
        for bx, depth in beads:
            px, py = x0 + bx * width, y_of(depth)
            ax.scatter(px, py, s=150, color=reference, zorder=3,
                       edgecolors='none')
            shift = 0.0 if registered else drift(depth) * width
            ax.scatter(px + shift, py, s=330, facecolors='none',
                       edgecolors=MOVING, linewidths=3.2, zorder=4)

    # 1: two rounds of the bead stack, drifting more with depth
    x1 = 0.7
    slab(x1, moving=False, shifted=False)
    slab(x1, moving=True, shifted=True)
    stack(x1, registered=False)

    # 2: shift per plane against depth, and the curve fitted through it
    x2 = 5.2
    axisTop, axisBottom, axisLeft, axisRight = top, y_of(1), x2, x2 + 2.4
    ax.annotate('', xy=(axisLeft, axisBottom - 0.15),
                xytext=(axisLeft, axisTop),
                arrowprops=dict(arrowstyle='-|>,head_width=0.35,'
                                'head_length=0.6', lw=4, color=ink))
    ax.annotate('', xy=(axisRight, axisTop), xytext=(axisLeft, axisTop),
                arrowprops=dict(arrowstyle='-|>,head_width=0.35,'
                                'head_length=0.6', lw=4, color=ink))
    ax.text(axisLeft - 0.18, (axisTop + axisBottom) / 2, 'depth',
            rotation=90, ha='right', va='center', fontsize=20, color=ink)
    ax.text((axisLeft + axisRight) / 2, axisTop + 0.22, 'shift',
            ha='center', va='bottom', fontsize=20, color=ink)
    depth = np.linspace(0.05, 0.95, 14)
    measured = drift(depth) + rng.normal(0, 0.018, len(depth))
    scale = 7.5
    curveDepth = np.linspace(0, 1, 100)
    ax.plot(axisLeft + 0.15 + scale * drift(curveDepth) / 2,
            y_of(curveDepth), lw=5, color=ink, solid_capstyle='round',
            zorder=2)
    outlier = 9
    for i, (d, m) in enumerate(zip(depth, measured)):
        if i == outlier:
            m = drift(d) + 0.17
        px, py = axisLeft + 0.15 + scale * m / 2, y_of(d)
        if i == outlier:
            ax.scatter(px, py, s=170, marker='x', color=OUTLIER,
                       linewidths=4, zorder=3)
        else:
            ax.scatter(px, py, s=170, color=SAMPLE, zorder=3,
                       edgecolors='none')

    # 3: the registered stacks
    x3 = 9.0
    slab(x3, moving=False, shifted=False)
    stack(x3, registered=True)

    # arrows between the steps, and their labels
    for xa, xb in ((3.9, 4.6), (7.9, 8.6)):
        ax.add_patch(FancyArrowPatch(
            (xa, y_of(0.5)), (xb, y_of(0.5)),
            arrowstyle='-|>,head_width=0.45,head_length=0.7', lw=5,
            color=ink, mutation_scale=20))
    for x, label in ((x1 + width / 2 + 0.3, 'measure per plane'),
                     ((axisLeft + axisRight) / 2, 'fit in depth'),
                     (x3 + width / 2, 'register')):
        ax.text(x, -0.05, label, ha='center', va='bottom', fontsize=22,
                color=ink, fontweight='bold')
    fig.savefig(path, facecolor=paper)
    plt.close(fig)


if __name__ == '__main__':
    draw('#111111', 'white', os.path.join(HERE, 'depthwarp-schematic.png'))
    draw('#e6e6e6', '#0d1117',
         os.path.join(HERE, 'depthwarp-schematic-dark.png'),
         reference='#56B4E9')
