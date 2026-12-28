"""Prepare the walls for measuring: separate them, drop the handles, and map where the wall stands out.

split_surfaces     outer and inner wall of a scan that holds the whole vessel in one mesh
drop_attachments   remove handles, chips and debris from an outer wall
wall_map           how far the wall stands out from the circle of each slice, unrolled
handle_cutouts     the two openings left where handles were cut away
widen_cutouts      leave out the wall next to those openings, where the root of the handle remains

The first two need facets that all face out of the stone (every closed scan has them) and the vessel axis
roughly along z.
"""
import numpy as np
from .slices import rotation

ANGLES = 180                  # columns of the wall map: one per 2 degrees
BRIDGE = np.radians(5)        # the wall map fills the columns that lie nearer than this to scanned wall
WIDEST = np.radians(43)       # a handle opening is widened to this half-width at most: two then leave half a turn


def _axis_centre(tri):
    """Rough position (x, y) of the vessel axis: the middle of the mesh, ignoring its top and bottom 5%."""
    centre = tri.mean(axis=1)
    low, high = np.percentile(centre[:, 2], [5, 95])
    body = (centre[:, 2] > low) & (centre[:, 2] < high)
    return (np.percentile(centre[body, 0], [.5, 99.5]).mean(), np.percentile(centre[body, 1], [.5, 99.5]).mean())


def split_surfaces(tri):
    """Outer and inner wall of a whole-vessel scan, as two meshes.

    A facet belongs to the outer wall when it faces away from the axis, and to the inner wall when it faces the axis.
    Facets that face up or down (rim, base) belong to neither.
    """
    cx, cy = _axis_centre(tri)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None] + 1e-30
    centre = tri.mean(axis=1)
    x, y = centre[:, 0] - cx, centre[:, 1] - cy
    outward = (normal[:, 0] * x + normal[:, 1] * y) / (np.hypot(x, y) + 1e-9)       # +1 faces away from the axis
    outer, inner = outward > .15, outward < -.15
    # Some scanners store the facets facing into the stone. The outer wall must lie outside the inner one.
    if outer.sum() and inner.sum() and np.median(np.hypot(x, y)[outer]) < np.median(np.hypot(x, y)[inner]):
        outer, inner = inner, outer
    return tri[outer], _cavity(centre, x, y, outer, inner, tri)


def _cavity(centre, x, y, outer, inner, tri, dz=1.0):
    """The inward-facing facets that belong to the cavity: not the bores of the handles, not a hollow foot."""
    radius = np.hypot(x, y)
    level = ((centre[:, 2] - centre[:, 2].min()) / dz).astype(int)                 # 1 mm layers
    levels = level.max() + 1

    # The cavity lies inside the body wall. Its radius at each level: the lower quartile of the outer facets,
    # which ignores handles standing proud.
    body = np.full(levels, np.inf)
    for i in range(levels):
        here = outer & (level == i)
        if here.sum() > 20:
            body[i] = np.percentile(radius[here], 25)
    inner = inner & (radius < body[level] - .2)

    # Keep the longest run of levels where the inner facets go at least half way round (10-degree sectors).
    sector = ((np.arctan2(y, x) + np.pi) / (2 * np.pi) * 36).astype(int) % 36
    covered = np.zeros((levels, 36), bool)
    covered[level[inner], sector[inner]] = True
    good = np.r_[False, covered.mean(axis=1) >= .5, False]
    ends = np.flatnonzero(np.diff(good.astype(int))).reshape(-1, 2)
    if not len(ends):
        return tri[inner]
    runs = [list(ends[0])]
    for first, last in ends[1:]:
        if first - runs[-1][1] <= 3 / dz:                                          # bridge short gaps in the scan
            runs[-1][1] = last
        else:
            runs.append([first, last])
    first, last = max(runs, key=lambda run: run[1] - run[0])
    return tri[inner & (level >= first) & (level < last)]


def drop_attachments(tri, dz=1.0, tolerance=1.0, wedge=25.0):
    """Remove handles, chips and debris from an outer wall: facets more than `tolerance` mm off the local ring.

    In each 1 mm layer the ring is a circle with an oval and a slope, fitted to the facets and refitted without
    those that lie off it. Where the removed part is wide enough to be a handle, a wedge of `wedge` degrees
    on each side of it goes too, as when a handle is cut out by hand.
    """
    cx, cy = _axis_centre(tri)
    centre = tri.mean(axis=1)
    x, y = centre[:, 0] - cx, centre[:, 1] - cy
    radius, angle = np.hypot(x, y), np.arctan2(y, x)
    level = ((centre[:, 2] - centre[:, 2].min()) / dz).astype(int)
    keep = np.zeros(len(tri), bool)
    order = np.argsort(level, kind="stable")
    for layer in np.split(order, np.flatnonzero(np.diff(level[order])) + 1):
        a, r = angle[layer], radius[layer]
        ring = np.column_stack([np.ones(len(layer)), np.cos(a), np.sin(a), np.cos(2 * a), np.sin(2 * a),
                                centre[layer, 2] - centre[layer, 2].mean()])
        on_ring = np.abs(r - np.median(r)) < 6 * tolerance
        for _ in range(6):
            if on_ring.sum() < 30:
                break
            fit = np.linalg.lstsq(ring[on_ring], r[on_ring], rcond=None)[0]
            off = np.abs(r - ring @ fit)
            on_ring = off < max(tolerance, 4 * np.median(off[on_ring]))
        proud = ~on_ring & (r - ring @ fit > tolerance) if on_ring.sum() >= 30 else np.zeros(len(layer), bool)

        # Mark the 3-degree sectors where something stands proud of the ring.
        sector = ((a + np.pi) / (2 * np.pi) * 120).astype(int) % 120
        marked = np.zeros(120, bool)
        marked[sector[proud]] = True
        if marked.sum() >= 3:                                                      # 9 degrees or more: a handle
            reach = int(np.ceil(wedge / 3))
            widened = np.convolve(np.r_[marked[-reach:], marked, marked[:reach]], np.ones(2 * reach + 1), "valid") > 0
            on_ring = on_ring & ~widened[sector]
        keep[layer] = on_ring
    return tri[keep]


def wall_map(result):
    """How far the wall stands out from the circle of its slice, in micrometres.

    One row per slice and one column per 2 degrees round the wall. Empty (NaN) where the scan has no wall, as at
    handle cut-outs and damage. Gaps of up to 8 degrees are bridged, so that scratches and pits do not count.
    """
    middle = (np.arange(ANGLES) + .5) / ANGLES * 2 * np.pi - np.pi                 # angle at the middle of a column
    out = np.full((len(result.z), ANGLES), np.nan)
    for i, points in enumerate(result.slices):
        x, y = points[:, 0] - result.centre[i, 0], points[:, 1] - result.centre[i, 1]
        angle, departure = np.arctan2(y, x), (np.hypot(x, y) - result.radius[i]) * 1000
        column = ((angle + np.pi) / (2 * np.pi) * ANGLES).astype(int) % ANGLES
        count = np.bincount(column, minlength=ANGLES)
        with np.errstate(invalid="ignore"):
            row = np.where(count > 0, np.bincount(column, departure, ANGLES) / np.maximum(count, 1), np.nan)
        filled = np.flatnonzero(count)
        apart = np.abs(middle[:, None] - middle[filled])
        nearest = np.minimum(apart, 2 * np.pi - apart).min(axis=1)                 # to the nearest column with wall
        bridged = np.interp(middle, np.r_[middle[filled] - 2 * np.pi, middle[filled], middle[filled] + 2 * np.pi],
                            np.tile(row[filled], 3))
        out[i] = np.where(np.isfinite(row), row, np.where(nearest < BRIDGE, bridged, np.nan))
    return out


def handle_cutouts(z, grid):
    """The two openings left where a pair of handles was cut out of the wall. None when there is no such pair.

    A slice crosses the pair when its two widest gaps are each 5 to 80 degrees wide and lie on opposite sides.
    The handles are the longest run of such slices, if it is at least 3 mm tall and at most half the wall.
    A run that reaches the first or the last slice is a broken rim or base, or an open end: a cut-out has wall
    above and below it.
    Returns the heights between which the openings lie (band) and, for each opening, the angle of its middle
    and its half width (radians, as in wall_map).
    """
    crossed = np.zeros(len(z), bool)
    gaps = {}                                                                      # row -> its two gaps (middle, half width), in columns
    for i, row in enumerate(grid):
        missing = ~np.isfinite(row)
        if not missing.any() or missing.mean() > .45:
            continue
        first_wall = np.flatnonzero(~missing)[0]
        missing = np.roll(missing, -first_wall)                                    # start the row on wall, so no gap is split
        ends = np.flatnonzero(np.diff(np.r_[0, missing.astype(int), 0])).reshape(-1, 2)
        ends = ends[np.argsort(ends[:, 0] - ends[:, 1])][:2]                       # the two widest gaps
        width = (ends[:, 1] - ends[:, 0]) * 360 / ANGLES
        if len(ends) == 2 and (width > 5).all() and (width < 80).all():
            middle = ends.mean(axis=1) * 360 / ANGLES
            crossed[i] = abs(abs((middle[0] - middle[1] + 180) % 360 - 180)) > 150
            gaps[i] = [(ends[k].mean() + first_wall, (ends[k, 1] - ends[k, 0]) / 2) for k in range(2)]

    ends = np.flatnonzero(np.diff(np.r_[0, crossed.astype(int), 0])).reshape(-1, 2)
    if not len(ends):
        return None
    runs = [list(ends[0])]
    for first, last in ends[1:]:
        if first - runs[-1][1] <= 2:                                               # bridge one or two odd slices
            runs[-1][1] = last
        else:
            runs.append([first, last])
    runs = [run for run in runs if run[0] > 0 and run[1] < len(z)]                 # wall above and below
    if not runs:
        return None
    first, last = max(runs, key=lambda run: run[1] - run[0])
    height = z[last - 1] - z[first]
    if not 3 <= height <= .5 * np.ptp(z):
        return None

    # The extent of each opening over those slices. A slice lists its two gaps widest first, so they are told
    # apart by which side of the wall they are on: near the first gap of the first slice, or opposite it.
    to_radians = 2 * np.pi / ANGLES
    bridged = np.ceil(BRIDGE / to_radians) - 1                                    # columns the wall map filled at each edge
    rows = [gaps[i] for i in range(first, last) if crossed[i]]
    openings = []
    for side in (rows[0][0][0], rows[0][0][0] + ANGLES / 2):
        left, right = [], []
        for row in rows:
            for middle, half in row:
                turn = (middle - side + ANGLES / 2) % ANGLES - ANGLES / 2          # columns from this side
                if abs(turn) < ANGLES / 4:
                    left.append(side + turn - half)
                    right.append(side + turn + half)
        left, right = np.percentile(left, 10), np.percentile(right, 90)           # one odd slice does not widen it
        openings.append(((left + right) / 2 * to_radians - np.pi, ((right - left) / 2 + bridged) * to_radians))
    return dict(band=(float(z[first]), float(z[last - 1])),
                middle=[o[0] for o in openings], half_width=[o[1] for o in openings])


def widen_cutouts(tri, result, cutouts, margin):
    """The mesh without the wall that lies within `margin` mm of a handle cut-out.

    Handles are cut out of the outer wall by hand before the analysis, and the cut is often tight. The root of the
    handle then still stands proud of the body beside the opening and would be measured as poor roundness.
    An opening is not widened beyond WIDEST: a slice needs wall over at least half of its circumference.
    """
    # The middle of every triangle in the frame of the measured wall, which was tilted about its middle height.
    z_middle = tri[:, :, 2].mean()
    centre = tri.mean(axis=1)
    centre[:, 2] -= z_middle
    centre = centre @ rotation(result.theta, result.phi)
    z = centre[:, 2] + z_middle

    # Its angle about the axis of the wall, and the radius of the wall at its height.
    x = centre[:, 0] - np.interp(z, result.z, result.centre[:, 0])
    y = centre[:, 1] - np.interp(z, result.z, result.centre[:, 1])
    angle, radius = np.arctan2(y, x), np.interp(z, result.z, result.radius)

    low, high = cutouts["band"]
    near = np.zeros(len(tri), bool)
    for middle, half_width in zip(cutouts["middle"], cutouts["half_width"]):
        away = np.abs((angle - middle + np.pi) % (2 * np.pi) - np.pi)              # angle from the middle of the opening
        reach = np.minimum(half_width + margin / radius, max(half_width, WIDEST))
        near |= (z > low - margin) & (z < high + margin) & (away < reach)
    return tri[~near]
