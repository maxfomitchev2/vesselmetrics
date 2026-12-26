"""Cut a wall into level slices and fit a circle to each slice.

A mesh is an array of triangles (count, 3 corners, 3 coordinates) in millimetres, with the vessel axis along z.
The loops that visit every triangle are compiled with numba, because scans hold millions of triangles;
everything else is plain numpy.
"""
import numpy as np
from numba import njit, prange, get_num_threads

MIN_POINTS = 50               # a slice with fewer points than this is not fitted
WIDE_GAP = np.pi / 12         # 15 degrees: a gap in a slice wider than this counts as missing wall


def rotation(theta, phi):
    """Matrix that tilts by the angle theta about the level axis pointing in the direction phi (radians)."""
    kx, ky = np.cos(phi), np.sin(phi)
    s, c = np.sin(theta), np.cos(theta)
    v = 1 - c
    return np.array([[c + kx * kx * v, kx * ky * v, ky * s],
                     [kx * ky * v, c + ky * ky * v, -kx * s],
                     [-ky * s, kx * s, c]])


@njit(cache=True, nogil=True, parallel=True)
def rotate(tri, matrix):
    """Every corner of the mesh multiplied by the matrix (corner as a row vector)."""
    out = np.empty_like(tri)
    for f in prange(tri.shape[0]):
        for corner in range(3):
            x, y, z = tri[f, corner]
            for k in range(3):
                out[f, corner, k] = x * matrix[0, k] + y * matrix[1, k] + z * matrix[2, k]
    return out


@njit(cache=True, nogil=True, parallel=True)
def _crossings(tri, z0, dz, n, parts):
    """Points where the edges of the triangles cross the n level planes z0, z0 + dz, ...

    A triangle that spans a plane crosses it on two of its edges. The points are stored plane after plane:
    those of plane i are points[start[i]:start[i + 1]]. The triangles are handled in `parts` blocks that run in
    parallel. A first pass counts the points of each block on each plane, so that the second pass can write
    them to their final place and the result does not depend on the number of processors.
    """
    count_faces = tri.shape[0]

    # First pass: how many points each block puts on each plane.
    counted = np.zeros((parts, n), np.int64)
    for part in prange(parts):
        for f in range(part * count_faces // parts, (part + 1) * count_faces // parts):
            a, b, c = tri[f, 0, 2], tri[f, 1, 2], tri[f, 2, 2]
            low, high = min(a, b, c), max(a, b, c)
            if high > low:
                first = max(0, int(np.ceil((low - z0) / dz)))
                last = min(n - 1, int(np.floor((high - z0) / dz)))
                for i in range(first, last + 1):
                    z = z0 + i * dz
                    edges = int((a <= z) != (b <= z)) + int((b <= z) != (c <= z)) + int((c <= z) != (a <= z))
                    counted[part, i] += min(2, edges)

    # Where each plane, and each block within it, starts in the list of points.
    start = np.zeros(n + 1, np.int64)
    position = np.empty((parts, n), np.int64)
    for i in range(n):
        k = start[i]
        for part in range(parts):
            position[part, i] = k
            k += counted[part, i]
        start[i + 1] = k

    # Second pass: the points themselves, by linear interpolation along each crossing edge.
    points = np.empty((start[n], 2))
    for part in prange(parts):
        write = position[part].copy()
        for f in range(part * count_faces // parts, (part + 1) * count_faces // parts):
            a, b, c = tri[f, 0, 2], tri[f, 1, 2], tri[f, 2, 2]
            low, high = min(a, b, c), max(a, b, c)
            if high <= low:
                continue
            first = max(0, int(np.ceil((low - z0) / dz)))
            last = min(n - 1, int(np.floor((high - z0) / dz)))
            for i in range(first, last + 1):
                z = z0 + i * dz
                found = 0
                for j in range(3):
                    h = (j + 1) % 3
                    za, zb = tri[f, j, 2], tri[f, h, 2]
                    if (za <= z) != (zb <= z) and found < 2:
                        t = (za - z) / (za - zb)
                        points[write[i], 0] = tri[f, j, 0] + t * (tri[f, h, 0] - tri[f, j, 0])
                        points[write[i], 1] = tri[f, j, 1] + t * (tri[f, h, 1] - tri[f, j, 1])
                        write[i] += 1
                        found += 1
    return start, points


def cut(tri, heights):
    """Slice the mesh at evenly spaced heights.

    Returns start, count and points: the slice at heights[i] is points[start[i]:start[i] + count[i]],
    an array of (x, y).
    """
    step = heights[1] - heights[0]
    start, points = _crossings(tri, heights[0], step, len(heights), 4 * get_num_threads())
    return start, np.diff(start), points


@njit(cache=True)
def _fit_circle(points):
    """Circle through the points of one slice, by Kasa's least-squares fit.

    Returns the radius, the centre (x, y), the root-mean-square distance of the points from the circle,
    the sum of the angular gaps wider than 15 degrees and the widest gap (radians).
    """
    n = len(points)
    mean_x, mean_y = points[:, 0].mean(), points[:, 1].mean()      # work about the mean point: better conditioned
    sxx = sxy = syy = sxq = syq = sq = 0.0
    for i in range(n):
        x, y = points[i, 0] - mean_x, points[i, 1] - mean_y
        q = x * x + y * y
        sxx += x * x
        sxy += x * y
        syy += y * y
        sxq += x * q
        syq += y * q
        sq += q
    det = sxx * syy - sxy * sxy
    if det <= 0:                                                    # the points lie on one line
        return np.nan, np.nan, np.nan, np.nan, 7.0, 7.0
    cx = 0.5 * (sxq * syy - syq * sxy) / det
    cy = 0.5 * (syq * sxx - sxq * sxy) / det
    radius = np.sqrt(sq / n + cx * cx + cy * cy)

    # Distance of every point from the circle, and its angle about the centre.
    squares = 0.0
    angle = np.empty(n)
    for i in range(n):
        x, y = points[i, 0] - mean_x - cx, points[i, 1] - mean_y - cy
        squares += (np.sqrt(x * x + y * y) - radius) ** 2
        angle[i] = np.arctan2(y, x)

    # Gaps between neighbouring points round the circle, the one across the +-180 degree seam included.
    angle.sort()
    widest = 2 * np.pi + angle[0] - angle[-1]
    wide = widest if widest > WIDE_GAP else 0.0
    for i in range(1, n):
        gap = angle[i] - angle[i - 1]
        if gap > WIDE_GAP:
            wide += gap
        widest = max(widest, gap)
    return radius, cx + mean_x, cy + mean_y, np.sqrt(squares / n), wide, widest


@njit(cache=True, nogil=True, parallel=True)
def fit_circles(points, start, count):
    """One row per slice: radius, centre x, centre y, rms error, sum of wide gaps, widest gap. NaN where too few points."""
    out = np.full((len(count), 6), np.nan)
    for i in prange(len(count)):
        if count[i] > MIN_POINTS:
            radius, cx, cy, error, wide, widest = _fit_circle(points[start[i]:start[i] + count[i]])
            out[i, 0], out[i, 1], out[i, 2], out[i, 3], out[i, 4], out[i, 5] = radius, cx, cy, error, wide, widest
    return out
