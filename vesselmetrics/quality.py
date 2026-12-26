"""Roundness of a vessel wall, as published in npj Heritage Science 13, 659 (2025).

The wall is cut into level slices and a circle is fitted to each slice.

circularity     how far a slice departs from its circle (root mean square), micrometres
concentricity   how far the centre of a slice lies from the mean centre of all slices, micrometres
quality Q       mean circularity + mean concentricity; lower is better

A scan never stands exactly upright, so the wall is first tilted until Q is smallest (align).

Two sets of rules are provided.

"matlab"   reproduces objectiveFunction.m, the code that produced the numbers in the paper.
"paper"    follows the Methods text of the paper: a slice is dropped when any single gap in it exceeds
           45 degrees, and steep parts of the wall are not given a reduced weight.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import minimize
from .slices import rotation, rotate, cut, fit_circles

TILT_LIMIT = np.pi / 24          # the tilt search stays within 7.5 degrees of upright


@dataclass
class SurfaceResult:
    """One wall, measured. Arrays have one entry per usable slice."""
    theta: float                  # tilt that makes the wall most regular, radians
    phi: float                    # direction of the level axis the wall was tilted about, radians
    z: np.ndarray                 # height of each slice, mm
    radius: np.ndarray            # radius of the fitted circle, mm
    centre: np.ndarray            # centre of the fitted circle (x, y), mm
    circularity: np.ndarray       # micrometres
    concentricity: np.ndarray     # micrometres
    keep: np.ndarray              # False for the slices left out of the means as outliers
    slices: list = field(repr=False, default_factory=list)      # the points of each slice (x, y)
    # Added by analysis.measure_wall:
    mesh: np.ndarray = field(repr=False, default=None)          # the triangles that were measured, mm
    map: np.ndarray = field(repr=False, default=None)           # walls.wall_map of this result
    handles: tuple = None                                       # heights between which a pair of handles was cut away

    @property
    def omega(self):
        """Mean circularity, micrometres."""
        return float(self.circularity[self.keep].mean())

    @property
    def delta(self):
        """Mean concentricity, micrometres."""
        return float(self.concentricity[self.keep].mean())

    @property
    def q(self):
        """Quality: mean circularity plus mean concentricity, micrometres."""
        return self.omega + self.delta

    @property
    def size(self):
        """Radius of the wall, mm: the median over its slices."""
        return float(np.median(self.radius))


def evaluate(tri, theta=0.0, phi=0.0, n_slices=100, multiplier=3.0, rules="matlab", section=None, keep_slices=True):
    """Tilt the wall by (theta, phi), slice it and measure every slice.

    multiplier   a slice whose error exceeds this many times the mean is an outlier and is left out of the means
    section      lowest and highest z to slice between (default: the whole wall)
    """
    if section is None:
        section = tri[:, :, 2].min(), tri[:, :, 2].max()
    tilted = rotate(tri, rotation(theta, phi)) if theta else tri

    # The slices are evenly spaced between the bottom and the top of the wall, both ends excluded.
    number = np.arange(1, n_slices + 1)
    heights = section[0] + number * (section[1] - section[0]) / (n_slices + 1)
    start, count, points = cut(tilted, heights)
    fit = fit_circles(points, start, count)     # columns: radius, centre x, centre y, rms error, wide gaps, widest gap

    # A slice with too much wall missing is not used. The original code added up all gaps wider than 15 degrees
    # and required less than half a turn; the text of the paper allows no single gap above 45 degrees.
    with np.errstate(invalid="ignore"):
        usable = fit[:, 4] < np.pi if rules == "matlab" else fit[:, 5] <= np.pi / 4
    usable &= np.isfinite(fit[:, 3])
    z, radius, centre, error = heights[usable], fit[usable, 0], fit[usable, 1:3], fit[usable, 3]
    slices = [points[start[k]:start[k] + count[k]] for k in np.flatnonzero(usable)] if keep_slices else []
    if len(z) < 5:
        raise ValueError("Fewer than five usable slices: check orientation (axis along z) and units (mm)")

    offset = np.linalg.norm(centre - centre.mean(axis=0), axis=1)       # each centre from the mean centre

    if rules == "matlab":
        # Where the wall is steep (shoulder, base) a level slice crosses it obliquely, which inflates both
        # errors. The original code scales them by the square root of the cosine of the slope of the wall.
        dz, dr = np.diff(z), np.diff(radius)
        weight = np.append(np.sqrt(np.abs(dz) / np.hypot(dr, dz)), 1.0)
        error, offset = error * weight, offset * weight

    keep = (error <= error.mean() * multiplier) & (offset <= offset.mean() * multiplier)
    return SurfaceResult(theta, phi, z, radius, centre, error * 1000, offset * 1000, keep, slices)


def _thin(tri, limit):
    """At most `limit` triangles, picked at random. Used for the tilt search only, never for the result."""
    if len(tri) <= limit:
        return tri
    return tri[np.random.default_rng(0).permutation(len(tri))[:limit]]


def align(tri, n_slices=100, multiplier=3.0, rules="matlab", starts=6,
          search_triangles=400_000, objective="q", coarse_triangles=80_000):
    """Find the tilt that makes Q smallest.

    The tilt is searched as a point p = (px, py): its length is the tilt angle theta and its direction is phi.
    Q has several local minima, so the search starts from several tilts on a coarse sample of the mesh, and the
    best ends are then refined on a denser sample.

    Returns theta, phi, the height the mesh was centred on, the centred mesh and its z range.
    """
    # Tilting about the middle height keeps the wall in place while it turns.
    z_middle = tri[:, :, 2].mean()
    dense = _thin(tri, search_triangles).copy()
    dense[:, :, 2] -= z_middle
    section = tri[:, :, 2].min() - z_middle, tri[:, :, 2].max() - z_middle
    coarse = _thin(dense, coarse_triangles)

    def cost(p, mesh=dense):
        theta = np.hypot(*p)
        if theta > TILT_LIMIT:
            return 1e6 * (1 + theta)                                    # a wall that steers the search back
        try:
            s = evaluate(mesh, theta, np.arctan2(p[1], p[0]), n_slices, multiplier, rules, section, False)
        except ValueError:
            return 1e6
        return {"q": s.q, "omega": s.omega, "delta": s.delta}[objective]

    def search(p, mesh, size, tolerance, steps):
        """Downhill simplex (Nelder-Mead) from p, starting with a triangle of the given size."""
        simplex = np.array([p, (p[0] + size, p[1]), (p[0], p[1] + size)])
        return minimize(cost, p, args=(mesh,), method="Nelder-Mead",
                        options=dict(initial_simplex=simplex, xatol=tolerance,
                                     fatol=1e-3 if tolerance < 1e-5 else .05, maxiter=steps))

    # Upright plus random tilts; the three most promising are searched on the coarse sample.
    rng = np.random.default_rng(1)
    seeds = [np.zeros(2)] + [rng.uniform(-.6, .6, 2) * TILT_LIMIT for _ in range(starts - 1)]
    promising = sorted((cost(s, coarse), tuple(s)) for s in seeds)[:3]
    ends = []                                                           # distinct minima found
    for found in sorted((search(s, coarse, .02, 2e-4, 160) for _, s in promising), key=lambda o: o.fun):
        if all(np.hypot(*(found.x - e)) > 2e-3 for e in ends):
            ends.append(found.x)

    # Rank the ends on the dense sample and refine the best one or two there.
    ends = sorted((cost(e), tuple(e)) for e in ends)
    refined = [search(e, dense, .002, 2e-6, 120) for value, e in ends if value < 1.05 * ends[0][0] + 2][:2]
    best = min(refined, key=lambda o: o.fun).x

    centred = tri.copy()
    centred[:, :, 2] -= z_middle
    return float(np.hypot(*best)), float(np.arctan2(best[1], best[0])), z_middle, centred, section


def analyze_surface(tri, n_slices=100, multiplier=3.0, rules="matlab", tilt=True, **search_options):
    """Align a wall and measure it. Heights in the result are those of the scan."""
    if not tilt:
        return evaluate(tri, 0, 0, n_slices, multiplier, rules)
    theta, phi, z_middle, centred, section = align(tri, n_slices, multiplier, rules, **search_options)
    result = evaluate(centred, theta, phi, n_slices, multiplier, rules, section)
    result.z = result.z + z_middle
    return result


# ---------------------------------------------------------------------------------------------------------------
# Coaxiality: the angle between the axis of the outer wall and the axis of the inner wall.

def _centre_line(tri):
    """Heights and circle centres of a wall every 0.25 mm, in the frame of the scan. None if the wall is too short."""
    heights = np.arange(tri[:, :, 2].min() + 1, tri[:, :, 2].max() - 1, .25)
    if len(heights) < 30:
        return None
    start, count, points = cut(tri, heights)
    fit = fit_circles(points, start, count)
    with np.errstate(invalid="ignore"):
        usable = fit[:, 5] < np.pi / 4
    z, centre, radius = heights[usable], fit[usable, 1:3], fit[usable, 0]
    if len(z) < 30:
        return None
    gentle = np.abs(np.gradient(radius, z)) < 1.7          # steep parts (shoulder, base) give poor centres
    return (z[gentle], centre[gentle]) if gentle.sum() >= 30 and np.ptp(z[gentle]) >= 12 else None


def _straight_line(z, centre):
    """Straight line through the centres (intercept and slope for x and y), refitted without stray centres."""
    design, use = np.column_stack([np.ones(len(z)), z]), np.ones(len(z), bool)
    for _ in range(4):
        line = np.linalg.lstsq(design[use], centre[use], rcond=None)[0]
        distance = np.linalg.norm(centre - design @ line, axis=1)
        use = distance < max(3 * np.median(distance), .02)
    return line


def axis_angle(outer, inner, draws=100):
    """Angle between the axes of the two walls in degrees, with a 95% range.

    Each axis is the straight line through the circle centres of that wall. The range comes from repeating the fit
    on resampled runs of neighbouring slices (a block bootstrap), because neighbouring slices are not independent.
    """
    outer_line, inner_line = _centre_line(outer), _centre_line(inner)
    if outer_line is None or inner_line is None:
        return None

    def angle(a, b):
        return float(np.degrees(np.arctan(np.linalg.norm(a[1] - b[1]))))       # row 1 holds the slopes

    rng = np.random.default_rng(0)

    def resampled(z, centre):
        n = len(z)
        run = max(8, n // 6)
        picked = np.concatenate([np.arange(s, s + run) for s in rng.integers(0, n - run + 1, n // run + 1)])[:n]
        return _straight_line(z[picked], centre[picked])

    spread = [angle(resampled(*outer_line), resampled(*inner_line)) for _ in range(draws)]
    return dict(angle=round(angle(_straight_line(*outer_line), _straight_line(*inner_line)), 2),
                low=round(float(np.percentile(spread, 2.5)), 2), high=round(float(np.percentile(spread, 97.5)), 2))
