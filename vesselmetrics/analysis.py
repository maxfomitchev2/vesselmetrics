"""Everything measured about one vessel: both walls, the angle between their axes, and the reference groups."""
import numpy as np
from .quality import analyze_surface, axis_angle
from .walls import split_surfaces, drop_attachments, wall_map, handle_cutouts, widen_cutouts
from .classify import affinity

MM_PER_UNIT = {"mm": 1.0, "inch": 25.4}
SLICES = 100
# A slice is an outlier when its error exceeds this many times the mean.
# The MATLAB reports used 6; the Methods of the paper state 3.
OUTLIER_MULTIPLIER = {"matlab": 6.0, "paper": 3.0}
# Wall left out round each handle cut-out, mm. On the museum vessels the root of a handle stands proud of the
# body for up to about this far beyond a tight cut. Zero measures the wall exactly as it was cut.
HANDLE_MARGIN = 8.0


def measure_wall(tri, rules="matlab", margin=HANDLE_MARGIN):
    """Measure one wall. Where a pair of handles was cut away, the wall next to the openings is left out first."""
    result = analyze_surface(tri, SLICES, OUTLIER_MULTIPLIER[rules], rules)
    result.mesh, result.map = tri, wall_map(result)
    cutouts = handle_cutouts(result.z, result.map)
    if cutouts and margin > 0:
        trimmed = widen_cutouts(tri, result, cutouts, margin)
        try:
            result = analyze_surface(trimmed, SLICES, OUTLIER_MULTIPLIER[rules], rules)
            result.mesh, result.map = trimmed, wall_map(result)
        except ValueError:
            pass                                    # too little wall would be left: keep the first measurement
    result.handles = cutouts and cutouts["band"]
    return result


def analyze_vessel(outer=None, inner=None, whole=None, units="mm", rules="matlab", clean=None, margin=HANDLE_MARGIN):
    """Measure a vessel from the meshes of its outer and inner wall, or from one mesh of the whole vessel.

    clean    remove handles, chips and debris from the outer wall first. By default this is done only when
             the walls are separated here; walls given separately are measured as they were cut.
    margin   wall left out round each handle cut-out, mm

    Returns a dictionary:
    surfaces         {"exterior": SurfaceResult, "interior": SurfaceResult}, whichever could be measured
    classification   the fit to the reference groups from both walls ("both") and from each wall alone
    axes             the angle between the axes of the two walls (see quality.axis_angle), or None
    notes            remarks for the reader of the report
    """
    if whole is not None:
        outer, inner = split_surfaces(whole)
        clean = True if clean is None else clean
    notes, surfaces = [], {}
    for name, tri in (("exterior", outer), ("interior", inner)):
        if tri is None or len(tri) < 500:
            continue
        tri = tri * MM_PER_UNIT[units]
        height = np.ptp(tri[:, :, 2])
        if not 11 <= height <= 1000:
            notes.append(f"The {name} is {height:.1f} mm tall. Check the units.")
        if clean and name == "exterior":
            before = len(tri)
            tri = drop_attachments(tri)
            if len(tri) < .97 * before:
                notes.append(f"{100 - 100 * len(tri) / before:.0f}% of the exterior was excluded as handles or damage.")
        try:
            surfaces[name] = measure_wall(tri, rules, margin if name == "exterior" else 0)      # handles are outside
        except ValueError as problem:
            notes.append(f"The {name} could not be measured. {problem}.")
            continue
        if len(surfaces[name].mesh) < len(tri):
            notes.append(f"The wall within {margin:g} mm of the handle cut-outs was left out.")
    if not surfaces:
        raise ValueError(" ".join(notes) or "No measurable surface found")

    # The groups are compared on the numbers as reported, to a tenth of a micrometre.
    def numbers(name):
        return (round(surfaces[name].omega, 1), round(surfaces[name].delta, 1)) if name in surfaces else None

    classification = dict(both=affinity(numbers("exterior"), numbers("interior")))
    if "exterior" in surfaces:
        classification["exterior"] = affinity(numbers("exterior"), None)
    if "interior" in surfaces:
        classification["interior"] = affinity(None, numbers("interior"))
    axes = axis_angle(surfaces["exterior"].mesh, surfaces["interior"].mesh) if len(surfaces) == 2 else None
    return dict(surfaces=surfaces, classification=classification, axes=axes, notes=notes, rules=rules)
