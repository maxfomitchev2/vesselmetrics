"""Compare a vessel with the reference groups: Machined, Handmade, Predynastic pattern.

Machined and Handmade are pieces of known make. The Predynastic pattern is a way of making and not a date: the
outside is better centred than round, and the inside is rounder than centred. It arose in that period and was
carried into later ones. Its group holds the museum stone vessels that show both halves.

The comparison follows the paper (Eqs 4-7) with two changes. The four numbers are judged together, by the
covariance they share within the groups: the pattern lies in how they stand to one another, which is lost when
each is judged alone. And the size of the vessel is allowed for. A lathe errs by about
the same amount whatever the size of the piece. Hand work errs more on a larger piece: over the catalog its
error grows as the radius to the power 0.65. Without this, a small hand-made vessel passes for a machined one.

classes.json holds, for each group,
  points   the vessels it was fitted to: outer circularity, outer concentricity, inner circularity and inner
           concentricity in micrometres, then the outer and the inner radius in mm
  slope    the power of the radius with which its errors grow
  mu, sigma   mean and standard deviation of the logarithm of the four numbers, on walls of 30 mm radius
and, for all the groups together,
  covariance   of the logarithms of the four numbers about the mean of their group
The vessels are those of the catalog with both walls scanned, as measured by this program.
"""
import json
import os
import numpy as np

with open(os.path.join(os.path.dirname(__file__), "classes.json")) as file:
    REF = json.load(file)
LABEL = {"Machined": "Machined", "Handmade": "Handmade", "Predynastic": "Predynastic pattern"}      # the names shown


def at_size(group, outer_radius, inner_radius):
    """The four numbers of every vessel of a group, as they would be on walls of the given radii (mm)."""
    points = np.array(group["points"])
    radii = np.array([outer_radius, outer_radius, inner_radius, inner_radius])
    return points[:, :4] * (radii / points[:, [4, 4, 5, 5]]) ** group["slope"]


def affinity(outer=None, inner=None):
    """How well a vessel fits each group. outer and inner are (circularity, concentricity, radius) of the wall,
    in micrometres and mm; either may be None.

    affinity   share of each group, from the probability density of the vessel's numbers in that group
               (log-normal, with one covariance for all groups; the groups are equally likely beforehand)
    distance   how many standard deviations the vessel lies from the middle of each group (root mean square)
    outside    True when it lies more than 2 from every group: the shares then only rank the nearest middle
    """
    numbers = [value for wall in (outer, inner) if wall for value in wall[:2]]
    radii = [wall[2] for wall in (outer, inner) if wall for _ in range(2)]
    known = [i for wall, columns in ((outer, (0, 1)), (inner, (2, 3))) if wall for i in columns]
    if not known:
        raise ValueError("No surface to classify")
    log_x = np.log(np.maximum(numbers, .5))                    # half a micrometre: below the noise of any scanner
    size = np.log(np.array(radii) / REF["radius"])
    middle = {name: np.array(group["mu"])[known] + group["slope"] * size for name, group in REF["classes"].items()}
    spread = {name: np.array(group["sigma"])[known] for name, group in REF["classes"].items()}
    distance = {name: float(np.sqrt((((log_x - middle[name]) / spread[name]) ** 2).mean())) for name in middle}
    outside = min(distance.values()) > 2.0
    inverse = np.linalg.inv(np.array(REF["covariance"])[np.ix_(known, known)])
    log_density = {name: float(-(log_x - middle[name]) @ inverse @ (log_x - middle[name]) / 2) for name in middle}
    top = max(log_density.values())
    weight = {name: np.exp(value - top) for name, value in log_density.items()}
    total = sum(weight.values())
    return dict(affinity={name: float(value / total) for name, value in weight.items()}, distance=distance, outside=outside)


def match(outer=None, inner=None):
    """The fit to the groups from both walls together ("both") and from each wall alone."""
    fits = dict(both=affinity(outer, inner))
    if outer:
        fits["exterior"] = affinity(outer, None)
    if inner:
        fits["interior"] = affinity(None, inner)
    return fits
