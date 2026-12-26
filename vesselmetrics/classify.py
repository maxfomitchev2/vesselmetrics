"""Compare a vessel with the reference groups of the paper (Eqs 4-7): machined, modern handmade, predynastic.

classes.json holds, for each group, the vessels it was fitted to (points) and the fitted log-normal
distribution of four numbers: outer circularity, outer concentricity, inner circularity, inner concentricity
(mu and sigma are the mean and standard deviation of the logarithm, in micrometres).
"""
import json
import os
import numpy as np

with open(os.path.join(os.path.dirname(__file__), "classes.json")) as file:
    REF = json.load(file)


def affinity(outer=None, inner=None):
    """How well a vessel fits each group. outer and inner are (circularity, concentricity) in micrometres; either may be None.

    affinity   share of each group, from the probability density of the vessel's numbers in that group
               (the four numbers are treated as independent, and the groups as equally likely beforehand)
    distance   how many standard deviations the vessel lies from the middle of each group (root mean square)
    outside    True when it lies more than 2 from every group: the shares then only rank the nearest
    """
    numbers = [*(outer or (None, None)), *(inner or (None, None))]
    known = [i for i, value in enumerate(numbers) if value is not None]
    if not known:
        raise ValueError("No surface to classify")
    log_x = np.log([max(numbers[i], .5) for i in known])       # half a micrometre: below the noise of any scanner
    log_density, distance = {}, {}
    for name, group in REF["classes"].items():
        mu, sigma = np.array(group["mu"])[known], np.array(group["sigma"])[known]
        z = (log_x - mu) / sigma
        log_density[name] = float(-(z ** 2 / 2 + np.log(sigma)).sum() - log_x.sum())
        distance[name] = float(np.sqrt((z ** 2).mean()))
    top = max(log_density.values())
    weight = {name: np.exp(value - top) for name, value in log_density.items()}
    total = sum(weight.values())
    return dict(affinity={name: float(value / total) for name, value in weight.items()}, distance=distance,
                outside=min(distance.values()) > 2.0)
