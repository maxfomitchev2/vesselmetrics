"""The report: three pages of figures, saved as one PDF.

page 1   the numbers, the slices in 3D and the comparison with the reference groups
page 2   circularity, concentricity and the centres of the slices against height
page 3   each wall unrolled, coloured by how far it stands out from the circle of its slice
"""
import textwrap
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
from .classify import LABEL, REF, at_size

COLOR = {"exterior": "#1f66e5", "interior": "#df6a2e"}
NAME = {"exterior": "Outer surface", "interior": "Inner surface"}
CLASS_COLOR = {"Machined": "#d99a00", "Handmade": "#c0392b", "Predynastic": "#5571e0"}
GREY = "#b9bab0"              # slices left out, missing wall
MUTED = "#5a6055"             # secondary text
PAGE = (11.7, 8.3)            # A4 on its side, inches

plt.rcParams.update({"font.size": 9, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e3e2d8", "grid.linewidth": .6, "axes.axisbelow": True, "legend.frameon": False})


def figures(vessel, title, lines=()):
    """The three pages as matplotlib figures."""
    return [summary_page(vessel, title, lines), slices_page(vessel, title), walls_page(vessel, title)]


def save(vessel, path, title, lines=()):
    """Write the report to a PDF file and return the figures, so that they can also be shown."""
    pages = figures(vessel, title, lines)
    with PdfPages(path) as pdf:
        for page in pages:
            pdf.savefig(page, dpi=200)                         # for the wall maps, which are stored as pictures
    return pages


# ---------------------------------------------------------------------------------------------------------------
# Page 1

def summary_page(vessel, title, lines):
    walls = vessel["surfaces"]
    fig = plt.figure(figsize=PAGE)
    fig.suptitle(title, x=.06, y=.965, ha="left", fontsize=20)
    fig.text(.06, .905, "  ·  ".join(lines), color=MUTED)
    grid = fig.add_gridspec(2, 3, left=.06, right=.97, top=.86, bottom=.09, hspace=.38, wspace=.24)

    numbers_table(fig.add_subplot(grid[0, 0]), vessel)
    # Both walls are drawn in one box, the one that holds all their slices, so that they are seen at the same
    # scale and in the same place.
    edges = np.concatenate([np.c_[wall.centre + side * wall.radius[:, None], wall.z] for wall in walls.values() for side in (-1, 1)])
    box = edges.min(axis=0), edges.max(axis=0)
    for column, (name, wall) in enumerate(walls.items(), start=1):
        slices_in_3d(fig.add_subplot(grid[0, column], projection="3d"), wall, name, box)

    # Bottom row: one map of the reference groups for both walls together, and one for each wall.
    def axes_for_map(column):
        cell = grid[1, column].subgridspec(1, 2, width_ratios=[3, 1.1], wspace=.08)
        return fig.add_subplot(cell[0]), fig.add_subplot(cell[1])

    shares = vessel["classification"]
    radii = [walls[name].size if name in walls else REF["radius"] for name in ("exterior", "interior")]
    column = 0
    if len(walls) == 2:
        outer, inner = walls["exterior"], walls["interior"]
        class_map(*axes_for_map(0), "Both surfaces", shares["both"], radii, lambda p: (p[2] + p[3], p[0] + p[1]),
                  1000, "Inner quality, microns", "Outer quality, microns", (inner.q, outer.q))
        column = 1
    for name, first in (("exterior", 0), ("interior", 2)):
        if name in walls:
            wall = walls[name]
            class_map(*axes_for_map(column), NAME[name], shares[name], radii, lambda p: (p[first], p[first + 1]),
                      500, "Circularity, microns", "Concentricity, microns", (wall.omega, wall.delta),
                      cloud=(wall.circularity[wall.keep], wall.concentricity[wall.keep]))
            column += 1
    return fig


def numbers_table(ax, vessel):
    """Circularity, concentricity and quality of each wall, the angle between the axes, and the notes."""
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    right_edges = (.56, .82, 1.0)
    ax.text(0, .95, "microns", color=MUTED, fontsize=8)
    for x, heading in zip(right_edges, ("Circularity", "Concentricity", "Quality")):
        ax.text(x, .95, heading, ha="right", color=MUTED, fontsize=8)
    y = .93
    for name, wall in vessel["surfaces"].items():
        ax.axhline(y, color="#d9d8cb", linewidth=.8)
        y -= .11
        ax.plot([.015], [y + .025], marker="s", markersize=7, color=COLOR[name])
        ax.text(.05, y, NAME[name])
        for x, value in zip(right_edges, (wall.omega, wall.delta, wall.q)):
            ax.text(x, y, f"{value:.0f}", ha="right", fontsize=14)
        y -= .04
    ax.axhline(y, color="#d9d8cb", linewidth=.8)

    text = []
    if vessel["axes"]:
        axes = vessel["axes"]
        text.append(f"Angle between the outer and inner axes: {axes['angle']:.1f}° (95% range {axes['low']:.1f}° to {axes['high']:.1f}°).")
    for name, wall in vessel["surfaces"].items():
        text.append(f"{NAME[name]}: {len(wall.z)} slices, {int((~wall.keep).sum())} left out as outliers, tilt {np.degrees(wall.theta):.2f}°.")
    text.append("Rules as written in the paper." if vessel["rules"] == "paper" else "Rules as in the original MATLAB reports.")
    sizes = " and ".join(f"{wall.size:.0f} mm {'outside' if name == 'exterior' else 'inside'}" for name, wall in vessel["surfaces"].items())
    text.append(f"The reference groups are drawn for a vessel of this size: radius {sizes}.")
    text += vessel["notes"]
    ax.text(0, y - .06, "\n".join(textwrap.fill(line, 64) for line in text), va="top", fontsize=8.5, linespacing=1.55)


def slices_in_3d(ax, wall, name, box):
    """The circle fitted to every slice. Slices left out of the means are grey. box is the lowest and the highest
    x, y and z to show."""
    turn = np.linspace(0, 2 * np.pi, 91)
    for i in range(len(wall.z)):
        ax.plot(wall.centre[i, 0] + wall.radius[i] * np.cos(turn), wall.centre[i, 1] + wall.radius[i] * np.sin(turn),
                wall.z[i], color=COLOR[name] if wall.keep[i] else GREY, linewidth=.6)
    low, high = box
    ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]))
    ax.set_box_aspect(high - low)
    ax.set_title(f"{NAME[name]}: the slices")
    ax.set_xlabel("x, mm")
    ax.set_ylabel("y, mm")
    ax.set_zlabel("z, mm")
    ax.locator_params(axis="x", nbins=4)
    ax.locator_params(axis="y", nbins=4)
    ax.view_init(elev=18, azim=-60)


def class_map(ax, pie, title, fit, radii, pick, limit, xlabel, ylabel, point, cloud=None):
    """The reference groups as outlines, this vessel as a dot, and its share of each group as a pie.

    The groups are drawn as they would be at the size of this vessel: radii is its outer and inner radius.
    On a large vessel hand work lies further out, and the axes then grow beyond limit to hold the inner outlines.
    pick takes the two numbers to plot from a reference vessel (outer circularity, outer concentricity,
    inner circularity, inner concentricity). Each group is drawn as the outlines that hold half and 95% of its
    fitted distribution. That distribution is log-normal, so on logarithmic axes the outline holding a given share
    is an ellipse of k standard deviations, with k = sqrt(-2 ln(1 - share)).
    """
    turn = np.linspace(0, 2 * np.pi, 73)
    step = limit / 2
    for name, group in REF["classes"].items():
        x, y = np.log(np.array([pick(p) for p in at_size(group, *radii)])).T
        for share, shade in ((.95, .08), (.5, .16)):
            k = np.sqrt(-2 * np.log(1 - share))
            outline = np.exp(x.mean() + x.std() * k * np.cos(turn)), np.exp(y.mean() + y.std() * k * np.sin(turn))
            ax.fill(*outline, color=CLASS_COLOR[name], alpha=shade, linewidth=0)
            ax.plot(*outline, color=CLASS_COLOR[name], alpha=.7, linewidth=.8)
        limit = max(limit, step * np.ceil(np.max(outline) / step))                 # room for the inner outline, drawn last
    if cloud is not None:
        ax.scatter(*cloud, s=5, color=MUTED, alpha=.5, linewidths=0)                # the slices of this wall
    ax.scatter([min(point[0], limit)], [min(point[1], limit)], s=70, color="#252b23", edgecolors="white", zorder=5)
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_aspect("equal", anchor="W")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title + ("  (beyond the scale)" if max(point) > limit else ""))

    # The pie beside the map, with the shares listed under it.
    wedges, _ = pie.pie(list(fit["affinity"].values()), colors=[CLASS_COLOR[name] for name in fit["affinity"]],
                        startangle=90, counterclock=False, wedgeprops=dict(linewidth=.5, edgecolor="white"))
    pie.set_anchor("N")
    pie.legend(wedges, [LABEL[name].replace(" ", "\n") + f" {share:.0%}" for name, share in fit["affinity"].items()], loc="upper center",
               bbox_to_anchor=(.5, .08), fontsize=8, handlelength=.9, handletextpad=.5, borderaxespad=0)
    if fit["outside"]:
        pie.text(.5, -.86, "Unlike all three\ngroups: the shares\nonly rank the\nnearest one.", transform=pie.transAxes,
                 ha="center", va="top", fontsize=7.5, color=MUTED)


# ---------------------------------------------------------------------------------------------------------------
# Page 2

def slices_page(vessel, title):
    walls = vessel["surfaces"]
    fig, axes = plt.subplots(2, 3, figsize=PAGE)
    fig.subplots_adjust(left=.06, right=.97, top=.88, bottom=.08, hspace=.36, wspace=.26)
    fig.suptitle(f"{title}: the slices", x=.06, y=.955, ha="left", fontsize=15)
    profile(axes[0, 0], walls, "circularity", "Circularity")
    profile(axes[0, 1], walls, "concentricity", "Concentricity")
    centre_scatter(axes[0, 2], walls)
    distribution(axes[1, 0], walls, "circularity", "Circularity")
    distribution(axes[1, 1], walls, "concentricity", "Concentricity")
    centre_against_height(axes[1, 2], walls)
    return fig


def profile(ax, walls, key, label):
    """Circularity or concentricity of every slice against its height. Dashed lines mark the means, and a tinted
    band the heights where a pair of handles was cut out of the wall."""
    for name, wall in walls.items():
        value = getattr(wall, key)
        ax.plot(value, wall.z, color=COLOR[name], linewidth=1, label=NAME[name])
        ax.scatter(value[~wall.keep], wall.z[~wall.keep], s=14, color=GREY, zorder=3)
        ax.axvline(value[wall.keep].mean(), color=COLOR[name], linestyle="--", linewidth=.8)
    for name, wall in walls.items():                           # after the lines, so that the legend lists the band last
        if wall.handles:
            ax.axhspan(*wall.handles, color=COLOR[name], alpha=.12, linewidth=0, label="Handle cut-outs")
    ax.set_xlim(left=0)
    ax.set_xlabel(f"{label}, microns")
    ax.set_ylabel("Height, mm")
    ax.set_title(f"{label} profile")
    ax.legend(fontsize=8)


def distribution(ax, walls, key, label):
    """How the slices are spread over the values of circularity or concentricity."""
    values = {name: getattr(wall, key)[wall.keep] for name, wall in walls.items()}
    bins = np.linspace(0, max(v.max() for v in values.values()), 25)
    for name, value in values.items():
        ax.hist(value, bins=bins, color=COLOR[name], alpha=.6, label=NAME[name])
    ax.set_xlabel(f"{label}, microns")
    ax.set_ylabel("Slices")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title(f"{label} distribution")


def centre_scatter(ax, walls):
    """The centres of the slices seen from above. The circle shows the mean concentricity."""
    turn = np.linspace(0, 2 * np.pi, 181)
    for name, wall in walls.items():
        centre = (wall.centre[wall.keep] - wall.centre[wall.keep].mean(axis=0)) * 1000
        ax.scatter(centre[:, 0], centre[:, 1], s=8, color=COLOR[name], alpha=.7, linewidths=0)
        ax.plot(wall.delta * np.cos(turn), wall.delta * np.sin(turn), color=COLOR[name], linewidth=.8)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x, microns")
    ax.set_ylabel("y, microns")
    ax.set_title("Center scatter")


def centre_against_height(ax, walls):
    """Where the centre of each slice lies, against height: x as a full line and y as a dashed one."""
    for name, wall in walls.items():
        centre = (wall.centre - wall.centre[wall.keep].mean(axis=0)) * 1000
        ax.plot(centre[:, 0], wall.z, color=COLOR[name], linewidth=1, label=f"{NAME[name]}, x")
        ax.plot(centre[:, 1], wall.z, color=COLOR[name], linewidth=1, linestyle="--", label=f"{NAME[name]}, y")
    ax.set_xlabel("Center, microns")
    ax.set_ylabel("Height, mm")
    ax.set_title("Center against height")
    ax.legend(fontsize=7)


# ---------------------------------------------------------------------------------------------------------------
# Page 3

def walls_page(vessel, title):
    walls = vessel["surfaces"]
    fig, axes = plt.subplots(1, len(walls), figsize=PAGE, squeeze=False)
    fig.subplots_adjust(left=.06, right=.97, top=.86, bottom=.09, wspace=.2)
    fig.suptitle(f"{title}: the walls unrolled", x=.06, y=.955, ha="left", fontsize=15)
    fig.text(.06, .895, "Red stands out from the circle of its slice and blue lies inside it. White is wall that is missing or was left out.",
             color=MUTED)
    for ax, (name, wall) in zip(axes[0], walls.items()):
        unrolled_wall(fig, ax, wall, name)
    return fig


def unrolled_wall(fig, ax, wall, name):
    """The wall map: one row per slice, one column per 2 degrees round the wall."""
    limit = max(10, np.ceil(np.nanpercentile(np.abs(wall.map), 98) / 10) * 10)          # colour scale, microns
    edges = np.r_[wall.z[0] - (wall.z[1] - wall.z[0]) / 2, (wall.z[1:] + wall.z[:-1]) / 2, wall.z[-1] + (wall.z[-1] - wall.z[-2]) / 2]
    picture = ax.pcolormesh(np.linspace(-180, 180, wall.map.shape[1] + 1), edges, wall.map,
                            cmap="RdBu_r", vmin=-limit, vmax=limit, rasterized=True)
    if wall.handles:
        for height in wall.handles:
            ax.axhline(height, color="#252b23", linestyle=":", linewidth=.8)           # where the handles were
    ax.grid(False)
    ax.set_xticks(range(-180, 181, 90))
    ax.set_xlabel("Angle round the wall, degrees")
    ax.set_ylabel("Height, mm")
    ax.set_title(NAME[name])
    fig.colorbar(picture, ax=ax, label="microns", shrink=.8, pad=.02)
