"""Checks on walls made by formula, where the right answer is known."""
import os
import struct
import numpy as np
import pytest
import matplotlib
matplotlib.use("Agg")                                                          # figures are drawn without a screen
from vesselmetrics import load_stl, evaluate, analyze_surface, analyze_vessel, report
from vesselmetrics.slices import rotation, _fit_circle
from vesselmetrics.walls import split_surfaces, handle_cutouts, widen_cutouts
from vesselmetrics.classify import REF, affinity, at_size
from vesselmetrics.__main__ import main, which_wall, ICON


def wall(radius, height=40., rows=400, columns=360, centre_x=0.):
    """A wall as a mesh. radius is a function of height z and angle a."""
    z, a = np.meshgrid(np.linspace(0, height, rows), np.linspace(0, 2 * np.pi, columns, endpoint=False), indexing="ij")
    p = np.stack([radius(z, a) * np.cos(a) + centre_x, radius(z, a) * np.sin(a), z], -1)
    q = np.roll(p, -1, 1)                                                      # the next point round the wall
    return np.concatenate([np.stack([p[:-1], q[:-1], p[1:]], 2).reshape(-1, 3, 3),
                           np.stack([q[:-1], q[1:], p[1:]], 2).reshape(-1, 3, 3)])


def round_wall(radius=20.):
    return wall(lambda z, a: radius + 0 * z)


def oval_wall():
    return wall(lambda z, a: 20 + .1 * np.cos(2 * a))                          # 0.1 mm of oval


def angle_of(tri):
    return np.arctan2(tri[:, :, 1].mean(1), tri[:, :, 0].mean(1))


def save_stl(path, tri):
    with open(path, "wb") as file:
        file.write(b"\0" * 80 + struct.pack("<I", len(tri)))
        for t in tri.astype("<f4"):
            file.write(struct.pack("<12fH", 0, 0, 0, *t.ravel(), 0))


def test_circle_fit():
    a = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    radius, x, y, error, wide, widest = _fit_circle(np.column_stack([3 + 5 * np.cos(a), -2 + 5 * np.sin(a)]))
    assert np.allclose([radius, x, y, error, wide], [5, 3, -2, 0, 0], atol=1e-9)


def test_rotation_is_proper():
    m = rotation(.1, .7)
    assert np.allclose(m @ m.T, np.eye(3)) and np.isclose(np.linalg.det(m), 1)


def test_oval_and_tilt_are_recovered():
    assert abs(evaluate(oval_wall()).omega - 100 / np.sqrt(2)) < 1             # rms of 0.1 mm cos(2a), in microns
    tilted = analyze_surface(oval_wall() @ rotation(np.radians(3), .5))
    assert abs(np.degrees(tilted.theta) - 3) < .15 and tilted.delta < 5


def test_the_two_sets_of_rules_treat_a_gap_differently():
    tri = round_wall()
    tri = tri[np.abs(angle_of(tri)) > np.radians(40)]                          # one hole of 80 degrees
    assert len(evaluate(tri).z) == 100
    with pytest.raises(ValueError):
        evaluate(tri, rules="paper")


def test_stl_is_read_and_junk_refused(tmp_path):
    tri = wall(lambda z, a: 20 + 0 * z, rows=5, columns=10).astype("<f4")
    save_stl(tmp_path / "a.stl", tri)
    assert np.allclose(load_stl(tmp_path / "a.stl"), tri)
    with pytest.raises(ValueError):
        load_stl(b"junk")


def with_handle_stubs():
    """An outer wall with two opposite handle cut-outs at heights 15 to 25, and 0.5 mm of handle root left round them."""
    tri = wall(lambda z, a: 20 + .5 * ((np.abs(np.sin(a)) < .5) & (z > 11) & (z < 29)))
    a, z = angle_of(tri), tri[:, :, 2].mean(1)
    return tri[~((np.abs(np.sin(a)) < .3) & (z > 15) & (z < 25))]


def test_handle_cutouts_are_found_and_widened():
    outer, inner = with_handle_stubs(), round_wall(15.) @ rotation(np.radians(2), .3)
    as_cut = analyze_vessel(outer, inner, margin=0)
    low, high = as_cut["surfaces"]["exterior"].handles
    assert abs(low - 15) < 1 and abs(high - 25) < 1 and as_cut["surfaces"]["interior"].handles is None
    assert abs(as_cut["axes"]["angle"] - 2) < .1 and set(as_cut["classification"]) == {"both", "exterior", "interior"}

    cutouts = handle_cutouts(as_cut["surfaces"]["exterior"].z, as_cut["surfaces"]["exterior"].map)
    assert np.allclose(np.sort(np.abs(np.degrees(cutouts["middle"]))), [0, 180], atol=3)
    assert np.allclose(np.degrees(cutouts["half_width"]), np.degrees(np.arcsin(.3)), atol=3)

    widened = analyze_vessel(outer, inner)                                     # the default margin removes the roots
    assert as_cut["surfaces"]["exterior"].omega > 40 and widened["surfaces"]["exterior"].omega < 2
    assert any("handle cut-outs" in note for note in widened["notes"])
    assert len(widen_cutouts(outer, as_cut["surfaces"]["exterior"], cutouts, 8)) < len(outer)


def test_breaks_at_an_end_of_the_wall_are_no_handles():
    def handles(*breaks):
        """The band found on a round wall with two opposite openings between each pair of heights."""
        tri = round_wall()
        a, z = angle_of(tri), tri[:, :, 2].mean(1)
        open_ = [(np.abs(np.sin(a)) < .3) & (z > low) & (z < high) for low, high in breaks]
        return analyze_vessel(tri[~np.any(open_, axis=0)], margin=0)["surfaces"]["exterior"].handles

    assert handles((33, 41)) is None and handles((-1, 7)) is None              # a broken rim, a broken base
    assert np.allclose(handles((15, 21), (30, 41)), (15, 21), atol=1)          # handles below a taller break in the rim
    assert np.allclose(handles((31, 38)), (31, 38), atol=1)                    # handles just below the rim


def test_whole_vessel_is_split_into_its_walls():
    outside, inside = round_wall(20.), round_wall(15.)[:, ::-1]                # the inside faces the axis
    outer, inner = split_surfaces(np.concatenate([outside, inside]))
    assert len(outer) == len(outside) and abs(np.hypot(inner[:, :, 0], inner[:, :, 1]).mean() - 15) < .01
    vessel = analyze_vessel(whole=np.concatenate([outside, inside]))
    assert set(vessel["surfaces"]) == {"exterior", "interior"}


def test_reference_groups():
    assert max(affinity((5, 5, 30), (5, 5, 25))["affinity"].items(), key=lambda item: item[1])[0] == "Machined"
    rough = affinity((5000, 5000, 30), None)                                   # far rougher than any group: not machined
    assert rough["outside"] and rough["affinity"]["Machined"] < .01
    assert abs(sum(affinity(None, (80, 60, 20))["affinity"].values()) - 1) < 1e-9
    for group in REF["classes"].values():                                      # the file agrees with itself
        assert np.allclose(np.log(at_size(group, REF["radius"], REF["radius"])).mean(0), group["mu"], atol=1e-4)


def test_the_groups_are_told_apart_by_how_the_numbers_stand_to_one_another():
    pattern = REF["classes"]["Predynastic"]["points"]
    assert all(point[0] > point[1] and point[2] < point[3] for point in pattern)         # both halves, in every vessel
    logs = [np.log(at_size(group, REF["radius"], REF["radius"])) for group in REF["classes"].values()]
    within = sum((x - x.mean(0)).T @ (x - x.mean(0)) for x in logs) / sum(len(x) - 1 for x in logs)
    assert np.allclose(within, REF["covariance"], atol=1e-4)
    shares = affinity((250, 100, 30), (90, 200, 25))["affinity"]
    assert max(shares, key=shares.get) == "Predynastic"
    turned = affinity((100, 250, 30), (200, 90, 25))["affinity"]                          # the same numbers the other way round
    assert max(turned, key=turned.get) != "Predynastic"


def test_the_same_errors_mean_different_things_at_different_sizes():
    small = affinity((90, 60, 10), (70, 60, 8))["affinity"]                    # ordinary for hand work on a small jar
    large = affinity((90, 60, 80), (70, 60, 70))["affinity"]                   # too good for hand work on a large bowl
    assert max(small, key=small.get) == "Handmade" and small["Machined"] < .3 and large["Machined"] > .8


def test_both_walls_are_drawn_in_one_box():
    vessel = analyze_vessel(round_wall(20.), wall(lambda z, a: 15 + 0 * z, height=20.))      # the inner wall is half as tall
    outer, inner = [ax for ax in report.summary_page(vessel, "pot", []).axes if ax.name == "3d"]
    assert outer.get_xlim() == inner.get_xlim() and outer.get_zlim() == inner.get_zlim()
    assert np.ptp(outer.get_xlim()) > 39 and np.ptp(inner.get_zlim()) > 39


def test_the_icon_comes_with_the_program():
    assert all(os.path.getsize(ICON + kind) > 1000 for kind in (".ico", ".png"))


def test_file_names_tell_the_walls():
    assert which_wall("UC1_exterior.stl") == ("outer", "UC1_interior.stl", "UC1")
    assert which_wall("pot Inner.stl") == ("inner", "pot Outer.stl", "pot")
    assert which_wall("context.stl") is None and which_wall("vessel.stl") is None       # "ext" inside a word does not count


def test_program_saves_the_report(tmp_path, capsys):
    save_stl(tmp_path / "pot_exterior.stl", oval_wall())
    save_stl(tmp_path / "pot_interior.stl", round_wall(15.))
    main([str(tmp_path / "pot_interior.stl"), "--no-show"])                   # the other wall is found beside it
    assert (tmp_path / "pot-report.pdf").stat().st_size > 20_000
    printed = capsys.readouterr().out
    assert "exterior surface" in printed and "interior surface" in printed
