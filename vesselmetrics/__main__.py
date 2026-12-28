"""Measure one scanned vessel, show the report and save it.

  python -m vesselmetrics                          choose the scan in a window
  python -m vesselmetrics vessel.stl               the whole vessel in one file
  python -m vesselmetrics UC15682_exterior.stl     one wall; UC15682_interior.stl beside it is used as well
  python -m vesselmetrics outer.stl inner.stl      the two walls

The vessel axis should point up (along z). The report is saved beside the scan as NAME-report.pdf.
For publication values, give the outer and inner wall as separate files.
"""
import argparse
import os
import re
import sys
import numpy as np

# Words in a file name that tell which wall the file holds: (outer, inner).
WALL_WORDS = [("exterior", "interior"), ("outer", "inner"), ("outside", "inside"), ("ext", "int")]
# The icon of the program, a jar of rose granite: icon.ico for Windows and icon.png for the rest.
ICON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icon")


def choose_files():
    """Ask for the scan in a file window."""
    import tkinter
    from tkinter import filedialog
    window = tkinter.Tk()
    window.withdraw()
    files = filedialog.askopenfilenames(title="Choose the scan: the whole vessel, one wall, or both walls",
                                        filetypes=[("STL scans", "*.stl"), ("All files", "*.*")])
    window.destroy()
    return list(files)


def screen_size():
    """Width and height of the screen, in pixels."""
    import tkinter
    window = tkinter.Tk()
    window.withdraw()
    size = window.winfo_screenwidth(), window.winfo_screenheight()
    window.destroy()
    return size


def window_plan(page, screen):
    """How to show the pages: dots per inch of the windows, and where the top left corner of each one goes.

    The windows show the pages smaller than they print, so that two fit side by side. On a very small screen
    that would make the text unreadable, and each page then gets the width of the screen.
    """
    wide, high = screen
    across = 2 if wide >= 1700 else 1
    dpi = min((wide / across - 30) / page[0], (high - 160) / page[1], 100)
    window_height = page[1] * dpi + 90                         # with the title bar and the toolbar
    lower = min(window_height, max(high - window_height - 40, 40))      # where a second row starts
    return dpi, [(int(i % across * wide / across), int(i // across * lower)) for i in range(3)]


def move_window(figure, x, y):
    window = figure.canvas.manager.window
    if hasattr(window, "wm_geometry"):                         # Tk windows
        window.wm_geometry(f"+{x}+{y}")
    elif hasattr(window, "move"):                              # Qt windows
        window.move(x, y)


def set_icon(figure):
    """Put the icon of the program on the window of a figure, in place of that of the plotting library."""
    window = figure.canvas.manager.window
    if hasattr(window, "setWindowIcon"):                       # Qt windows
        from matplotlib.backends.qt_compat import QtGui
        window.setWindowIcon(QtGui.QIcon(ICON + ".png"))
    elif hasattr(window, "wm_iconbitmap") and os.name == "nt":      # Tk windows on Windows
        window.wm_iconbitmap(ICON + ".ico")
    elif hasattr(window, "wm_iconphoto"):                      # Tk windows elsewhere
        import tkinter
        window.icon = tkinter.PhotoImage(master=window, file=ICON + ".png")    # kept on the window, or Tk forgets it
        window.wm_iconphoto(False, window.icon)


def which_wall(path):
    """Which wall a file holds, judged by its name.

    Returns "outer" or "inner", the name of the same file for the other wall, and the name of the vessel.
    None when the name tells of neither wall.
    """
    name = os.path.basename(path)
    for outer_word, inner_word in WALL_WORDS:
        for wall, word, other in (("outer", outer_word, inner_word), ("inner", inner_word, outer_word)):
            found = re.search(rf"(?<![a-z]){word}(?![a-z])", name, re.IGNORECASE)
            if found:
                written = found.group()
                other = other.upper() if written.isupper() else other.capitalize() if written[0].isupper() else other
                partner = os.path.join(os.path.dirname(path), name[:found.start()] + other + name[found.end():])
                vessel = os.path.splitext(name[:found.start()] + name[found.end():])[0].strip(" _-.")
                return wall, partner, vessel
    return None


def sort_out(files):
    """Decide what the given files are. Returns the files of the outer wall, inner wall and whole vessel, and a title."""
    told = [which_wall(f) for f in files]
    if len(files) == 1:
        if told[0] is None:                                    # nothing in the name: the whole vessel
            return None, None, files[0], os.path.splitext(os.path.basename(files[0]))[0]
        wall, partner, vessel = told[0]
        partner = partner if os.path.exists(partner) else None
        outer, inner = (files[0], partner) if wall == "outer" else (partner, files[0])
        return outer, inner, None, vessel
    if told[0] and told[1] and told[0][0] != told[1][0]:       # the names tell the two walls apart
        outer, inner = files if told[0][0] == "outer" else files[::-1]
        return outer, inner, None, told[0][2]
    stems = [os.path.splitext(os.path.basename(f))[0] for f in files]
    return files[0], files[1], None, os.path.commonprefix(stems).strip(" _-.") or stems[0]


def main(arguments=None):
    from . import __version__
    from .analysis import analyze_vessel, HANDLE_MARGIN
    from .classify import LABEL
    from .mesh import load_stl
    parser = argparse.ArgumentParser(prog="vesselmetrics", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scan", nargs="*", help="one or two STL files (see above)")
    parser.add_argument("--units", choices=["mm", "inch"], default="mm", help="units of the scan (default mm)")
    parser.add_argument("--rules", choices=["matlab", "paper"], default="matlab",
                        help="matlab: as in the original reports (default); paper: as written in the published Methods")
    parser.add_argument("--handle-margin", type=float, default=HANDLE_MARGIN, metavar="MM",
                        help=f"wall left out round handle cut-outs, mm (default {HANDLE_MARGIN:g}; 0 measures the wall as it was cut)")
    parser.add_argument("--out", metavar="FOLDER", help="where to save the report (default: beside the scan)")
    parser.add_argument("--no-show", action="store_true", help="save the report without showing it")
    options = parser.parse_args(arguments)
    files = options.scan or choose_files()
    if not files:
        return
    if len(files) > 2:
        parser.error("give one or two STL files")
    outer_file, inner_file, whole_file, title = sort_out(files)
    used = [os.path.basename(f) for f in (outer_file, inner_file, whole_file) if f]

    def read(path):
        if path is None:
            return None
        print(f"Reading {os.path.basename(path)}", flush=True)
        return load_stl(path)

    outer, inner, whole = read(outer_file), read(inner_file), read(whole_file)
    if outer is not None and inner is not None and np.ptp(outer[:, :, 0]) < np.ptp(inner[:, :, 0]):
        outer, inner = inner, outer                            # whatever the names say, the wider wall is the outer one
    print("Measuring. The first run takes a minute longer, while the program compiles its fast parts.", flush=True)
    vessel = analyze_vessel(outer, inner, whole, options.units, options.rules, margin=options.handle_margin)

    print(f"\n{title}\n{'microns':16s}{'circularity':>12s}{'concentricity':>15s}{'quality':>10s}")
    for name, wall in vessel["surfaces"].items():
        print(f"{name + ' surface':16s}{wall.omega:12.1f}{wall.delta:15.1f}{wall.q:10.1f}")
    if vessel["axes"]:
        print(f"angle between the outer and inner axes: {vessel['axes']['angle']:.2f} degrees")
    print("most like:", ", ".join(f"{LABEL[name]} {share:.0%}" for name, share in vessel["classification"]["both"]["affinity"].items()))
    for note in vessel["notes"]:
        print("note:", note)

    if options.no_show:
        import matplotlib
        matplotlib.use("Agg")                                  # draws to files only, so no screen is needed
    elif os.name == "nt":                                      # the taskbar then shows the icon of the windows, not that of Python
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("vesselmetrics")
    from . import report
    import matplotlib.pyplot as plt
    if not options.no_show:
        dpi, corners = window_plan(report.PAGE, screen_size())
        plt.rcParams["figure.dpi"] = dpi                       # sets the size of the windows; the PDF is not affected
    folder = options.out or os.path.dirname(os.path.abspath(files[0]))
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, title + "-report.pdf")
    pages = report.save(vessel, path, title, used + [f"vesselmetrics {__version__}"])
    print("report saved:", path, flush=True)
    if not options.no_show:
        for page, corner in zip(pages, corners):
            move_window(page, *corner)
            set_icon(page)
        plt.show()                                             # returns when the windows are closed
    plt.close("all")


if __name__ == "__main__":
    try:
        main()
    except ValueError as problem:                              # an unreadable file or an unmeasurable scan
        sys.exit(f"Could not measure the scan. {problem}")
