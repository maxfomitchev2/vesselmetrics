# Vesselmetrics

Measures how round a scanned vessel is. Give it an STL scan: it prints the numbers, shows the figures and saves a three-page PDF report beside the scan. It is a Python port of the MATLAB code behind [npj Heritage Science 13, 659 (2025)](https://doi.org/10.1038/s40494-025-02196-7).

## Run

On Windows, double-click `Vesselmetrics.cmd` and choose the scan, or drop an STL file on it. A shortcut to that file can carry the icon of the program, `vesselmetrics/icon.ico`, when the icon is on a local disk: Windows does not show a shortcut icon kept on a network drive. From a command line:

    pip install -r requirements.txt
    python -m vesselmetrics                          choose the scan in a window
    python -m vesselmetrics vessel.stl               the whole vessel in one file
    python -m vesselmetrics UC15682_exterior.stl     one wall; UC15682_interior.stl beside it is used as well
    python -m vesselmetrics outer.stl inner.stl      the two walls

The vessel axis should point up (along z) and the scan should be in millimetres; `--units inch` converts. For publication values, give the outer and inner wall as separate files, with the handles cut out of the outer wall. `python -m vesselmetrics -h` lists the options.

## What it measures

The wall is tilted until it is most regular and cut into 100 level slices. A circle is fitted to each slice.

- **Circularity**: how far a slice departs from its circle (root mean square), averaged over the slices.
- **Concentricity**: how far the centre of a slice lies from the mean centre, averaged over the slices.
- **Quality**: circularity plus concentricity. All three are in micrometres, and lower is better.
- **Angle between the axes** of the outer and the inner wall.
- **Reference groups**: how well the vessel fits three groups of the catalog, at its own size. *Machined* and *Handmade* are pieces of known make. The *Predynastic pattern* is a way of making and not a date: the outside is better centered than round, and the inside is rounder than centered. A lathe errs by about the same amount on any piece, while hand work errs more on a larger one, so each group is scaled to the radius of the vessel before the comparison. With each vessel left out of its own group, the highest share names the right group for 26 of 29 machined, 26 of 27 handmade and all 21 vessels of the pattern; the last were chosen by the pattern, so that figure flatters. A highest share near half is a close call. The match shows resemblance and does not prove how or when a vessel was made.

The numbers follow the paper. The comparison with the groups has allowed for size since version 1.1, and its groups are the catalog vessels as measured by this program, so the shares differ from those printed in the paper. Since version 1.2 the four numbers are judged together, and the third group is defined by its pattern. On scancivilization.com a vessel that belongs to a group is compared with that vessel left out, so its shares there differ a little from those printed here.

The default rules reproduce the original MATLAB reports. `--rules paper` follows the Methods text of the paper, which differs in two details explained at the top of `vesselmetrics/quality.py`.

## Handle cut-outs

Handles are cut out of the outer wall before the analysis. A tight cut leaves the root of the handle standing proud of the body, and this is measured as poor roundness. The program therefore leaves out the wall within 8 mm of each cut-out, and says so in the report. An opening is widened to 43° either side of its middle at most, so that half of the circumference is always left to measure. `--handle-margin 0` measures the wall exactly as it was cut, which reproduces the values of the paper.

## Use from Python

    from vesselmetrics import load_stl, analyze_vessel
    vessel = analyze_vessel(load_stl("outer.stl"), load_stl("inner.stl"))
    outer = vessel["surfaces"]["exterior"]
    print(outer.omega, outer.delta, outer.q)        # circularity, concentricity, quality

## The code

| File | What it does |
|---|---|
| `mesh.py` | reads an STL file |
| `slices.py` | cuts a wall into level slices and fits a circle to each |
| `quality.py` | circularity, concentricity and quality of a wall; the angle between two axes |
| `walls.py` | separates the walls of a whole scan, drops handles, maps the wall, widens handle cut-outs |
| `classify.py`, `classes.json` | the reference groups, and how a vessel of a given size compares with them |
| `analysis.py` | everything about one vessel |
| `report.py` | the figures and the PDF |
| `__main__.py` | the program you run |
| `icon.ico`, `icon.png` | its icon |

Tests: `pip install pytest`, then `python -m pytest tests`.

## Data

The scans are on Zenodo under CC BY 4.0:

- Petrie-0525: https://doi.org/10.5281/zenodo.24487860
- Petrie-1225: https://doi.org/10.5281/zenodo.24487867
- Manchester: https://doi.org/10.5281/zenodo.24487873
- Maximus Energy: https://doi.org/10.5281/zenodo.24487877
- Modern Reference: https://doi.org/10.5281/zenodo.24487885

## Cite

Fomitchev-Zamilov, M. A metrological method for manufacturing quality assessment and classification of ancient Egyptian stone vessels. npj Heritage Science 13, 659 (2025). https://doi.org/10.1038/s40494-025-02196-7

## License

MIT, see `LICENSE`.
