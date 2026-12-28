"""Roundness of scanned vessels: the method of Fomitchev-Zamilov, npj Heritage Science 13, 659 (2025),
ported from the MATLAB code of the paper.

mesh       read an STL file
slices     cut a wall into level slices and fit a circle to each
quality    circularity, concentricity and quality of a wall; the angle between two axes
walls      separate the walls of a whole scan, drop handles, map the wall, widen handle cut-outs
classify   compare a vessel with the reference groups, allowing for its size
analysis   everything about one vessel
report     the figures and the PDF
"""
from .mesh import load_stl
from .quality import evaluate, align, analyze_surface, SurfaceResult
from .analysis import analyze_vessel
__version__ = "1.2.0"
