"""Read an STL file, binary or text. Coordinates are kept as stored; the analysis expects millimetres."""
import os
import re
import numpy as np

# One facet of a binary STL: its normal, its three corners, and two unused bytes.
_FACET = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("unused", "<u2")])


def load_stl(path_or_bytes):
    """The triangles of a scan as an array (number of triangles, 3 corners, 3 coordinates)."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        data = bytes(path_or_bytes)
    else:
        with open(os.fspath(path_or_bytes), "rb") as file:
            # In pieces of 16 MB: one very large read from a network drive can fail.
            data = b"".join(iter(lambda: file.read(1 << 24), b""))

    # Binary: an 80-byte header, the number of triangles, then 50 bytes for each.
    if len(data) >= 84:
        count = int(np.frombuffer(data, "<u4", 1, 80)[0])
        if count > 0 and len(data) >= 84 + 50 * count:
            return _finite(np.frombuffer(data, _FACET, count, 84)["corners"].astype(np.float64))

    # Text: "solid", then a line "vertex x y z" for every corner.
    if data[:512].lstrip().lower().startswith(b"solid"):
        number = rb"([-+0-9.eE]+)"
        corners = np.array(re.findall(rb"vertex\s+" + number + rb"\s+" + number + rb"\s+" + number, data), dtype=np.float64)
        if len(corners) and len(corners) % 3 == 0:
            return _finite(corners.reshape(-1, 3, 3))
    raise ValueError("Not a readable STL file")


def _finite(tri):
    """Without the triangles that hold a missing or infinite coordinate."""
    tri = tri[np.isfinite(tri).all(axis=(1, 2))]
    if not len(tri):
        raise ValueError("The STL contains no triangles")
    return tri
