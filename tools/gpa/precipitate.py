#!/usr/bin/env python3
"""A published simulated STEM image with every atom position, as the known strain for GPA and for ImagoColumns.

    python3 -I tools/gpa/precipitate.py MULTEM0101_STEM_output.hspy

Written with numpy 2.5.5, scipy 1.18.1 and h5py 3.16.0. The file is one of E. Christiansen, I. G. Ringdalen, R. Bjorge, C. D. Marioara and R. Holmestad, "Simulated STEM and
HRTEM images of sheared beta'' precipitates", Zenodo, 10.5281/zenodo.3694308, CC BY 4.0 (sha256 below). It holds a MULTEM multislice of a
beta'' precipitate in aluminium at 200 kV, seen along the needle: the matrix around it was relaxed by molecular dynamics, so it is strained,
and the file lists the atoms the image was computed from. This precipitate is the one that was not sheared, so every column is straight.

Writes to Tests/ImagoColumnsTests/Fixtures:
- precipitate-haadf.f32    the annular dark-field image of the last thickness, 200 x 200, float32, little-endian. It covers 32 A of the cell.
- precipitate-truth.json   the scale, all 1600 columns of the 80.64 A cell (x to the right, y down, in A; atomic number), and at the aluminium
                           columns whose eight neighbours lie near their lattice places the distortion [rr, rc, cr, cc], D_ij = du_i / dr_j, in
                           the strained crystal (as GPA has it), against the unstrained lattice of the file: 2.016 A along x and y. It is
                           the least-squares affine map of the eight neighbours. `away` is the distance to the nearest Mg or Si column, in A.
"""
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

SHA256 = "a05050ad9ecbc2c9ee41e6358c36737ab566c46027ab80dfc2d0596f4fcf2fa7"
CELL, STEP = 80.64, 2.016           # A; 40 steps
PIXEL, FIRST = 0.162, 22.275        # A; pixel j lies at FIRST + PIXEL j, in x and in y
OUT = Path(__file__).resolve().parents[2] / "Tests/ImagoColumnsTests/Fixtures"


def columns(atoms):
    """The atoms of one column share their x and y: groups of places nearer than 0.4 A."""
    z, x, y = atoms[:3]
    places, inverse = np.unique(np.round(np.c_[x, y] / 0.05).astype(int), axis=0, return_inverse=True)
    n, label = connected_components(cKDTree(places).sparse_distance_matrix(cKDTree(places), 8), directed=False)
    label = label[inverse.ravel()]
    assert max(np.ptp(x[label == i]) + np.ptp(y[label == i]) for i in range(n)) < 5e-4, "a column is not straight"
    return np.array([(x[label == i].mean(), y[label == i].mean(), z[label == i].mean()) for i in range(n)])


def distortions(p):
    """(rr, rc, cr, cc) per column, NaN where fewer than eight neighbours lie within 0.45 A of their place or the map leaves 0.15 A."""
    ideal = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]) * STEP
    distance, k = cKDTree(p).query((p[:, None] + ideal[None]).reshape(-1, 2))
    distance, k = distance.reshape(-1, 8), k.reshape(-1, 8)
    out = np.full((len(p), 4), np.nan)
    for c in np.flatnonzero((distance < 0.45).all(1)):
        steps = p[k[c]] - p[c]
        f, *_ = np.linalg.lstsq(ideal, steps, rcond=None)
        if np.sqrt(((steps - ideal @ f) ** 2).mean()) < 0.15:
            d = np.eye(2) - np.linalg.inv(f.T)      # in (x, y)
            out[c] = d[1, 1], d[1, 0], d[0, 1], d[0, 0]
    return out


def main():
    source = Path(sys.argv[1])
    assert hashlib.sha256(source.read_bytes()).hexdigest() == SHA256, "another file"
    with h5py.File(source, "r") as f:
        group = f["Experiments/STEM_output"]
        image = group["data"][1, -1]
        c = columns(group["metadata/SimulationParameters/spec_atoms"][:])
    c = c[np.lexsort((c[:, 0], c[:, 1]))]
    p, aluminium = c[:, :2], c[:, 2] == 13
    d = distortions(p)
    away = cKDTree(p[~aluminium]).query(p)[0]
    rows = [{"x": round(x, 5), "y": round(y, 5), "z": int(z)} for x, y, z in c]
    for i in np.flatnonzero(aluminium & np.isfinite(d[:, 0])):
        rows[i].update(away=round(away[i], 3), distortion=[round(v, 6) for v in d[i]])
    image.astype("<f4").tofile(OUT / "precipitate-haadf.f32")
    truth = {"source": "E. Christiansen et al., Zenodo, 10.5281/zenodo.3694308, MULTEM0101_STEM_output.hspy, CC BY 4.0; changed: see tools/gpa/precipitate.py", "width": image.shape[1], "height": image.shape[0],
             "pixel": PIXEL, "first": FIRST, "cell": CELL, "step": STEP}
    body = ",\n".join(json.dumps(r, separators=(",", ":")) for r in rows)
    (OUT / "precipitate-truth.json").write_text(json.dumps(truth, separators=(",", ":"))[:-1] + ',"columns":[\n' + body + "\n]}\n")
    print(len(rows), "columns,", sum("distortion" in r for r in rows), "with a distortion, largest",
          max(max(map(abs, r["distortion"])) for r in rows if "distortion" in r))


main()
