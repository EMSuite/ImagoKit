#!/usr/bin/env python3
"""Atomap 0.4.2 pins for ImagoColumns, run the way Atomap's users run it (its introduction tutorial).

    python -I -B tools/columns/pins.py <atomap_demos>

in an environment of its own: `pip install atomap==0.4.2 hyperspy==2.6.0 numpy==2.5.5 scipy==1.18.1 scikit-image==0.26.0
scikit-learn==1.10.0`. <atomap_demos> is a clone of https://gitlab.com/atomap/atomap_demos at commit
394e0b66908bd4ea31b27cb1a459124b8bb90de0 (GPL-3.0), which holds the public images. Takes about 15 s.

Writes to Tests/ImagoColumnsTests/Fixtures one JSON file per case and the images beside them (raw little-endian pixels):
- sto     public: SrTiO3 [100], annular dark field, a 224 x 224 crop (uint16). Finding, centre of mass, Gaussian fits, planes.
- film    public: the tutorial's (La,Sr)MnO3/LaFeO3 film on SrTiO3 (111), 200 x 200 crops of the dark-field and the bright-field image (float32).
          The tutorial's chain: the A columns from the dark field, then A, B and oxygen in 1 / bright field, each fitted after the stronger
          ones were subtracted.
- retry   made up: a few weak columns and many places that hold only noise, where fits are rejected, tried again and given up;
          both kinds of mask.
- negative made up: columns on a sloping ground that runs below 0 (Atomap's fix_negative_values), refined twice in a row, which starts the second
          fit from the first.
- pairs   made up: Atomap's dumbbell signal, two columns fitted at once.
- polar   made up: Atomap's film with a shifted B sublattice, positions only."""
import json
import logging
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
from importlib.metadata import version

import atomap.api as am
from atomap.atom_lattice import Dumbbell_Lattice
import atomap.tools as at
import hyperspy.api as hs

VERSIONS = {n.replace("-", "_"): version(n) for n in ("atomap", "numpy", "scipy", "scikit-image", "scikit-learn")}
assert VERSIONS == dict(atomap="0.4.2", numpy="2.5.5", scipy="1.18.1", scikit_image="0.26.0", scikit_learn="1.10.0"), VERSIONS
DEMOS = Path(sys.argv[1])
OUT = Path(__file__).resolve().parents[2] / "Tests/ImagoColumnsTests/Fixtures"
OUT.mkdir(parents=True, exist_ok=True)


def numbers(v):
    return [float(f"{float(x):.13g}") for x in v]


def pixels(name, a, dtype):
    a.astype(dtype).tofile(OUT / name)
    return dict(file=name, width=a.shape[1], height=a.shape[0])


def positions(p):
    p = np.asarray(p, dtype=float).reshape(-1, 2)
    return dict(x=numbers(p[:, 0]), y=numbers(p[:, 1]))


def fitted(atoms):
    return dict(x=numbers(a.pixel_x for a in atoms), y=numbers(a.pixel_y for a in atoms), sigmaX=numbers(a.sigma_x for a in atoms),
                sigmaY=numbers(a.sigma_y for a in atoms), rotation=numbers(a.rotation for a in atoms),
                volume=numbers(a.amplitude_gaussian for a in atoms))


def refine(image, start, negative=False, com={}, gauss={}):
    s = am.Sublattice(start, image=image, fix_negative_values=negative)
    s.find_nearest_neighbors()
    s.refine_atom_positions_using_center_of_mass(show_progressbar=False, **com)
    centred = positions(s.atom_positions)
    s.refine_atom_positions_using_2d_gaussian(show_progressbar=False, **gauss)
    return s, dict(start=positions(start), centred=centred, fitted=fitted(s.atom_list))


def directions(s):
    s.construct_zone_axes()
    index = {id(a): i for i, a in enumerate(s.atom_list)}
    out = []
    for v in s.zones_axis_average_distances:
        distance = s.get_monolayer_distance_list_from_zone_vector(v)
        out.append(dict(vector=numbers(v), planes=[[index[id(a)] for a in p.atom_list] for p in s.atom_planes_by_zone_vector[v]],
                        between=positions(s.find_missing_atoms_from_zone_vector(v)), planeDistances=numbers(distance[2])))
    return out


def write(name, **case):
    (OUT / f"{name}-pins.json").write_text(json.dumps(dict(versions=VERSIONS, **case), separators=(",", ":")) + "\n")


def load(name):
    return hs.load(DEMOS / name, reader="HSPY").data


# sto
image = load("scripts/srtio3_100.hspy")[100:324, 120:344]
assert image.dtype == np.uint16
signal = hs.signals.Signal2D(image.astype("float32"))
start = am.get_atom_positions(signal, separation=13)
levelled = am.get_atom_positions(signal.deepcopy(), separation=13, subtract_background=True)
s, pins = refine(signal.data, start)
write("sto", image=pixels("sto-adf.u16", image, "<u2"), separation=13,
      counts=[len(am.get_atom_positions(signal, separation=n)) for n in range(2, 31)], levelled=positions(levelled), **pins,
      directions=directions(s))

# film
region = np.s_[40:240, 60:260]
adf, abf = (load(f"{n}_image.hspy")[region].astype("<f4") for n in ("ADF", "ABF"))
start = am.get_atom_positions(hs.signals.Signal2D(adf), separation=12)
dark, darkPins = refine(adf, start)
# In 64 bit from the 32-bit pixels, times the smallest pixel: the scale ImagoColumns uses. A Gaussian's volume follows it, nothing else does.
bright = float(abf.min()) / abf.astype("float64")
A, Apins = refine(bright, dark.atom_positions)
A.construct_zone_axes()
withoutA = at.remove_atoms_from_image_using_2d_gaussian(A.image, A, show_progressbar=False)
B, Bpins = refine(withoutA, A.find_missing_atoms_from_zone_vector(A.zones_axis_average_distances[1]), negative=True)
B.construct_zone_axes()
withoutB = at.remove_atoms_from_image_using_2d_gaussian(B.image, B, show_progressbar=False)
O, Opins = refine(withoutB, B.find_missing_atoms_from_zone_vector(B.zones_axis_average_distances[0]), negative=True)
write("film", adf=pixels("film-adf.f32", adf, "<f4"), abf=pixels("film-abf.f32", abf, "<f4"), separation=12, dark=darkPins, A=Apins, B=Bpins, O=Opins,
      withoutA=numbers(withoutA[::9, ::9].ravel()))

# retry
rng = np.random.Generator(np.random.PCG64(3))
rows, columns = np.mgrid[0:150, 0:170]
image = np.zeros((150, 170))
lattice = [(x + 0.3, y - 0.2) for y in range(8, 146, 13) for x in range(9, 166, 13)]
for k, (x, y) in enumerate(lattice):
    if x < 60:
        image += (k % 7) * np.exp(-((columns - x) ** 2 / 14 + (rows - y) ** 2 / 9))
image = np.clip(np.round(100 + 4 * image + rng.normal(0, 3, image.shape)), 0, 255)
start = np.round(np.array(lattice) + rng.normal(0, 3, (len(lattice), 2)))
_, fraction = refine(image.astype("float32"), start)
_, radius = refine(image.astype("float32"), start, com=dict(mask_radius=3.0), gauss=dict(mask_radius=3.5))
write("retry", image=pixels("retry.u8", image, "u1"), fraction=fraction, radius=radius)

# negative
rng = np.random.Generator(np.random.PCG64(11))
rows, columns = np.mgrid[0:100, 0:110]
lattice = [(x + 0.2, y + 0.4) for y in range(12, 95, 15) for x in range(11, 105, 15)]
image = -40 + 0.3 * columns + 0.2 * rows + rng.normal(0, 1.5, (100, 110))
for x, y in lattice:
    image += 45 * np.exp(-((columns - x) ** 2 / 20 + (rows - y) ** 2 / 14))
image = image.astype("<f4")
s, once = refine(image, np.round(np.array(lattice)), negative=True)
s.refine_atom_positions_using_center_of_mass(show_progressbar=False)
s.refine_atom_positions_using_2d_gaussian(show_progressbar=False)
write("negative", image=pixels("negative.f32", image, "<f4"), once=once, twice=fitted(s.atom_list))

# pairs
np.random.seed(5)       # Atomap's dummy data draw their noise from the global generator
signal = am.dummy_data.get_dumbbell_heterostructure_signal()
pairs = am.dummy_data.get_dumbbell_heterostructure_dumbbell_lattice()
image = np.round(signal.data / signal.data.max() * 65535)[:200, :200]
inside = [i for i, a in enumerate(pairs.sublattice_list[0].atom_list)
          if all(12 < v < 188 for t in (a, pairs.sublattice_list[1].atom_list[i]) for v in (t.pixel_x, t.pixel_y))]
rng = np.random.Generator(np.random.PCG64(7))
starts = [np.array([[s.atom_list[i].pixel_x, s.atom_list[i].pixel_y] for i in inside]) + rng.uniform(-1, 1, (len(inside), 2))
          for s in pairs.sublattice_list]
lattice = Dumbbell_Lattice(image=image, sublattice_list=[am.Sublattice(p, image=image) for p in starts])
for s in lattice.sublattice_list:
    s.find_nearest_neighbors()
lattice.refine_position_gaussian(show_progressbar=False, percent_to_nn=0.4)
byRadius = Dumbbell_Lattice(image=image, sublattice_list=[am.Sublattice(p, image=image) for p in starts])
byRadius.refine_position_gaussian(show_progressbar=False, mask_radius=5)
write("pairs", image=pixels("pairs.u16", image, "<u2"), start=[positions(p) for p in starts],
      fraction=[fitted(s.atom_list) for s in lattice.sublattice_list], radius=[fitted(s.atom_list) for s in byRadius.sublattice_list])

# polar
film = am.dummy_data.get_polarization_film_atom_lattice()
A, B = film.sublattice_list
A.construct_zone_axes()
za, zb = A.zones_axis_average_distances[:2]
shift = np.array(A.get_polarization_from_second_sublattice(za, zb, B).metadata.vector_list)
write("polar", columns=positions(A.atom_positions), others=positions(B.atom_positions), a=numbers(za), b=numbers(zb),
      cell=positions(shift[:, :2]), vector=positions(shift[:, 2:4]))

for f in sorted(OUT.iterdir()):
    print(f.name, f.stat().st_size)
