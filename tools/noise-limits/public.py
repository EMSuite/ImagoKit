# SPDX-License-Identifier: GPL-3.0-only
"""Counts what reference.py finds on public pictures with hand outlines, and in noise ("Noise limits on public pictures", docs/parity.md).

    .venv/bin/python -B tools/noise-limits/public.py particles <folder>   # hits, found, false; needs h5py and tifffile
    .venv/bin/python -B tools/noise-limits/public.py spots <folder>       # spots on and off the crystal's rings
    .venv/bin/python -B tools/noise-limits/public.py noise                # pictures of noise with a find, at a stated 5 in 100

<folder> holds the files of Zenodo 8201849 (the *_Images.h5 and *_Labels.h5 named below) and, unpacked, Datasets.zip of Zenodo 4563942.
"""
import os
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import reference as ref  # noqa: E402

FOLDER = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else ".")
GOLD, CDSE = (0.2355, 0.2039, 0.1442, 0.1230, 0.1177), (0.3724, 0.3505, 0.3288, 0.2552, 0.2150, 0.1979, 0.1860, 0.1833, 0.1798)
# file, nm a pixel, spacings in nm
HRTEM = {
    "Au 5 nm 205kx": ("Au_5nm_205kx_420e_Std_UTC_FFCorr_Team05", 0.033, GOLD), "Au 5 nm 80 e": ("Au_5nm_330kx_80e_Std_UTC_FFCorr_Team05", 0.02, GOLD),
    "Au 2.2 nm": ("Au_2p2nm_330kx_423e_Std_UTC_FFCorr_Team05", 0.02, GOLD), "Au 10 nm": ("Au_10nm_330kx_425e_Std_UTC_FFCorr_Team05", 0.02, GOLD),
    "CdSe 5 nm": ("CdSe_5nm_330kx_421e_Std_UTC_FFCorr_Team05", 0.02, CDSE),
}


def outlines(mask, least):
    lab = label(mask, connectivity=1)
    keep = np.bincount(lab.ravel()) >= least
    keep[0] = False
    return (np.cumsum(keep) * keep)[lab]


def hrtem(name, count, seed=0, without=()):
    import h5py
    with h5py.File(FOLDER / f"{name}_Images.h5") as a, h5py.File(FOLDER / f"{name}_Labels.h5") as b:
        images, labels = a["images"], b["labels"]
        chosen = np.sort(np.random.default_rng(seed).choice(len(images), min(count, len(images)), replace=False))
        return {int(i): (np.asarray(images[i], np.float32).squeeze(), outlines(np.asarray(labels[i]).squeeze() > 0.5, 200), -1)
                for i in chosen if i not in without}


def titania():
    import tifffile
    masks = sorted(FOLDER.glob("**/TiO2_Masks_Manual_4connected/*_m.tif"))
    out = []
    for m in masks[1::2] + masks[32::2]:  # the first 16 even ones were used to work the method out
        picture = next(FOLDER.glob(f"**/SEM/{m.name[:-6]}.tif"))
        out.append((tifffile.imread(picture)[:700].astype(np.float32), outlines(tifffile.imread(m)[:700] > 0, 20), 1))
    return out


def count_particles(case):
    im, truth, side = case
    best = ref.find(im)
    found = ref.separate(best["mask"]) if best else np.zeros(im.shape, int)
    both = np.histogram2d(truth.ravel(), found.ravel(), bins=[np.arange(truth.max() + 2) - 0.5, np.arange(found.max() + 2) - 0.5])[0]
    a, b, shared = both.sum(1)[1:, None], both.sum(0)[None, 1:], both[1:, 1:]
    hits = int((shared / np.maximum(a + b - shared, 1) > 0.5).sum()) if shared.size else 0
    false = int((shared.sum(0) < 0.5 * b.ravel()).sum())
    right = best["side"] * side if best else 0
    return truth.max(), hits, found.max(), false, right > 0, right < 0, right == 0


def particles(pool):
    sets = {}
    for name, (file, _, _) in HRTEM.items():
        seen = hrtem(file, 24)
        sets[f"{name}, seen"] = list(seen.values())
        if not name.startswith("CdSe"):
            sets[f"{name}, new"] = list(hrtem(file, 48, seed=1, without=seen).values())[:24]
    sem = titania()
    sets["TiO2, seen"], sets["TiO2, new"] = sem[:16], sem[16:20]
    sets["TiO2, last"] = sem[20:]
    print("particles, hits, found, false, side right, wrong, nothing found")
    for name, cases in sets.items():
        print(f"{name}, {len(cases)} pictures:", *np.sum(list(pool.map(count_particles, cases)), 0), flush=True)


def power(im, window=None):
    im = im - im.mean()
    if window is not None:
        im = im * np.outer(window, window)
    return np.abs(np.fft.fftshift(np.fft.fft2(im))) ** 2


def count_spots(case):
    im, pixel, spacings = case
    n = im.shape[0]
    rings = n * pixel / np.array(spacings)
    on = [bool((abs(np.hypot(s[1] - n // 2, s[2] - n // 2) - rings) <= np.maximum(2, 0.03 * rings)).any()) for s in ref.spots(power(im))]
    return sum(on), len(on) - sum(on)


def spots(pool):
    for name, (file, pixel, spacings) in HRTEM.items():
        cases = [(im, pixel, spacings) for im, _, _ in hrtem(file, 48).values()]
        print(f"{name}, {len(cases)} pictures: on a ring, off:", *np.sum(list(pool.map(count_spots, cases)), 0), flush=True)


def noise_picture(kind, seed, n):
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(n, n))
    y, x = np.mgrid[:n, :n] / n
    f = np.fft.fftfreq(n)
    if kind == "film":
        wave = np.sin(np.pi * 40 * ((1.05 * f[:, None]) ** 2 + f[None] ** 2) + 0.4)
        return np.fft.ifft2(np.fft.fft2(g) * wave).real + 0.3 * rng.normal(size=(n, n))
    return {"white": lambda: g, "correlated": lambda: ndi.gaussian_filter(g, 1.5, mode="wrap"), "clipped": lambda: np.maximum(g, 0),
            "rounded": lambda: np.rint(g), "0.1 counts": lambda: rng.poisson(0.1, (n, n)), "1 count": lambda: rng.poisson(1, (n, n)),
            "ramp": lambda: g + 5 * x, "bowl": lambda: g - 12 * ((y - 0.4) ** 2 + (x - 0.4) ** 2),
            "scan lines": lambda: g + rng.normal(size=(n, 1)), "vignette": lambda: rng.poisson(900 * (1 - 0.1 * ((2 * y - 1) ** 2 + (2 * x - 1) ** 2)))}[kind]().astype(float)


def has_object(case):
    return ref.find(noise_picture(*case[:3]).astype(np.float32), rate=0.05, uneven=case[3]) is not None


def has_spot(case):
    kind, seed, n, hann = case
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n) if hann else None
    c = ref.window_correlation(w) if hann else None
    return len(ref.spots(power(noise_picture(kind, seed, n), w), (c, c) if hann else None, rate=0.05)) > 0


def noise(pool, count=200):
    for kind in ("white", "correlated", "clipped", "rounded", "0.1 counts", "1 count"):
        print(f"objects, {kind}: {sum(pool.map(has_object, [(kind, s, 128, False) for s in range(count)], chunksize=8))} of {count}", flush=True)
    for kind in ("white", "ramp", "bowl", "vignette", "scan lines"):
        print(f"objects, uneven background, {kind}: {sum(pool.map(has_object, [(kind, s, 256, True) for s in range(count)], chunksize=8))} of {count}", flush=True)
    for hann, kinds in ((False, ("white", "correlated", "1 count", "ramp", "bowl", "film")), (True, ("white", "correlated", "1 count", "film"))):
        for kind in kinds:
            n = sum(pool.map(has_spot, [(kind, s, 256, hann) for s in range(count)], chunksize=8))
            print(f"spots, {kind}, {'Hann' if hann else 'no'} window: {n} of {count}", flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        {"particles": particles, "spots": spots, "noise": noise}[sys.argv[1]](pool)
