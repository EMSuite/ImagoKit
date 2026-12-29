# SPDX-License-Identifier: GPL-3.0-only
"""Pins ObjectDetection and SpectrumSpots against tools/noise-limits/reference.py (NumPy, SciPy, scikit-image primitives).

    .venv/bin/python -I -B tools/noise-limits/pins.py
"""
import base64
import json
import pathlib
import sys

import numpy as np
from scipy import ndimage as ndi, stats

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import reference as ref  # noqa: E402

OUT = pathlib.Path(__file__).parents[2] / "Tests/ImagoFiltersTests/Fixtures/noise-limit-pins.json"
rng = np.random.default_rng(20261228)
N = 160
y, x = np.mgrid[:N, :N]


def disc(r, c, radius):
    return ((y - r) ** 2 + (x - c) ** 2 <= radius**2).astype(float)


def needle(r, c, length, width, angle):
    u, v = (x - c) * np.cos(angle) + (y - r) * np.sin(angle), -(x - c) * np.sin(angle) + (y - r) * np.cos(angle)
    return ((abs(u) <= length / 2) & (abs(v) <= width / 2)).astype(float)


def bits(a):
    return base64.b64encode(np.packbits(a.astype(np.uint8)).tobytes()).decode()


def picture(a, gain=12, base=120):
    return np.clip(np.rint(base + gain * a), 0, 255).astype(np.uint8)


g = lambda: rng.normal(size=(N, N))
later = np.random.default_rng(20261229)  # for pictures added later, so the older ones stay as they are
h = lambda: later.normal(size=(N, N))
own = lambda seed: np.random.default_rng(seed).normal(size=(N, N))
two = np.maximum(disc(45, 45, 25), disc(110, 110, 25))
slope = 6 * np.sin(x / 45) + 5 * y / N
scenes = {
    "bright-discs": (picture(3 * np.maximum(disc(50, 50, 14), np.maximum(disc(50, 74, 13), disc(115, 100, 18))) + g()), {}),
    "dark-disc-weak": (picture(-1.2 * disc(80, 70, 25) + g()), {}),
    "dark-needles-uneven": (picture(-5 * np.maximum(needle(50, 60, 60, 7, 0.5), needle(110, 100, 50, 6, 2.0)) + slope + g(), 8), dict(uneven=True)),
    "side-given": (picture(2 * disc(40, 40, 12) - 4 * disc(110, 110, 15) + g()), dict(side=1, sigma=2)),
    "noise": (picture(g()), {}),
    "noiseless": (picture(3 * disc(80, 80, 20)), {}),
    "weak-beside-strong": (picture(20 * disc(80, 50, 8) + 6 * disc(80, 70, 8) + 6 * disc(80, 116, 8) + g(), 6, 60), {}),
    "strong-and-weaker-merged": (picture(20 * disc(80, 60, 8) + 9 * disc(80, 80, 8) + g(), 6, 60), dict(sigma=8)),
    "weak-far-from-strong": (picture(20 * np.maximum(disc(35, 35, 18), disc(120, 40, 18)) + 5 * disc(60, 120, 9) + 14 * disc(125, 120, 4) + h(), 6, 60), {}),
    "weak-far-from-strong, all": (picture(20 * np.maximum(disc(35, 35, 18), disc(120, 40, 18)) + 5 * disc(60, 120, 9) + 14 * disc(125, 120, 4) + h(), 6, 60), dict(least_height=0)),
    # Its weak parts lie below the limit; and faint lines beside two discs, which do not choose the smoothing.
    "faint-disc": (picture(0.7 * disc(80, 70, 10) + own(0), 8, 100), {}),
    "bowl": (picture(3 * disc(60, 70, 9) - 4 * ((y / 80 - 1) ** 2 + (x / 80 - 1) ** 2) + own(1), 8, 120), dict(uneven=True)),
    "wave": (picture(3 * disc(60, 70, 9) + 4 * np.sin(2 * np.pi * x / 142) + own(2), 8, 120), dict(uneven=True)),
    "faint-lines": (picture(np.where(two > 0, 8, 2.0 * (y % 32 < 2)) + own(0), 8, 100), {}),
    "counts": ((rng.poisson(0.4 + 1.6 * disc(80, 80, 24))).astype(np.uint8), {}),
    "hot-pixels": (np.where(rng.random((N, N)) < 0.002, 255, picture(2 * disc(80, 80, 18) + g())).astype(np.uint8), {}),
}
objects = []
for name, (im, options) in scenes.items():
    r = ref.find(im, **options)
    row = dict(name=name, rows=N, columns=N, pixels=base64.b64encode(im.tobytes()).decode(), **{k: options.get(k) for k in ("side", "sigma", "uneven", "least_height")})
    if r:
        parts = ref.separate(r["mask"])
        row["found"] = {k: r[k] for k in ("side", "sigma", "scale", "noise", "limit", "contrast", "sharpness", "weaker")}
        row["found"].update(mask=bits(r["mask"]), parts=int(parts.max()), areas=np.bincount(parts.ravel())[1:].tolist())
    print(name, row.get("found") and {k: v for k, v in row["found"].items() if k != "mask"})
    objects.append(row)

shapes = []
for name, m in {
    "rectangle 40 x 50": needle(80, 80, 50, 40, 0), "rectangle 40 x 80": needle(80, 80, 80, 40, 0), "needle": needle(80, 80, 120, 7, 0.7),
    "rough needle": ndi.gaussian_filter(needle(80, 80, 100, 14, 0.3), 2) + 0.6 * ndi.gaussian_filter(g(), 2) > 0.5,
    "two discs": np.maximum(disc(80, 60, 20), disc(80, 97, 20)), "three discs": np.maximum(np.maximum(disc(60, 60, 15), disc(60, 88, 15)), disc(85, 74, 15)),
}.items():
    parts = ref.separate(m > 0)
    print(name, parts.max())
    shapes.append(dict(name=name, rows=N, columns=N, mask=bits(m > 0), labels=int(parts.max()), areas=np.bincount(parts.ravel())[1:].tolist()))

spectra = []
wave = lambda a, fy, fx: a * np.cos(2 * np.pi * (fy * y + fx * x))
small = np.exp(-((y - 80) ** 2 + (x - 80) ** 2) / (2 * 14**2))
film = np.fft.ifft2(np.fft.fft2(g()) * np.sin(np.pi * 40 * (np.fft.fftfreq(N)[:, None] ** 2 + np.fft.fftfreq(N)[None] ** 2) + 0.4)).real
han = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N)
for name, im, taper in (
    ("lattice", wave(0.25, 0.11, 0.21) + wave(0.2, -0.2, 0.1) + g(), None),
    ("small-particle", (wave(1.6, 0.13, 0.17) + wave(1.2, 0.2, -0.08)) * small + g(), None),
    ("film", film / film.std() + 0.3 * g(), None),
    ("noise", g(), None),
    ("on-axis", h() + wave(0.3, 0, 30 / N) + wave(0.4, 45 / N, 0), None),
    ("on-axis-hann", h() + wave(0.5, 1 / N, 30 / N), han),
    ("line-noise", h() + 1.5 * later.normal(size=(N, 1)) + wave(0.5, 25 / N, 35 / N), None),
    ("grainy", own(0) + 1.5 * np.exp(-((y - 80) ** 2 + (x - 80) ** 2) / 200) * np.cos(2 * np.pi * 25 * x / N), None),
    ("strong-between-bins", own(0) + 4 * np.cos(2 * np.pi * (25.5 * y + 20.5 * x) / N), None),
    ("ramp", g() + 0.03 * x + 0.02 * y + 0.0004 * x * y, None),
    ("astigmatic-film", np.fft.ifft2(np.fft.fft2(g()) * np.sin(np.pi * 16 * ((1.1 * np.fft.fftfreq(N)[:, None]) ** 2 + np.fft.fftfreq(N)[None] ** 2) + 0.4)).real, None),
    ("tapered", wave(0.35, 0.11, 0.21) + g(), han),
    ("wide", (wave(0.3, 0.11, 0.21) + g())[:96], None),
):
    im = picture(im, 25, 128).astype(float)
    t = (taper, taper) if taper is not None else None
    u = im * np.outer(taper, taper) if t else im
    P = np.abs(np.fft.fftshift(np.fft.fft2(u - u.mean()))) ** 2
    s = ref.spots(P, (ref.window_correlation(taper),) * 2 if t else None)
    print(name, [(a, b, r, round(q, 1), f"{p:.1e}") for p, a, b, r, q in s])
    spectra.append(dict(name=name, rows=P.shape[0], columns=P.shape[1], pixels=base64.b64encode(im.astype(np.uint8).tobytes()).decode(), hann=bool(t),
                        spots=[dict(row=a, column=b, radius=r, ratio=q, falseAlarms=p) for p, a, b, r, q in s]))

laws = [dict(x=v, d1=a, d2=b, tail=float(stats.f.sf(v, a, b))) for v in (0.3, 1.0, 3.0, 12.0, 40.0) for a in (2, 10.5, 58) for b in (30.7, 260, 1500)]
measured = [dict(rate=r, area=a, squaredWidth=w, height=min(float(ref.limit(r, a, w)), 1e300)) for r in (0.0004, 0.01, 1.0) for a in (4096, 1e6, 1.6e7) for w in (1.0, 22.2, 5680.0)]
heights = [dict(rate=r, area=a, squaredWidth=w, height=float(ref.limit(r, a, w, False))) for r in (0.0004, 0.01, 1.0) for a in (4096, 1e6, 1.6e7) for w in (1.0, 22.2, 5680.0)]
OUT.write_text(json.dumps(dict(objects=objects, shapes=shapes, spectra=spectra, fLaw=laws, heights=heights, measuredHeights=measured), separators=(",", ":")) + "\n")
print(OUT, OUT.stat().st_size)
