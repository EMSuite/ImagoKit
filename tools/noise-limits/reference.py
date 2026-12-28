# SPDX-License-Identifier: GPL-3.0-only
"""NumPy/SciPy reading of ImagoFilters' ObjectDetection and SpectrumSpots, for the fixtures and for trying the methods on pictures.

No Python package has these two methods whole; this file is a second, independent writing of them on SciPy's primitives.
The noise limits: a smooth Gaussian field's expected number of maxima (Worsley et al. 1992, J. Cereb. Blood Flow Metab. 12, 900;
Friston et al. 1994, Hum. Brain Mapp. 1, 210) for objects, and the exponential law of a noise bin's power (F law of a ratio of
two means) for spectrum spots. Both are divided by the number of tries, so the stated rate is per picture."""
import math
import numpy as np
from scipy import ndimage as ndi, optimize, stats
from skimage.filters import apply_hysteresis_threshold
from skimage.measure import label
from skimage.segmentation import watershed

SMOOTHINGS = (1, 2, 4, 8, 16, 32)
OUTLINES = (0.5, 0.7, 1, 1.4, 2, 2.8, 4, 5.7, 8, 11.3, 16, 22.6)
SAMPLES = 1 << 18
KEPT = 1 - 2 * math.exp(-0.5) / math.sqrt(2 * math.pi) / math.erf(1 / math.sqrt(2))  # variance of a normal law cut at one sigma


def thinned(x):
    """At most SAMPLES values, evenly taken: enough for a level, and the cost of a large picture stays bounded. The step is odd, so
    it does not keep to the same columns of a picture 2^n wide."""
    x = x.ravel()
    return x[:: -(-x.size // SAMPLES) | 1] if x.size > SAMPLES else x


def level(values):
    """Mean and standard deviation of the background: a normal law cut at one sigma on both sides, by its two moments."""
    x = thinned(values).astype(float)
    m = float(np.median(x))
    s = 1.4826 * float(np.median(np.abs(x - m)))
    if s == 0:
        s = float(x.std())
    for _ in range(200):
        y = x[np.abs(x - m) < s]
        if y.size < 16:
            break
        s1, m1 = math.sqrt(float(y.var()) / KEPT), float(y.mean())
        done = abs(m1 - m) + abs(s1 - s) <= 1e-4 * s
        m, s = m1, s1
        if done or s == 0:
            break
    return m, s


def noise(e):
    """Background level, noise and the squared full width at half maximum of the noise's correlation."""
    m, s = level(e)
    if s == 0:
        return m, 0.0, 1.0
    gy, gx = np.diff(e, axis=0)[:, :-1], np.diff(e, axis=1)[:-1]
    far = (e[:-1, :-1] - m) < s
    g2 = math.sqrt(np.mean(gy[far].astype(float) ** 2) * np.mean(gx[far].astype(float) ** 2))
    return m, s, max(4 * math.log(2) * s * s / g2, 1.0) if g2 > 0 else 1.0


def limit(rate, area, fwhm2):
    """The height, in noise standard deviations, that `rate` maxima of pure noise are expected to pass."""
    f = lambda z: area / fwhm2 * 4 * math.log(2) * (2 * math.pi) ** -1.5 * z * math.exp(-z * z / 2) - rate
    return optimize.brentq(f, 1.0, 40, xtol=1e-12) if f(1.0) > 0 else 1.0


def edge_factor(n, sigma):
    """How much larger smoothed white noise is near a line's ends, where the mirrored samples repeat."""
    r = int(4 * sigma + 0.5)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    f = np.ones(n)
    for i in range(n):
        if r <= i < n - r:
            continue
        j = np.arange(i - r, i + r + 1) % (2 * n)
        j = np.where(j >= n, 2 * n - 1 - j, j)
        f[i] = math.sqrt((np.bincount(j, k, n) ** 2).sum() / (k**2).sum())
    return f


def background(im, scale):
    """The median of the block means within 2 * scale (blocks of a quarter of it), smoothed by a block, bilinear between."""
    k = max(1, scale // 4)
    H, W = im.shape
    blocks = lambda a: np.add.reduceat(np.add.reduceat(a, np.arange(0, H, k), 0), np.arange(0, W, k), 1)
    q = blocks(im.astype(float)) / blocks(np.ones(im.shape))
    r = 2 * scale // k
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    pad = max(0, min(r + 4, min(q.shape) - 1))  # carried on past the edge along its slope, not mirrored
    q = ndi.median_filter(np.pad(q, pad, mode="reflect", reflect_type="odd"), footprint=y * y + x * x <= r * r, mode="nearest")
    q = ndi.gaussian_filter(q, 1)[pad : q.shape[0] - pad, pad : q.shape[1] - pad]
    y, x = (np.arange(H) + 0.5) / k - 0.5, (np.arange(W) + 0.5) / k - 0.5
    return ndi.map_coordinates(q, np.meshgrid(y, x, indexing="ij"), order=1, mode="nearest").astype(np.float32)


def despiked(im):
    """Single hot or dead pixels replaced by the median of their 3 x 3."""
    md = ndi.median_filter(im, 3)
    r = np.abs(im - md)
    s = 1.4826 * float(np.median(thinned(r)))
    return im if s == 0 else np.where(r > 1.25 * limit(0.01, im.size, 1.0) * s, md, im)


def attempt(im, side, sigma, scale, rate, grounds):
    s = ndi.gaussian_filter(im, sigma)
    grow = edge_factor(im.shape[0], sigma)[:, None] * edge_factor(im.shape[1], sigma)[None]
    e = (s - grounds[scale] if scale else s) * side
    m, n, f2 = noise(e)
    e = e - m
    high = limit(rate, im.size, f2) * n
    seeds = e > high * grow
    if not seeds.any():
        return None
    contrast = float(np.median(thinned(e[seeds])))
    mask = apply_hysteresis_threshold(e, contrast / 2, max(high, contrast / 2))
    lab = label(mask, connectivity=2)
    c = np.bincount(lab.ravel())
    keep = c > math.pi * (1.1774 * sigma) ** 2  # larger than one resolution element
    keep[0] = False
    mask = keep[lab]
    if not mask.any():
        return None
    gy, gx = np.gradient(s)
    outline = mask & ~ndi.binary_erosion(mask, border_value=1)
    if not outline.any():
        return None
    unit = max(n * math.sqrt(4 * math.log(2) / f2), 1e-6 * contrast)
    sharp = float(np.hypot(gy, gx)[outline].astype(float).mean()) / unit * math.sqrt(outline.sum())
    return dict(mask=mask, side=side, sigma=sigma, scale=scale or 0, noise=n, limit=high, contrast=contrast, sharpness=sharp)


def find(im, side=None, sigma=None, uneven=False, rate=0.01):
    im = despiked(im.astype(np.float32))
    S = min(im.shape)
    scales = [None]
    if uneven:
        scales = [S // 16 >> k for k in range(12) if S // 16 >> k >= 16] or [16]
    tries = [
        (p, g, b)
        for p in ((side,) if side else (1, -1))
        for b in scales
        for g in ((sigma,) if sigma else SMOOTHINGS)
        if sigma or g == 1 or (g <= S / 20 and (b is None or g <= b / 4))
    ]
    grounds = {b: background(im, b) for b in scales if b}
    best = None
    for p, g, b in tries:
        r = attempt(im, p, g, b, rate / len(tries), grounds)
        if r and (best is None or r["sharpness"] > best["sharpness"]):
            best = r
    if best is None:
        return None
    best["mask"] = redrawn(im, best, grounds)
    holes = label(~best["mask"], connectivity=1)
    c = np.bincount(holes.ravel())
    small = c <= math.pi * (1.1774 * best["sigma"]) ** 2
    small[0] = False
    best["mask"] = best["mask"] | small[holes]
    return best


def core(owner):
    """The pixels at least half as deep inside their object as its deepest one: inside it even when the outline is too wide."""
    d = ndi.distance_transform_edt(np.pad(owner > 0, 1))[1:-1, 1:-1]
    deepest = np.zeros(owner.max() + 1)
    np.maximum.at(deepest, owner.ravel(), d.ravel())
    return np.where((owner > 0) & (2 * d >= deepest[owner]), owner, 0)


def redrawn(im, best, grounds):
    """Each object's outline at half its own height, on the finest smoothing whose noise is a sixth of that height: the smoothing
    that finds an object widens it. An object too weak for any finer smoothing keeps the outline it was found with."""
    found = label(best["mask"], connectivity=2)
    count = found.max()
    away, (ny, nx) = ndi.distance_transform_edt(found == 0, return_indices=True)
    owner = np.where(away <= 2 * best["sigma"], found[ny, nx], 0)
    first = core(found)
    out = np.zeros(im.shape, bool)
    waiting = np.ones(count + 1, bool)
    waiting[0] = False
    for sigma in OUTLINES:
        if sigma >= best["sigma"] or not waiting.any():
            break
        s = ndi.gaussian_filter(im, sigma)
        e = (s - grounds[best["scale"]] if best["scale"] else s) * best["side"]
        m, n, _ = noise(e)
        e = e - m
        inside, ready, height, new = first, waiting.copy(), np.zeros(count + 1), None
        for _ in range(2):
            height[:] = 0
            present = np.unique(inside[inside > 0])
            height[present] = ndi.median(e, inside, present)
            ready &= (height > 0) & (height >= 6 * n)
            new = ready[owner] & (e > height[owner] / 2)
            inside = core(np.where(new, owner, 0))
        lab = label(new, connectivity=2)
        keep = np.bincount(lab.ravel()) > math.pi * (1.1774 * sigma) ** 2
        clear, held = np.zeros(lab.max() + 1, bool), np.zeros(lab.max() + 1, bool)
        clear[lab[e > height[owner] / 2 + 3 * n]] = True  # rises three times the noise above the outline's height: no crumb
        held[lab[best["mask"]]] = True
        keep &= clear & held
        keep[0] = False
        new = keep[lab]
        out |= new
        waiting[owner[new]] = False
    return out | waiting[found]


def separate(mask, neck=0.9, pixels=1.5):
    """Parts of the distance map's watershed, joined again unless the neck between them is narrow against the smaller part."""
    d = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] if mask.all() else ndi.distance_transform_edt(mask)
    ws = watershed(-d, label((d == ndi.maximum_filter(d, 3)) & mask, connectivity=2), mask=mask, connectivity=2)
    n = int(ws.max())
    peak = np.zeros(n + 1)
    np.maximum.at(peak, ws.ravel(), d.ravel())
    H, W = mask.shape
    edges = {}
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = (slice(0, H - dy), slice(max(0, -dx), W - max(0, dx)))
        b = (slice(dy, H), slice(max(0, dx), W + min(0, dx)))
        for i, j, v in zip(ws[a].ravel(), ws[b].ravel(), np.minimum(d[a], d[b]).ravel()):
            if i != j and i and j:
                key = (min(i, j), max(i, j))
                edges[key] = max(edges.get(key, 0), v)
    parent = list(range(n + 1))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for (a, b), saddle in sorted(edges.items(), key=lambda t: (-t[1], t[0])):
        a, b = root(a), root(b)
        if a == b:
            continue
        smaller = min(peak[a], peak[b])
        if saddle + 0.5 >= neck * smaller or smaller - saddle < pixels:
            peak[min(a, b)] = max(peak[a], peak[b])
            parent[max(a, b)] = min(a, b)
    roots = np.array([root(i) for i in range(n + 1)])
    return np.unique(roots[ws], return_inverse=True)[1].reshape(mask.shape) + (0 if (ws == 0).any() else 1)


# ---- spots of a power spectrum

def window_correlation(w, count=7):
    """Correlation of the power of noise bins `d` apart, d = 0..<count, for a taper `w` along one axis (1, 0, 0... for none)."""
    F = np.abs(np.fft.fft(np.asarray(w, float) ** 2)) ** 2
    out = np.zeros(count)
    out[: min(count, F.size)] = (F / F[0])[:count]
    return out


def spots(power, taper=None, rate=0.01, spacing=8, excluded=6, candidates=200):
    P = power.astype(float)
    H, W = P.shape
    cy, cx, m = H // 2, W // 2, min(H, W)
    cr, cc = taper if taper else (np.eye(1, 7)[0], np.eye(1, 7)[0])
    y, x = np.mgrid[:H, :W]
    bins, q = np.hypot(y - cy, x - cx), np.hypot((y - cy) * m / H, (x - cx) * m / W)
    half = (y > cy) | ((y == cy) & (x > cx))
    lim = m / 2 - 1
    floor = P[P > 0].min() if (P > 0).any() else 1.0
    rough = ndi.uniform_filter(np.log(np.maximum(P, floor)), 4 * spacing + 1)
    spread = (cr[0] + 2 * cr[1:].sum()) * (cc[0] + 2 * cc[1:].sum())
    tries = 3 * np.count_nonzero(half & (q < lim) & (bins > excluded))
    out = []
    for r in (0, 1.5, 3):
        k = int(r)
        disc = [(a, b) for a in range(-k, k + 1) for b in range(-k, k + 1) if a * a + b * b <= r * r]
        free = len(disc) ** 2 / sum(cr[abs(a - c)] * cc[abs(b - d)] for a, b in disc for c, d in disc)
        K = np.zeros((2 * k + 1,) * 2)
        for a, b in disc:
            K[a + k, b + k] = 1
        M = ndi.convolve(P, K / len(disc), mode="wrap")
        c = np.argwhere((M == ndi.maximum_filter(M, 3)) & half & (bins > excluded + r) & (q < lim) & (M > 0))
        rank = np.log(M[c[:, 0], c[:, 1]]) - rough[c[:, 0], c[:, 1]]
        for a, b in c[np.argsort(-rank, kind="stable")[:candidates]]:
            Q, L = q[a, b], bins[a, b]
            dy, dx = np.mgrid[-2 * spacing : 2 * spacing + 1, -2 * spacing : 2 * spacing + 1]
            dd = np.hypot(dy, dx)
            ok = (dd >= max(spacing / 2, r + 3)) & (dd <= 2 * spacing) & (a + dy >= 0) & (a + dy < H) & (b + dx >= 0) & (b + dx < W)
            ring = P[(a + dy)[ok], (b + dx)[ok]]
            t0 = math.atan2((a - cy) * m / H, (b - cx) * m / W)
            steps = np.arange((r + 3) / Q, min(max(48 / Q, 0.7), 1.2), 1 / Q)
            arc = []
            for off in (-1, 0, 1):
                for sign in (1, -1):
                    yy = np.floor(cy + (Q + off) * np.sin(t0 + sign * steps) * H / m + 0.5).astype(int)
                    xx = np.floor(cx + (Q + off) * np.cos(t0 + sign * steps) * W / m + 0.5).astype(int)
                    k2 = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
                    arc.append(P[yy[k2], xx[k2]])
            arc = np.concatenate(arc)
            found = [(np.median(v), v.size) for v in (ring, arc) if v.size >= 8]
            for sign in (1, -1):
                u = L + sign * np.arange(r + 3, 2 * spacing + 1)
                u = u[u >= 2]
                yy = np.floor(cy + u * (a - cy) / L + 0.5).astype(int)
                xx = np.floor(cx + u * (b - cx) / L + 0.5).astype(int)
                k2 = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
                if k2.sum() >= 4:
                    found.append((np.median(P[yy[k2], xx[k2]]), min(ring.size, arc.size)))
            if not found:
                continue
            med, size = max(found)
            if med <= 0:
                continue
            ratio = M[a, b] / (med / math.log(2))
            p = stats.f.sf(ratio, 2 * free, 2 * 0.48 * size / spread)  # 0.48: a median's efficiency against a mean, exponential law
            out.append((min(1.0, p * tries), int(a), int(b), r, ratio))
    out.sort(key=lambda t: (t[0], -t[4]))
    kept = []
    for o in out:
        if o[0] > rate:
            break
        if all((o[1] - k[1]) ** 2 + (o[2] - k[2]) ** 2 >= spacing**2 for k in kept):
            kept.append(o)
    return kept
