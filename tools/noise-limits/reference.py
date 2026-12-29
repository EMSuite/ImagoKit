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
CUT = 1.5
INSIDE = math.erf(CUT / math.sqrt(2))
KEPT = 1 - 2 * CUT * math.exp(-CUT * CUT / 2) / math.sqrt(2 * math.pi) / INSIDE  # variance of a normal law cut at CUT sigma


def thinned(x):
    """At most SAMPLES values, evenly taken: enough for a level, and the cost of a large picture stays bounded. The step is odd, so
    it does not keep to the same columns of a picture 2^n wide."""
    x = x.ravel()
    return x[:: -(-x.size // SAMPLES) | 1] if x.size > SAMPLES else x


def level(x):
    """Mean and standard deviation of the background: a normal law cut at 1.5 sigma on both sides, by its two moments."""
    m = float(np.median(x))
    s = 1.4826 * float(np.median(np.abs(x - m)))
    for _ in range(200):
        y = x[np.abs(x - m) < CUT * s]
        if y.size < 16:
            break
        s1, m1 = math.sqrt(float(y.var()) / KEPT), float(y.mean())
        done = abs(m1 - m) + abs(s1 - s) <= 1e-4 * s
        m, s = m1, s1
        if done or s == 0:
            break
    return m, s


def noise(e):
    """Background level, noise, the squared full width at half maximum of the noise's correlation, and the noise's skewness towards
    the objects, read from the other side, where they are not."""
    x = thinned(e).astype(float)
    m, s = level(x)
    if not s > 0:
        return m, 0.0, 1.0, 0.0
    gy, gx = np.diff(e, axis=0)[:, :-1], np.diff(e, axis=1)[:-1]
    far = (e[:-1, :-1] - m) < s
    g2 = math.sqrt(np.mean(gy[far].astype(float) ** 2) * np.mean(gx[far].astype(float) ** 2))
    f2 = max(4 * math.log(2) * s * s / g2, 1.0) if g2 > 0 else 1.0
    ground = np.count_nonzero(np.abs(x - m) < CUT * s) / INSIDE
    low = np.sort(x)[min(x.size - 1, int(0.02275 * ground))]  # two sigma below, were the law normal
    return m, s, f2, 2 * (2 - (m - low) / s)


def freedom(area, fwhm2):
    """The degrees of freedom of the noise measured on a smooth field: its independent patches, times what the cut law keeps."""
    return 0.45 * 0.8825 * area / fwhm2


def limit(rate, area, fwhm2, measured=True):
    """The height, in measured noise standard deviations, that `rate` maxima of pure noise are expected to pass: Worsley's t field."""
    v = freedom(area, fwhm2) if measured else math.inf
    if v < 3:
        return math.inf
    scale = area / fwhm2 * 4 * math.log(2) * (2 * math.pi) ** -1.5
    if v < 1e6:
        scale *= math.exp(math.lgamma((v + 1) / 2) - math.lgamma(v / 2)) / math.sqrt(v / 2)
        f = lambda z: math.log(scale * z) - (v - 1) / 2 * math.log1p(z * z / v) - math.log(rate)
    else:
        f = lambda z: math.log(scale * z) - z * z / 2 - math.log(rate)
    if f(1.0) <= 0:
        return 1.0
    return optimize.brentq(f, 1.0, 1000, xtol=1e-12) if f(1000.0) < 0 else math.inf


def skewed(z, skew):
    """The height of the same probability under a skewed law (Cornish and Fisher's first term)."""
    return z + skew * (z * z - 1) / 6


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


def shape(y, x):
    return np.stack([np.ones(np.broadcast(y, x).shape), y + 0 * x, x + 0 * y, y * y + 0 * x, y * x, x * x + 0 * y], -1)


def background(im, scale):
    """A surface of second order through the block means (blocks of a quarter of `scale`), and on it the median of what is left within
    2 * scale, smoothed by a block, bilinear between. Without the surface the median would bend off at the picture's edges. The
    median is taken three times, each time of what the last left over: one alone leaves a wave of ten times its width or a broad hump."""
    k = max(1, scale // 4)
    H, W = im.shape
    blocks = lambda a: np.add.reduceat(np.add.reduceat(a, np.arange(0, H, k), 0), np.arange(0, W, k), 1)
    q = blocks(im.astype(float)) / blocks(np.ones(im.shape))
    middle = lambda n: (np.arange(0, n, k) + np.minimum(np.arange(0, n, k) + k, n)) / n - 1  # the blocks' centres, -1 to 1 over the picture
    yc, xc = np.meshgrid(middle(H), middle(W), indexing="ij")
    A, use = shape(yc, xc).reshape(-1, 6), np.ones(q.size, bool)
    surface = np.zeros(6)
    for _ in range(6):  # without the blocks that stand out: objects
        if min(q.shape) < 3 or use.sum() < 12:
            break
        surface = np.linalg.solve(A[use].T @ A[use], A[use].T @ q.ravel()[use])
        off = np.abs(q.ravel() - A @ surface)
        use = off <= 2.5 * 1.4826 * np.median(off)
    q = q - (A @ surface).reshape(q.shape)
    r = 2 * scale // k
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    pad = max(0, min(r + 4, min(q.shape) - 1))  # carried on past the edge along its slope, not mirrored
    ring = y * y + x * x <= r * r
    left, q = q, np.zeros(q.shape)
    for _ in range(3):
        m = ndi.median_filter(np.pad(left - q, pad, mode="reflect", reflect_type="odd"), footprint=ring, mode="nearest")
        q = q + ndi.gaussian_filter(m, 1)[pad : m.shape[0] - pad, pad : m.shape[1] - pad]
    y, x = (np.arange(H) + 0.5) / k - 0.5, (np.arange(W) + 0.5) / k - 0.5
    left = ndi.map_coordinates(q, np.meshgrid(y, x, indexing="ij"), order=1, mode="nearest")
    y, x = np.meshgrid((np.arange(H) + 0.5) * 2 / H - 1, (np.arange(W) + 0.5) * 2 / W - 1, indexing="ij")
    return (left + shape(y, x) @ surface).astype(np.float32)


def despiked(im):
    """Single hot or dead pixels replaced by the median of their 3 x 3."""
    md = ndi.median_filter(im, 3)
    r = np.abs(im - md)
    s = 1.4826 * float(np.median(thinned(r)))
    return im if s == 0 else np.where(r > 1.25 * limit(0.01, im.size, 1.0, False) * s, md, im)


def attempt(im, side, sigma, scale, rate, fine):
    s = ndi.gaussian_filter(im, sigma)
    grow = edge_factor(im.shape[0], sigma)[:, None] * edge_factor(im.shape[1], sigma)[None]
    e = s * side
    m, n, f2, skew = noise(e)
    if n == 0:
        return None
    # The skewness read here less two standard errors, or the finest smoothing's carried on: white noise loses it as 1 / sigma.
    skew = max(0.0, skew - 11 / math.sqrt(freedom(im.size, f2) / 0.45), fine / sigma)
    e = e - m
    high = skewed(limit(rate, im.size, f2), skew) * n
    seeds = e > high * grow
    if not seeds.any():
        return None
    # Each object to half its own height: the median of what lies above half its highest place.
    lab = label(e > high, connectivity=2)
    index = np.arange(1, lab.max() + 1)
    held = np.zeros(lab.max() + 1, bool)
    held[lab[seeds]] = True
    held[0] = False
    top = np.append(0, ndi.maximum(e, lab, index))
    height = np.append(0, ndi.median(e, np.where(e > top[lab] / 2, lab, 0), index))
    contrast = float(np.median(thinned(e[held[lab]])))
    level = np.minimum(height, contrast) / 2
    region = held[lab]
    mask = region & (e > level[lab])
    # An object under twice the limit goes on below it, down to half its height.
    low = held & (height < 2 * high)
    if low.any():
        ny, nx = ndi.distance_transform_edt(~region, return_distances=False, return_indices=True)
        near = lab[ny, nx]
        below = low[near] & (lab == 0) & (e > height[near] / 2)
        joined = label(mask | below, connectivity=2)
        reached = np.zeros(joined.max() + 1, bool)
        reached[joined[mask]] = True
        mask = reached[joined] & (mask | below)
        region = region | mask
    lab = label(mask, connectivity=2)
    c = np.bincount(lab.ravel())
    keep = c > math.pi * (1.1774 * sigma) ** 2  # larger than one resolution element
    keep[0] = False
    mask = keep[lab]
    if not mask.any():
        return None
    gy, gx = np.gradient(s)
    # The typical objects choose the smoothing: those at least half as high as the median over the objects' area.
    lab = label(mask, connectivity=2)
    typical = np.append(False, ndi.maximum(e, lab, np.arange(1, lab.max() + 1)) >= contrast / 2)[lab]
    outline = typical & ~ndi.binary_erosion(mask, border_value=1)
    if not outline.any():
        return None
    unit = max(n * math.sqrt(4 * math.log(2) / f2), 1e-6 * contrast)
    sharp = float(np.hypot(gy, gx)[outline].astype(float).mean()) / unit * math.sqrt(outline.sum())
    return dict(mask=mask, region=region, side=side, sigma=sigma, scale=scale or 0, noise=n, limit=high, contrast=contrast, sharpness=sharp)


def find(im, side=None, sigma=None, uneven=False, rate=0.01, least_height=0.5):
    im = despiked((im.astype(float) - float(np.median(thinned(im)))).astype(np.float32))
    S = min(im.shape)
    # Counts too few, or rounding too coarse, for a normal law: smooth over at least 50 pixels that differ from the most common value.
    apart = float(np.mean(im != np.median(im)))
    least = math.sqrt(50 / (4 * math.pi * apart)) if 0 < apart < 0.6 else 0
    scales = [None]
    if uneven:
        scales = [S // 16 >> k for k in range(12) if S // 16 >> k >= 16] or [16]
    tries = [
        (p, g, b)
        for p in ((side,) if side else (1, -1))
        for b in scales
        for g in ((sigma,) if sigma else SMOOTHINGS)
        if g >= least
        if sigma or g == 1 or (g <= S / 20 and (b is None or g <= b / 4))
    ]
    # Levelled before any smoothing: a slope smoothed up to the picture's edge bends there.
    flat = {b: im - background(im, b) if b else im for b in scales}
    fine = {(p, b): noise(ndi.gaussian_filter(flat[b], 1) * p)[3] for p in (1, -1) for b in scales}
    best = None
    for p, g, b in tries:
        r = attempt(flat[b], p, g, b, rate / len(tries), fine[p, b])
        if r and (best is None or r["sharpness"] > best["sharpness"]):
            best = r
    if best is None:
        return None
    best["mask"], tall = redrawn(flat[best["scale"] or None], best, least)
    # Objects far less high than the typical ones (those that reach half the contrast, as in `attempt`) are counted, not returned: faint
    # wrinkles may cover more area than the particles.
    lab = label(best["mask"], connectivity=2)
    height = np.append(0, ndi.median(tall, lab, np.arange(1, lab.max() + 1)))
    high = best["mask"] & (height[lab] >= best["contrast"] / 2)
    kept = height >= least_height * float(np.median(tall[high if high.any() else best["mask"]]))
    kept[0] = False
    best["weaker"] = int((~kept[1:]).sum())
    best["mask"] = kept[lab]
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


def standing(new, e, level, n, sigma):
    """The pieces of `new` larger than the smoothing's resolution element whose inside rises three times the noise above the outline's
    level: the rest are crumbs of objects too weak for it."""
    lab = label(new, connectivity=2)
    keep = np.bincount(lab.ravel()) > math.pi * (1.1774 * sigma) ** 2
    present = np.arange(1, lab.max() + 1)
    if len(present):
        keep[1:] &= np.asarray(ndi.median(e - level, core(lab), present)) > 3 * n
    keep[0] = False
    return lab, keep


def redrawn(im, best, least=0):
    """Each object's outline at half its own height, on the finest smoothing whose noise is a sixth of that height: the smoothing
    that finds an object widens it. An object too weak for any finer smoothing keeps the outline it was found with."""
    found = label(best["mask"], connectivity=2)
    count = found.max()
    away, (ny, nx) = ndi.distance_transform_edt(found == 0, return_indices=True)
    owner = np.where(away <= 2 * best["sigma"], found[ny, nx], 0)
    first = core(found)
    out, tall = np.zeros(im.shape, bool), np.zeros(im.shape, np.float32)
    waiting = np.ones(count + 1, bool)
    waiting[0] = False
    for sigma in (o for o in OUTLINES if o >= least):
        if sigma >= best["sigma"] or not waiting.any():
            break
        s = ndi.gaussian_filter(im, sigma)
        e = s * best["side"]
        m, n = noise(e)[:2]
        e = e - m
        inside, ready, height, new = first, waiting.copy(), np.zeros(count + 1), None
        for _ in range(2):
            height[:] = 0
            present = np.unique(inside[inside > 0])
            height[present] = ndi.median(e, inside, present)
            ready &= (height > 0) & (height >= 6 * n)
            new = ready[owner] & (e > height[owner] / 2)
            inside = core(np.where(new, owner, 0))
        lab, keep = standing(new, e, height[owner] / 2, n, sigma)
        held = np.zeros(lab.max() + 1, bool)
        held[lab[best["mask"]]] = True
        keep &= held
        new = keep[lab]
        out |= new
        tall[new] = height[owner[new]]
        waiting[owner[new]] = False
    if waiting.any():
        s = ndi.gaussian_filter(im, best["sigma"])
        e = s * best["side"]
        height = np.zeros(count + 1)
        height[1:] = ndi.median(e - noise(e)[0], first, np.arange(1, count + 1))
        out |= waiting[found]
        tall[waiting[found]] = height[found[waiting[found]]]
    # What is left over: a weaker object beside a stronger one, found with it as one. It stands alone above three times the noise at some
    # smoothing (the stronger one's soft edge hangs together with it), and the smoothing that found both would have found it without the other.
    first = True
    for sigma in (o for o in OUTLINES if least <= o < best["sigma"]):
        s = ndi.gaussian_filter(im, sigma)
        e = s * best["side"]
        m, n = noise(e)[:2]
        e = e - m
        if first and not (ndi.gaussian_filter(np.where(best["region"] & ~out, e, 0).astype(im.dtype), best["sigma"]) > best["limit"]).any():
            break  # mostly nothing but soft edges is left over, and all of it together would not have been found
        first = False
        above = (best["region"] & (e > 3 * n)) | out
        while True:
            lab = label(above, connectivity=2)
            alone = np.ones(lab.max() + 1, bool)
            alone[lab[out]] = False
            alone[0] = False
            left = np.where(alone[lab], lab, 0)
            present = np.unique(left[left > 0])
            if not len(present):
                break
            height = np.zeros(lab.max() + 1)
            inside = core(left)
            height[present] = ndi.median(e, inside, present)
            new = (left > 0) & (height[left] >= 6 * n) & (e > height[left] / 2)
            lab, keep = standing(new, e, height[left] / 2, n, sigma)
            if not keep.any():
                break
            own = ndi.gaussian_filter(np.where(keep[lab], e, 0).astype(im.dtype), best["sigma"])
            found_too = np.zeros(lab.max() + 1, bool)
            found_too[lab[own > best["limit"]]] = True
            keep &= found_too
            if not keep.any():
                break
            out |= keep[lab]
            tall[keep[lab]] = height[left[keep[lab]]]
    return out, tall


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

TILTS = (0, -0.15, -0.1, -0.05, 0.05, 0.1, 0.15)
ARC = 24

def window_correlation(w, count=7):
    """Correlation of the power of noise bins `d` apart, d = 0..<count, for a taper `w` along one axis (1, 0, 0... for none)."""
    F = np.abs(np.fft.fft(np.asarray(w, float) ** 2)) ** 2
    out = np.zeros(count)
    out[: min(count, F.size)] = (F / F[0])[:count]
    return out


def spots(power, taper=None, rate=0.01, spacing=8, excluded=6, candidates=200):
    P = power.astype(float) / max(float(power.max()), 1e-300)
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
            found = [(np.median(ring), ring.size, 1.0)] if ring.size >= 8 else []
            for tilt in TILTS:
                steps = np.arange((r + 3) / Q, min(max(48 / Q, 0.7), 1.2) if tilt == 0 else ARC / Q, 1 / Q)
                arc = []
                for off in (-1, 0, 1):
                    for sign in (1, -1):
                        R = (Q + off) * (1 + tilt * sign * steps)
                        yy = np.floor(cy + R * np.sin(t0 + sign * steps) * H / m + 0.5).astype(int)
                        xx = np.floor(cx + R * np.cos(t0 + sign * steps) * W / m + 0.5).astype(int)
                        k2 = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
                        arc.append(P[yy[k2], xx[k2]])
                arc = np.concatenate(arc)
                if tilt == 0:
                    round_ = arc
                if arc.size >= 8:
                    found.append((np.median(arc), arc.size, 1.0))
            arc = round_
            for sign in (1, -1):
                u = L + sign * np.arange(r + 3, 2 * spacing + 1)
                u = u[u >= 2]
                yy = np.floor(cy + u * (a - cy) / L + 0.5).astype(int)
                xx = np.floor(cx + u * (b - cx) / L + 0.5).astype(int)
                k2 = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
                if k2.sum() >= 4:
                    found.append((np.median(P[yy[k2], xx[k2]]), min(ring.size, arc.size), 1.0))
            # Where the background changes across the disc it is read line by line, weighted as the disc weighs its bins: along the rows and
            # columns (the streaks of a picture's unmatched edges, of line noise and of a strong spot), and along arcs (a steep slope).
            u = np.concatenate([np.arange(-2 * spacing, -k - 2), np.arange(k + 3, 2 * spacing + 1)])
            kinds = []
            kinds.append(([o[0] for o in disc], lambda j: (np.full(u.size, a + j), b + u)))
            kinds.append(([o[1] for o in disc], lambda j: (a + u, np.full(u.size, b + j))))
            if k:
                far = [math.floor(math.hypot((a + o[0] - cy) * m / H, (b + o[1] - cx) * m / W) - Q + 0.5) for o in disc]
                turn = np.arange(k + 3, ARC + 1) / Q
                turn = t0 + np.concatenate([-turn, turn])
                kinds.append((far, lambda j: (np.floor(cy + (Q + j) * np.sin(turn) * H / m + 0.5).astype(int), np.floor(cx + (Q + j) * np.cos(turn) * W / m + 0.5).astype(int))))
            for lines, place in kinds:
                total, square, number = 0.0, 0.0, 0
                for j in sorted(set(lines)):
                    yy, xx = place(j)
                    k2 = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
                    if k2.sum() < 4:
                        break
                    share, middle = lines.count(j), np.median(P[yy[k2], xx[k2]])
                    total += share * middle
                    square += share * middle**2
                    number += int(k2.sum())
                else:
                    if square > 0:  # a few bright bins among dark ones count as fewer
                        found.append((total / len(disc), number, total**2 / (len(disc) * square)))
            if not found:
                continue
            med, size, alike = max(found)
            if med <= 0:
                continue
            ratio = M[a, b] / (med / math.log(2))
            p = stats.f.sf(ratio, 2 * free * alike, 2 * 0.48 * size / spread)  # 0.48: a median's efficiency against a mean, exponential law
            # At the centre of mass of the power above the background, in the half that is kept.
            above = np.array([max(P[(a + o[0]) % H, (b + o[1]) % W] - med / math.log(2), 0) for o in disc])
            top, left = a, b
            if above.sum() > 0:
                top += math.floor(above @ [o[0] for o in disc] / above.sum() + 0.5)
                left += math.floor(above @ [o[1] for o in disc] / above.sum() + 0.5)
            if top < cy or (top == cy and left < cx):
                top, left = 2 * cy - top, 2 * cx - left
            if 0 <= top < H and 0 <= left < W:
                out.append((min(1.0, p * tries), int(top), int(left), r, ratio))
    out.sort(key=lambda t: (t[0], -t[4]))
    kept = []
    for o in out:
        if o[0] > rate:
            break
        # Neither beside a spot already kept nor beside its mirror image.
        if all((o[1] - k[1]) ** 2 + (o[2] - k[2]) ** 2 >= spacing**2 and (o[1] + k[1] - 2 * cy) ** 2 + (o[2] + k[2] - 2 * cx) ** 2 >= spacing**2 for k in kept):
            kept.append(o)
    return kept
