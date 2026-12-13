"""
aletheia_starless: star removal and emission maps for your own image (Session 26). VIEWING AIDS ONLY.

Star removal
  The stars Aletheia finds are covered (each disc as wide as the star's glow, the same rule the nebula
  measurement uses: point-like sources only, so knots and rims of a nebula are never taken for stars), and
  each disc is filled from the nearest uncovered pixels around it (so a nebula's edge runs straight through a
  star on it, and no nebula light is spread into the sky), softened, with a little noise like the sky's.
  Pixels outside the discs are never changed.

Emission maps (colour images only)
  Stars shine in every colour; emission lines do not. The ratio of red to blue-green light in the stars of
  your picture is measured, and the stars are cancelled with it:
    red emission         red minus (that ratio x blue-green):   H-alpha and [N II] stand out
    blue-green emission  blue-green minus (red / that ratio):   [O III] (and H-beta) stands out
  A star whose colour differs from the average leaves a small residual; this is the same idea as the
  H-alpha minus r images of the surveys.

Picture files: a JPG or PNG is brought back towards linear light first (undoing the usual display gamma).
A strongly stretched picture cannot be fully undone, so the cancellation is cleaner on FITS data.
Measurements and verdicts always use your original image, never these.
"""
import base64
import io

import numpy as np

GAMMA = 2.2


def _channels(sol):
    """Linear-light channels: [R, G, B] for a colour picture, [grey] otherwise."""
    rgb = sol.get("rgb")
    if rgb is not None:
        a = np.asarray(rgb, float) / 255.0
        return [a[..., i] ** GAMMA for i in range(3)], True
    return [np.asarray(sol["disp"], float)], False


def _sky_sigma(c):
    f = c[np.isfinite(c)]
    med = np.median(f)
    return float(1.4826 * np.median(np.abs(f - med))) or 1e-6


def _fill(c, mask, fw, rng):
    """Masked pixels filled from the NEAREST uncovered pixel in each direction (so a nebula's edge carries
    straight through a star sitting on it, instead of spreading nebula light outwards into a knot that is not
    there), then softened inside the hole and given sky-like noise."""
    from scipy import ndimage
    if not mask.any():
        return np.array(c, float)
    idx = ndimage.distance_transform_edt(mask, return_distances=False, return_indices=True)
    near = np.asarray(c, float)[idx[0], idx[1]]
    soft = ndimage.gaussian_filter(near, max(1.0, 0.6 * fw))
    out = np.where(mask, soft, c).astype(float)
    noise = _sky_sigma(np.asarray(c, float)[~mask]) if (~mask).any() else 0.0
    out[mask] += rng.normal(0, noise, int(mask.sum()))
    return out


def remove_stars_v1(sol, nmax=4000, seed=0):
    """Session 26 version (kept for comparison in the tests): discs filled from the nearest pixels."""
    import aletheia_measure as me
    from scipy import ndimage
    grey = np.asarray(sol["disp"], float)
    fw = me._star_width(grey)
    k = int(np.clip(round(2.5 * fw), 5, 31)) | 1
    mask, _, discs = me.star_discs(grey, fw, k, nmax=nmax)
    mask = ndimage.binary_dilation(mask, iterations=max(2, int(round(fw / 2))))
    chans, colour = _channels(sol)
    rng = np.random.default_rng(seed)
    return dict(channels=[_fill(c, mask, fw, rng) for c in chans], original=chans, mask=mask,
                discs=discs, fw=fw, colour=colour)


# ------------------------------------------------------------------ Session 26b: cleaner star removal
B3 = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0


def starlet(img, levels):
    """Starlet (a trous B3-spline wavelet) layers: layer j holds structure about 2**j pixels across.
    Returns ([layer 1 .. levels], smooth remainder). Sum of everything gives the image back exactly."""
    from scipy import ndimage
    c = np.asarray(img, float)
    out = []
    for j in range(levels):
        k = np.zeros(4 * 2 ** j + 1)
        k[::2 ** j] = B3
        n = ndimage.convolve1d(ndimage.convolve1d(c, k, axis=0, mode="mirror"), k, axis=1, mode="mirror")
        out.append(c - n)
        c = n
    return out, c


def _mad(x):
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) or 1e-9


def pixel_noise(c):
    """Noise of single pixels (from the finest wavelet layer; 0.89 converts it to pixel noise)."""
    w1 = starlet(c, 1)[0][0]
    return _mad(w1) / 0.89


def faint_star_mask(grey, fw, protect=None):
    """Every compact, roundish blob of the small wavelet scales: the many faint stars a peak finder misses.
    Long or large structures (filaments, rims, knots bigger than a star) are left alone, and so is anything
    inside protect (the measured nebula), where only stars passing the strict point-source test are taken."""
    from scipy import ndimage
    J = int(np.clip(np.ceil(np.log2(max(2.0, 1.6 * fw))), 2, 4))
    layers, _ = starlet(grey, J)
    small = np.sum(layers, axis=0)
    sig = _mad(small)
    det = small > 3.0 * sig
    det = ndimage.binary_opening(det, structure=np.ones((2, 2)))
    lab, n = ndimage.label(det)
    if n == 0:
        return np.zeros(grey.shape, bool)
    idx = np.arange(1, n + 1)
    area = ndimage.sum(np.ones_like(small), lab, idx)
    yy, xx = np.mgrid[0:grey.shape[0], 0:grey.shape[1]]
    mx = ndimage.mean(xx, lab, idx)
    my = ndimage.mean(yy, lab, idx)
    vxx = ndimage.mean(xx * xx, lab, idx) - mx ** 2
    vyy = ndimage.mean(yy * yy, lab, idx) - my ** 2
    vxy = ndimage.mean(xx * yy, lab, idx) - mx * my
    tr, det2 = vxx + vyy, vxx * vyy - vxy ** 2
    disc = np.sqrt(np.clip(tr * tr / 4 - det2, 0, None))
    l1, l2 = tr / 2 + disc, np.clip(tr / 2 - disc, 1e-3, None)
    elong = np.sqrt(l1 / l2)
    # light-weighted size of each blob: a star, faint or bright, is as wide as the seeing (sigma about
    # fw / 2.355); a small nebula, ring or disc, is wider than that even when it is only a few pixels across
    wts = np.clip(small, 0, None)
    sw = ndimage.sum(wts, lab, idx) + 1e-12
    wx = ndimage.sum(wts * xx, lab, idx) / sw
    wy = ndimage.sum(wts * yy, lab, idx) / sw
    wr2 = (ndimage.sum(wts * xx * xx, lab, idx) / sw - wx ** 2) + (ndimage.sum(wts * yy * yy, lab, idx) / sw - wy ** 2)
    width = np.sqrt(np.clip(wr2 / 2, 0, None))
    psf = fw / 2.355
    max_area = np.pi * (2.5 * fw) ** 2
    star = (area <= max_area) & (elong < 2.2) & (width <= 1.6 * psf + 0.5)
    keep = np.zeros(n + 1, bool)
    keep[1:] = star
    m = keep[lab]
    if protect is not None:
        m &= ~protect
    # each blob grows a little: its faint wings are part of it (only 1 to 2 pixels: more would cover the
    # nebula between crowded stars, which then looks mottled)
    return ndimage.binary_dilation(m, iterations=max(1, int(round(0.3 * fw))))


def push_pull(c, hole, exclude=None):
    """Fills the holes smoothly from every side at every scale (a pyramid: averages of the known pixels are
    pushed down to coarser and coarser levels, then pulled back up, each level filling what the finer one
    lacks). No patches, no seams, and the large-scale shape of the nebula carries through."""
    from scipy import ndimage
    src = ~hole if exclude is None else ~(hole | exclude)       # pixels the fill may learn from
    v = np.where(src, np.asarray(c, float), 0.0)
    w = src.astype(float)
    stack = []
    while min(v.shape) > 4:
        stack.append((v, w))
        H, W = v.shape
        H2, W2 = (H + 1) // 2, (W + 1) // 2
        vp = np.zeros((2 * H2, 2 * W2))
        wp = np.zeros((2 * H2, 2 * W2))
        vp[:H, :W], wp[:H, :W] = v, w
        v = vp.reshape(H2, 2, W2, 2).sum(axis=(1, 3))
        w = wp.reshape(H2, 2, W2, 2).sum(axis=(1, 3))
        # light blur so the pyramid has no blocks
        v, w = ndimage.gaussian_filter(v, 0.7), ndimage.gaussian_filter(w, 0.7)
    est = np.where(w > 1e-6, v / np.maximum(w, 1e-6), np.sum(v) / max(np.sum(w), 1e-6))
    for v, w in reversed(stack):
        up = ndimage.zoom(est, (v.shape[0] / est.shape[0], v.shape[1] / est.shape[1]), order=1)
        up = up[:v.shape[0], :v.shape[1]]
        a = np.clip(w, 0, 1)
        est = np.where(w > 1e-6, (v / np.maximum(w, 1e-6)) * a + up * (1 - a), up)
    return np.where(hole, est, c)


def _grain(rng, fill, noise, gamma):
    """Noise like the picture's own grain. In a colour picture the grain is even in the picture's own
    (display) brightness, so in linear light it is much smaller in dark sky than in bright nebula."""
    z = rng.normal(0, 1, fill.shape)
    if not gamma:
        return z * noise
    return z * noise * GAMMA * np.clip(fill, 1e-6, None) ** ((GAMMA - 1) / GAMMA)


def _fill_smooth(c, hole, rng, noise, protect=None, rims=None, gamma=False):
    """Holes outside the protected nebula are filled from the sky and field only (so the nebula's light is
    never spread outwards); star cores inside it are filled from the nebula around them."""
    out = np.array(c, float)
    if protect is None:
        filled = push_pull(c, hole, exclude=rims)
        out[hole] = filled[hole] + _grain(rng, filled[hole], noise, gamma)
        return out
    outside, inside = hole & ~protect, hole & protect
    if outside.any():
        f1 = push_pull(c, hole, exclude=protect if rims is None else (protect | rims))
        out[outside] = f1[outside] + _grain(rng, f1[outside], noise, gamma)
    if inside.any():
        f2 = push_pull(out, inside)
        out[inside] = f2[inside] + _grain(rng, f2[inside], noise, gamma)
    return out


def _ring_profile_radius(grey, x, y, r0, rmax, sig, step=1.5):
    """How far a star's light reaches: rings outwards from r0, the darker part (30th percentile) of each ring
    compared with the local sky (the darker part of a ring at rmax). Stops where the ring is down to the sky
    (+2 sigma) or stops fading. The darker part means a nebula or a neighbour on one side does not count."""
    H, W = grey.shape
    R = int(rmax + 7)
    x0, x1, y0, y1 = max(0, int(x) - R), min(W, int(x) + R + 1), max(0, int(y) - R), min(H, int(y) + R + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xx - x, yy - y)
    sub = grey[y0:y1, x0:x1]
    far = sub[(d >= rmax) & (d < rmax + 6)]
    bg = float(np.percentile(far, 30)) if far.size > 10 else float(np.percentile(sub, 30))
    r, prev, flat = r0, None, 0
    rr = r0
    while rr < rmax:
        ring = sub[(d >= rr) & (d < rr + step)]
        if ring.size < 6:
            break
        p = float(np.percentile(ring, 30))
        if p <= bg + 2.0 * sig:
            r = rr
            break
        flat = flat + 1 if (prev is not None and p > prev - 0.2 * sig) else 0
        if flat >= 2:
            r = rr
            break
        prev, r = p, rr + step
        rr += step
    return r, bg, (x0, x1, y0, y1), d, sub


def saturated_star_mask(grey, rgb, fw, sig):
    """Burnt-out stars (the brightest ones, with big glows and diffraction spikes): every patch of
    saturated pixels is a star, whatever its glow looks like. Its cover reaches as far as its light does
    (measured against the local sky), and its spikes and glow streaks are covered too."""
    from scipy import ndimage
    H, W = grey.shape
    if rgb is not None:
        sat = np.asarray(rgb).max(axis=2) >= 250
    else:
        sat = grey >= 0.97 * float(np.nanmax(grey))
    lab, n = ndimage.label(sat)
    mask = np.zeros(grey.shape, bool)
    stars = []
    if n == 0:
        return mask, stars
    idx = np.arange(1, n + 1)
    area = ndimage.sum(np.ones_like(grey), lab, idx)
    cy, cx = np.array(ndimage.center_of_mass(np.ones_like(grey), lab, idx)).T
    for a, x, y in zip(area, cx, cy):
        if a < 2:
            continue
        r0 = max(1.0, np.sqrt(a / np.pi))
        rmax = float(np.clip(10 * r0 + 4 * fw, 6 * fw, 160))
        r, bg, (x0, x1, y0, y1), d, sub = _ring_profile_radius(grey, x, y, r0, rmax, sig)
        r = r + 2.0
        # only the burnt-out core (plus a seeing width) becomes a hole; the glow beyond it is subtracted
        # later (subtract_halos), so the nebula under it stays real data
        rc = min(r, r0 + 1.5 * fw)
        mask[y0:y1, x0:x1] |= d <= rc
        # spikes and streaks out to 3 r: brighter than the rest of the ring at that distance
        sm = ndimage.gaussian_filter(sub, 0.8)
        for rr in np.arange(rc, 3.0 * r, 2.0):
            ring = (d >= rr) & (d < rr + 2.0)
            if ring.sum() < 12:
                break
            lvl = np.percentile(sub[ring], 50) + 4.0 * sig
            mask[y0:y1, x0:x1] |= ring & (sm > lvl)
        stars.append((float(x), float(y), float(r), float(rc)))
    return mask, stars


def subtract_halos(chans, stars, hole, protect=None, reach=1.5, rounds=2):
    """The glow of each burnt-out star, outside its core, is light added on top of whatever lies there.
    First the smooth nebula under every glow is estimated from outside the glows (push-pull); the glow at
    each distance is then the 35th percentile of (picture minus that estimate) around the ring (not the
    median: faint neighbour stars would make it look brighter), made steadily fainter outwards and eased to
    nothing over the last fifth. Only that ring-by-ring profile is subtracted, so the nebula's own detail
    under the glow is kept as real data. A faint glow reaches further than it can be seen, so the zone is
    reach x the visible glow, and the whole estimate is repeated (rounds) on what is left. Never below the
    nebula estimate (less 2 noise) and never below zero, so an over-estimate cannot dig a dark hole."""
    out = [np.array(c, float) for c in chans]
    H, W = out[0].shape
    zones = np.zeros((H, W), bool)
    geo = []
    for x, y, r, rc in stars:
        if r - rc < 3:
            continue
        rz = rc + reach * (r - rc)
        R = int(rz + 2)
        x0, x1, y0, y1 = max(0, int(x) - R), min(W, int(x) + R + 1), max(0, int(y) - R), min(H, int(y) + R + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(xx - x, yy - y)
        zones[y0:y1, x0:x1] |= d <= rz
        geo.append((x, y, rz, rc, (x0, x1, y0, y1), d))
    if not geo:
        return out
    for c in out:
        nz = pixel_noise(c)
        for _ in range(rounds):
            base = push_pull(c, zones | hole)        # the smooth sky and nebula the glows sit on
            for x, y, r, rc, (x0, x1, y0, y1), d in geo:
                sub, b = c[y0:y1, x0:x1], base[y0:y1, x0:x1]
                free = ~hole[y0:y1, x0:x1]
                if protect is not None:
                    free &= ~protect[y0:y1, x0:x1]
                ex = sub - b
                edges = np.arange(rc, r + 1.5, 1.5)
                prof = np.array([np.percentile(ex[(d >= a) & (d < a + 1.5) & free], 35)
                                 if ((d >= a) & (d < a + 1.5) & free).sum() >= 6 else np.nan for a in edges])
                ok = ~np.isnan(prof)
                if ok.sum() < 2:
                    continue
                prof = np.clip(np.interp(np.arange(len(prof)), np.nonzero(ok)[0], prof[ok]), 0, None)
                prof = np.minimum.accumulate(prof)    # a glow only fades outwards
                t = np.clip((edges - rc) / max(r - rc, 1e-6), 0, 1)
                prof = prof * np.where(t < 0.8, 1.0, 0.5 + 0.5 * np.cos(np.pi * (t - 0.8) * 5))
                prof[-1] = 0.0
                g = np.interp(d, edges + 0.75, prof, left=prof[0], right=0.0)
                zone = (d >= rc) & (d <= r) & free
                new_v = np.maximum(sub - g, np.minimum(sub, b - 2.0 * nz))
                sub[zone] = np.maximum(new_v[zone], 0.0)
    return out


def core_rims(stars, shape, fw):
    """A thin ring just outside each burnt-out core: the fill of the core must not learn from it (what is
    left of the glow there would be spread into the core as a coloured blob)."""
    H, W = shape
    m = np.zeros(shape, bool)
    for x, y, r, rc in stars:
        R = int(rc + 1.5 * fw + 2)
        x0, x1, y0, y1 = max(0, int(x) - R), min(W, int(x) + R + 1), max(0, int(y) - R), min(H, int(y) + R + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(xx - x, yy - y)
        m[y0:y1, x0:x1] |= (d > rc) & (d <= rc + 1.5 * fw)
    return m


def _remnants(g, hole, fw, sig):
    """Compact bright bits right next to a filled hole: leftovers of a star's edge, a ring or a spike.
    Any shape counts (slivers too), as long as it is small and touches a hole."""
    from scipy import ndimage
    import aletheia_measure as me
    k = int(max(5, round(2 * fw))) | 1
    d = g - me._median(g, k)
    cand = d > 4.0 * sig
    lab, n = ndimage.label(cand)
    if n == 0:
        return np.zeros(g.shape, bool)
    near = ndimage.binary_dilation(hole, iterations=4)
    idx = np.arange(1, n + 1)
    area = ndimage.sum(np.ones_like(g), lab, idx)
    touch = ndimage.maximum(near.astype(float), lab, idx) > 0
    keep = np.zeros(n + 1, bool)
    keep[1:] = touch & (area <= np.pi * (1.5 * fw) ** 2)
    return keep[lab]


def remove_stars(sol, nmax=8000, seed=0, protect=None):
    """Session 26c. Returns dict(channels, original, mask, discs, fw, colour, n_faint, n_sat, flags).
    1. burnt-out stars: every saturated patch, covered as far as its glow reaches, plus spikes
    2. other bright stars: the point-source test and glow-following discs of the nebula measurement
    3. faint stars: compact roundish blobs of the small wavelet scales
    4. every hole filled by push-pull (smooth from all sides), plus noise at the true pixel noise level
    5. clean-up, twice: any small bright leftover touching a hole (an edge, a ring, a spike) is filled too
    6. artefact check (see check_artefacts)
    Pixels outside the holes are never changed. protect: boolean array, e.g. the measured nebula."""
    import aletheia_measure as me
    from scipy import ndimage
    grey = np.asarray(sol["disp"], float)
    H, W = grey.shape
    fw = me._star_width(grey)
    sig = pixel_noise(grey)
    k = int(np.clip(round(2.5 * fw), 5, 31)) | 1
    satmask, sats = saturated_star_mask(grey, sol.get("rgb"), fw, sig)
    bright, _, discs = me.star_discs(grey, fw, k, nmax=nmax)
    bright = ndimage.binary_dilation(bright, iterations=max(2, int(round(fw / 2))))
    for x, y, r in discs:        # other bright stars: their glow measured against the local sky
        if r >= 2.0 * fw:
            r2, _, (x0, x1, y0, y1), d, _ = _ring_profile_radius(grey, x, y, r, float(np.clip(6 * r, 4 * fw, 120)), sig)
            bright[y0:y1, x0:x1] |= d <= r2 + 2.0
    # the bright-star discs must not swallow the glow zones of burnt-out stars (that glow is subtracted)
    for x, y, r, rc in sats:
        R = int(r + 2)
        x0, x1, y0, y1 = max(0, int(x) - R), min(W, int(x) + R + 1), max(0, int(y) - R), min(H, int(y) + R + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dd = np.hypot(xx - x, yy - y)
        bright[y0:y1, x0:x1] &= ~((dd > rc) & (dd <= r))
    bright |= satmask
    if protect is not None:   # the measured nebula: only stars passing the strict point-source test, at their core
        core = np.zeros_like(bright)
        for x, y, r in discs + [(a, b, c) for a, b, c, _ in sats]:
            ix, iy = int(round(x)), int(round(y))
            if 0 <= iy < H and 0 <= ix < W and protect[iy, ix]:
                R = max(1.0, 0.9 * fw)
                x0, x1, y0, y1 = max(0, int(x - R)), min(W, int(x + R) + 2), max(0, int(y - R)), min(H, int(y + R) + 2)
                yy, xx = np.mgrid[y0:y1, x0:x1]
                core[y0:y1, x0:x1] |= (xx - x) ** 2 + (yy - y) ** 2 <= R * R
        bright = (bright & ~protect) | (core & protect)
    faint = faint_star_mask(grey, fw, protect)
    n_faint = int(ndimage.label(faint & ~bright)[1])
    hole = bright | faint
    chans, colour = _channels(sol)
    rng = np.random.default_rng(seed)
    if colour:   # grain measured in the picture's own brightness scale (0 to 1)
        noises = [pixel_noise(np.asarray(sol["rgb"], float)[..., i] / 255.0) for i in range(3)]
    else:
        noises = [pixel_noise(c) for c in chans]
    work = subtract_halos(chans, sats, hole, protect)
    rims = core_rims(sats, grey.shape, fw) & ~hole
    out = [_fill_smooth(c, hole, rng, nz, protect, rims, colour) for c, nz in zip(work, noises)]

    def as_grey(o):
        g2 = np.mean(o, axis=0) if len(o) == 3 else o[0]
        return np.clip(g2, 0, None) ** (1 / GAMMA) * 255.0 if colour else g2
    for _ in range(2):           # clean-up of leftovers
        g2 = as_grey(out)
        extra = (_remnants(g2, hole, fw, sig) | (faint_star_mask(g2, fw * 1.5, protect) & ~hole))
        if protect is not None:
            extra &= ~protect
        if not extra.any():
            break
        hole2 = ndimage.binary_dilation(extra, iterations=2)
        out = [_fill_smooth(o, hole2, rng, nz, protect, None, colour) for o, nz in zip(out, noises)]
        hole = hole | hole2
    out = [_within_surroundings(o, hole, nz, colour) for o, nz in zip(out, noises)]
    res = dict(channels=out, original=chans, mask=hole, discs=discs + [(a, b, c) for a, b, c, _ in sats], fw=fw,
               colour=colour, halos=[(a, b, d + 1.5 * (c - d)) for a, b, c, d in sats if c - d >= 3],
               n_faint=n_faint, n_sat=len(sats))
    res["flags"] = check_artefacts(res, grey, as_grey(out), sig)
    return res


def _within_surroundings(o, hole, noise, gamma):
    """A smooth fill must lie between the darkest and brightest real pixels round its hole (as a soap film
    stays between the heights of its frame). Each hole is held to that range, with room for the grain, so
    no fill can be brighter or darker than everything around it."""
    from scipy import ndimage
    lab, n = ndimage.label(hole)
    if n == 0:
        return o
    big = ndimage.binary_dilation(hole, iterations=2)
    ring = big & ~hole
    rl = ndimage.label(big)[0]
    idx = np.arange(1, rl.max() + 1)
    lo = ndimage.minimum(o, np.where(ring, rl, 0), idx)
    hi = ndimage.maximum(o, np.where(ring, rl, 0), idx)
    lo = np.r_[-np.inf, np.nan_to_num(lo, nan=-np.inf)]
    hi = np.r_[np.inf, np.nan_to_num(hi, nan=np.inf)]
    v = np.clip(o, 1e-6, None)
    room = 2.0 * (noise * GAMMA * v ** ((GAMMA - 1) / GAMMA) if gamma else noise)
    out = np.array(o, float)
    out[hole] = np.clip(o[hole], (lo[rl] - room)[hole], (hi[rl] + room)[hole])
    return out


def check_artefacts(res, grey, g_out, sig):
    """What in the star-free view should not be trusted. Returns a dict:
      remnants      [(x, y)] compact bright bits still left where a star was (more than 5 sigma)
      brighter      pixels where a fill came out brighter than everything around its hole (should be none:
                    a fill is an average of its surroundings, so it cannot invent a bright feature)
      reconstructed fraction of the picture more than 2 star widths from any real pixel (smoothed there:
                    fine structure under big stars is not real data)
      covered       fraction of the picture that was filled at all"""
    from scipy import ndimage
    import aletheia_measure as me
    hole, fw = res["mask"], res["fw"]
    k = int(max(5, round(2 * fw))) | 1
    d = g_out - me._median(g_out, k)
    lab, n = ndimage.label((d > 5.0 * sig) & ndimage.binary_dilation(hole, iterations=2))
    rem = []
    if n:
        idx = np.arange(1, n + 1)
        area = ndimage.sum(np.ones_like(d), lab, idx)
        cy, cx = np.array(ndimage.center_of_mass(np.ones_like(d), lab, idx)).T
        rem = [(float(x), float(y)) for x, y, a in zip(cx, cy, area) if a <= np.pi * (2 * fw) ** 2]
    # brighter-than-surroundings check, per hole
    hl, nh = ndimage.label(hole)
    ring = ndimage.binary_dilation(hole, iterations=2) & ~hole
    bright_px = dark_px = 0
    if nh:
        rl = ndimage.label(ndimage.binary_dilation(hole, iterations=2))[0]
        idx = np.arange(1, rl.max() + 1)
        rmax = ndimage.maximum(g_out, np.where(ring, rl, 0), idx)
        top = np.zeros(rl.max() + 1)
        top[1:] = np.nan_to_num(rmax, nan=np.inf)
        bright_px = int(np.sum(hole & (g_out > top[rl] + 3.0 * sig)))
        rmin = ndimage.minimum(g_out, np.where(ring, rl, 0), idx)
        bot = np.zeros(rl.max() + 1)
        bot[1:] = np.nan_to_num(rmin, nan=-np.inf)
        dark_px = int(np.sum(hole & (g_out < bot[rl] - 3.0 * sig)))
    dist = ndimage.distance_transform_edt(hole)
    return dict(remnants=rem, brighter=bright_px, darker=dark_px, reconstructed=float(np.mean(dist > 2 * fw)),
                covered=float(hole.mean()))


def star_ratio(chans, discs, fw):
    """Median red / blue-green flux ratio of the unsaturated stars (aperture minus local sky)."""
    R, G, B = chans
    C = 0.5 * (G + B)
    H, W = R.shape
    ra = max(2.0, 1.2 * fw)
    vals = []
    top = max(float(np.nanmax(R)), float(np.nanmax(C)))
    for x, y, _r in discs:
        ix, iy = int(round(x)), int(round(y))
        m = int(ra + 7)
        if not (m <= ix < W - m and m <= iy < H - m):
            continue
        yy, xx = np.mgrid[iy - m:iy + m + 1, ix - m:ix + m + 1]
        d = np.hypot(xx - x, yy - y)
        ap, ann = d <= ra, (d >= ra + 2) & (d <= ra + 6)
        r_cut, c_cut = R[iy - m:iy + m + 1, ix - m:ix + m + 1], C[iy - m:iy + m + 1, ix - m:ix + m + 1]
        if max(r_cut[ap].max(), c_cut[ap].max()) >= 0.92 * top:      # saturated: its colour is lost
            continue
        fr = float((r_cut[ap] - np.median(r_cut[ann])).sum())
        fc = float((c_cut[ap] - np.median(c_cut[ann])).sum())
        if fr > 0 and fc > 0:
            vals.append(fr / fc)
    if len(vals) < 5:
        return 1.0, len(vals)
    return float(np.median(vals)), len(vals)


def emission_maps(chans, ratio):
    """(red emission, blue-green emission) from linear [R, G, B] and the stars' red / blue-green ratio."""
    R, G, B = chans
    C = 0.5 * (G + B)
    return R - ratio * C, C - R / ratio


def ellipse_mask(shape, ellipse, grow=1.1):
    """Boolean mask of an ellipse (display pixels: centre x, y, semi-axes a, b, angle), enlarged by grow."""
    mx, my, a, b, ang = ellipse
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    u = (xx - mx) * np.cos(ang) + (yy - my) * np.sin(ang)
    v = -(xx - mx) * np.sin(ang) + (yy - my) * np.cos(ang)
    return (u / (grow * a)) ** 2 + (v / (grow * b)) ** 2 <= 1.0


def prepare(sol, protect_ellipse=None):
    """Session 29e: the slow part (star removal over the whole picture) on its own, so its result can be kept
    per image and shown whole or around the target without doing it again."""
    protect = ellipse_mask(np.asarray(sol["disp"]).shape, protect_ellipse) if protect_ellipse is not None else None
    return remove_stars(sol, protect=protect)


def views_from(res, centre_xy=None, half_px=None, max_px=900, ring_xyr=None):
    """All views for the viewer from a prepared result: original, stars removed, and (colour images) the two
    emission maps with and without stars. centre_xy/half_px: a cut-out around the target (display pixels);
    else the whole image, reduced to at most max_px across. ring_xyr: (x, y, r) display pixels of the target,
    marked on the viewer as fractions of the shown picture."""
    H, W = res["mask"].shape
    if centre_xy is not None and half_px:
        cx, cy = centre_xy
        x0, x1 = int(max(0, cx - half_px)), int(min(W, cx + half_px + 1))
        y0, y1 = int(max(0, cy - half_px)), int(min(H, cy + half_px + 1))
    else:
        x0, x1, y0, y1 = 0, W, 0, H
    step = max(1, int(np.ceil(max(x1 - x0, y1 - y0) / max_px)))
    sl = (slice(y0, y1, step), slice(x0, x1, step))
    views = [("Original", _png(res["original"], sl)), ("Stars removed", _png(res["channels"], sl))]
    info = dict(stars=len(res["discs"]) + res.get("n_faint", 0), fw=res["fw"], colour=res["colour"],
                box=(x0, x1, y0, y1), step=step, whole=(x0, x1, y0, y1) == (0, W, 0, H))
    if ring_xyr is not None:
        x, y, r = ring_xyr
        # pictures are shown flipped (row 0 at the bottom), so the top of the view is y1
        info["ring"] = ((x - x0) / (x1 - x0), (y1 - y) / (y1 - y0), r / (x1 - x0))
    if res["colour"]:
        if "_maps" not in res:
            ratio, n = star_ratio(res["original"], res["discs"], res["fw"])
            red, bg = emission_maps(res["original"], ratio)
            red_s, bg_s = emission_maps(res["channels"], ratio)
            res["_maps"] = (ratio, n, (red, bg, red_s, bg_s))
        ratio, n, (red, bg, red_s, bg_s) = res["_maps"]
        info.update(ratio=ratio, ratio_stars=n)
        views += [("Red emission (H-alpha, [N II])", _png([red], sl, True)),
                  ("Blue-green emission ([O III])", _png([bg], sl, True)),
                  ("Red emission, stars removed", _png([red_s], sl, True)),
                  ("Blue-green emission, stars removed", _png([bg_s], sl, True))]
        info["maps"] = (red, bg, red_s, bg_s)
    views.append(("Where it was changed (check this)", _changes_png(res, sl, (x0, y0), step)))
    info["flags"] = res["flags"]
    info["result"] = res
    return views, info


def build(sol, centre_xy=None, half_px=None, max_px=900, protect_ellipse=None):
    """Both steps in one (as before Session 29e)."""
    return views_from(prepare(sol, protect_ellipse), centre_xy, half_px, max_px)


def _changes_png(res, sl, origin, step):
    """The original, dimmed, with every changed pixel shown: orange = filled (no real data there), blue =
    glow subtracted (real data, corrected), and red rings round anything the artefact check flagged."""
    from PIL import Image, ImageDraw
    o = np.clip(np.stack(res["original"]), 0, 1) ** (1 / GAMMA) if res["colour"] else None
    grey = (o.mean(axis=0) if o is not None else np.asarray(res["original"][0], float))[sl]
    grey = np.clip((grey - np.percentile(grey, 1)) / (np.percentile(grey, 99.5) - np.percentile(grey, 1) + 1e-9), 0, 1)
    base = np.dstack([grey * 0.55] * 3)
    hole = res["mask"][sl]
    H, W = res["mask"].shape
    glow = np.zeros((H, W), bool)
    for x, y, r in res.get("halos", []):
        R = int(r + 1)
        a0, a1, b0, b1 = max(0, int(x) - R), min(W, int(x) + R + 1), max(0, int(y) - R), min(H, int(y) + R + 1)
        yy, xx = np.mgrid[b0:b1, a0:a1]
        glow[b0:b1, a0:a1] |= np.hypot(xx - x, yy - y) <= r
    glow = glow[sl] & ~hole
    base[hole] = base[hole] * 0.5 + np.array([1.0, 0.55, 0.1]) * 0.5
    base[glow] = base[glow] * 0.6 + np.array([0.25, 0.55, 1.0]) * 0.4
    img = Image.fromarray(np.flipud((np.clip(base, 0, 1) * 255).astype(np.uint8)))
    dr = ImageDraw.Draw(img)
    h = img.size[1]
    for x, y in res["flags"]["remnants"]:
        px, py = (x - origin[0]) / step, (y - origin[1]) / step
        if 0 <= px < img.size[0] and 0 <= py < h:
            dr.ellipse([px - 7, h - 1 - py - 7, px + 7, h - 1 - py + 7], outline=(255, 59, 48), width=2)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def flags_text(flags):
    """Plain words for the artefact check."""
    out = [f"{100 * flags['covered']:.0f}% of the picture filled (orange in 'Where it was changed')"]
    if flags["reconstructed"] > 0.005:
        out.append(f"{100 * flags['reconstructed']:.1f}% is more than two star widths from any real pixel: "
                   "smooth there, any fine detail under those stars is not real data")
    n = len(flags["remnants"])
    out.append(f"{n} small leftover{'s' if n != 1 else ''} of stars (red rings)" if n else "no leftovers of stars found")
    if flags["brighter"]:
        out.append(f"WARNING: {flags['brighter']} filled pixels came out brighter than everything around them")
    if flags.get("darker"):
        out.append(f"note: {flags['darker']} filled pixels came out darker than everything around them")
    return out


def _png(chans, sl, symmetric=False):
    from PIL import Image
    if symmetric:
        from scipy import ndimage
        d = ndimage.gaussian_filter(np.asarray(chans[0], float), 1.0)[sl]
        s = _sky_sigma(d)
        # sky grey, emission light, deficit dark; a soft (arcsinh) scale so faint emission shows while the
        # bright parts are not flattened
        top = max(10 * s, float(np.percentile(np.abs(d), 99.7)))
        x = 0.5 + 0.5 * np.arcsinh(d / (2 * s)) / np.arcsinh(top / (2 * s))
        x = np.clip(x, 0, 1)
        img = Image.fromarray(np.flipud((x * 255).astype(np.uint8)))
    else:
        out = []
        for c in chans:
            c = np.clip(np.asarray(c, float)[sl], 0, None) ** (1 / GAMMA) if len(chans) == 3 else np.asarray(c, float)[sl]
            if len(chans) == 1:
                lo, hi = np.percentile(c, [1, 99.8])
                c = np.clip((c - lo) / (hi - lo + 1e-12), 0, 1)
            out.append(np.clip(c, 0, 1))
        a = np.dstack(out) if len(out) == 3 else out[0]
        img = Image.fromarray(np.flipud((a * 255).astype(np.uint8)))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def html(views, info, uid, width=560):
    import json
    uid = str(uid)
    opts = "".join(f"<option value='{i}'>{lab}</option>" for i, (lab, _) in enumerate(views))
    data = json.dumps([p for _, p in views])
    note = (f"{info['stars']} stars covered (typical star {info['fw']:.1f} px across)"
            + (f"; stars' red / blue-green ratio {info['ratio']:.2f} from {info['ratio_stars']} unsaturated stars"
               if info.get("colour") else "; emission maps need a colour image"))
    btn = ("background:#15181B;color:#E6E2D8;border:1px solid #33383F;border-radius:0;padding:6px 12px;"
           "font-size:12px;cursor:pointer;margin-left:6px")
    ring = ""
    if info.get("ring"):
        fx, fy, fr = info["ring"]
        d = max(1.6, 200 * fr)    # diameter in % of the width; never smaller than a visible mark
        ring = (f"<div title='target' style='position:absolute;left:{100 * fx:.2f}%;top:{100 * fy:.2f}%;"
                f"width:{d:.2f}%;aspect-ratio:1;transform:translate(-50%,-50%);border:1px solid #E8A33D;"
                f"border-radius:50%;pointer-events:none;box-shadow:0 0 0 1px rgba(0,0,0,.5)'></div>")
    flag_html = "<br>".join(("<span style='color:#E8A33D'>" + t + "</span>") if t.startswith(("WARNING", "note"))
                            else t for t in flags_text(info["flags"])) if info.get("flags") else ""
    return f"""
<div style='font-family:-apple-system,Segoe UI,sans-serif;color:#E6E2D8;font-size:12px'>
 <div style='display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start'>
  <div>
   <div style='position:relative;width:{width}px;max-width:90vw'>
    <img id='v{uid}' style='width:100%;border-radius:0;background:#000;display:block'>{ring}
   </div>
   <div style='margin-top:8px'>
    <select id='s{uid}' style='background:#15181B;color:#E6E2D8;border-radius:0;padding:4px'>{opts}</select>
    <button id='p{uid}' style='{btn}'>Blink with original</button>
   </div>
  </div>
  <div style='max-width:360px;line-height:1.6;color:#A3A8AE'>
   <div style='color:#E8A33D;margin-bottom:4px'>Viewing aids only</div>
   {note}.{' Whole image; the amber ring is the target.' if info.get('whole') and info.get('ring') else (' Whole image.' if info.get('whole') else '')}<br><br>
   Stars removed: faint and ordinary stars are filled smoothly from all sides; the glow of burnt-out stars
   is measured ring by ring and subtracted, so the nebula under it stays real data. Nothing else changes.<br>
   Emission maps: grey is sky, lighter is more light in that colour than the stars have, darker is less.
   A star whose colour differs from the average leaves a small mark.<br><br>
   Measurements and verdicts always use your original image.<br><br>
   <span style='color:#E8A33D'>Artefact check</span><br>{flag_html}
  </div>
 </div>
</div>
<script>
(function(){{
 const V = {data}; const img = document.getElementById('v{uid}'), s = document.getElementById('s{uid}');
 const p = document.getElementById('p{uid}'); let t = null;
 function show(){{ img.src = V[+s.value]; }}
 s.onchange = show;
 p.onclick = () => {{
  if (t) {{ clearInterval(t); t = null; p.textContent = 'Blink with original'; show(); return; }}
  p.textContent = 'Stop'; let on = false;
  t = setInterval(() => {{ on = !on; img.src = on ? V[0] : V[+s.value]; }}, 700);
 }};
 show();
}})();
</script>"""


def figure_png(views, title):
    """A still for the submission pack: every view side by side."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    n = len(views)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4.2 * rows), facecolor="black")
    axes = np.atleast_1d(axes).ravel()
    for ax, (lab, uri) in zip(axes, views):
        ax.imshow(Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))), cmap="gray", vmin=0, vmax=255)
        ax.set_title(lab, color="white", fontsize=9)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("black")
    fig.suptitle(title + " (viewing aids only)", color="white", fontsize=10)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, facecolor="black", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()
