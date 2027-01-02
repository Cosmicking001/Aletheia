"""
aletheia_shells: finds small round shells in a solved picture by itself (Session 53)

Nothing is clicked or drawn. The full-size picture is searched (not the reduced copy on the screen) for round glows
from about 10" up to a few arcminutes, in whatever colour they are. Simple rules only, no trained network:

1. judge_colours: what the colours of this picture mean. HOO, SHO or unsure; then red / teal / blue / green / white light
   can be named H-alpha or [O III]. Blue and teal are [O III] in both palettes; only green and orange depend on it.
2. Stars are flattened with an opening a little wider than a star, then round glows are searched at many sizes in five
   versions of the picture: brightness, teal, red, green and blue light, each with the stars' own colour taken out.
3. Every glow must pass these, each with its number kept:
   - wider than stars: compared with real stars of the same brightness in the same picture (this removes star halos);
   - light on every side (not a filament or the edge of a cloud);
   - stands out from the structure around it (not one knot among many).
4. Grade A, B or C from those numbers. C is "weak" and is listed apart.

Pixel convention: as aletheia_smudge: row 0 is the top; sol["to_world"](x, H-1-row) gives RA, Dec for the reduced copy.
"""
import numpy as np

SIZES_ARCSEC = (8, 11, 15, 21, 30, 42, 60, 85, 120, 170)     # diameters searched
STAR_WIDTHS = 2.6                                             # a shell must be at least this many star widths across
MAX_FULL = 9000                                               # longest side read at full size


MAX_PIXELS = 40e6                                     # larger pictures are searched with pixels put together


def _mad(a):
    a = a[np.isfinite(a)]
    return float(1.4826 * np.median(np.abs(a - np.median(a)))) + 1e-9 if a.size else 1e-9


def _flat(a, size):
    """a minus its wide background (median over about size pixels, done on a reduced copy)."""
    from scipy import ndimage
    H, W = a.shape
    f = max(1, int(size // 13))
    h, w = H // f, W // f
    s = a[: h * f, : w * f].reshape(h, f, w, f).mean((1, 3))
    b = ndimage.median_filter(s, 13, mode="reflect")
    yy = (np.arange(H) + .5) / f - .5
    xx = (np.arange(W) + .5) / f - .5
    b = ndimage.map_coordinates(b, np.meshgrid(yy, xx, indexing="ij"), order=1, mode="nearest") if f > 1 else b
    return a - b


def _bin(a, f):
    if f <= 1:
        return a
    h, w = a.shape[0] // f, a.shape[1] // f
    return a[: h * f, : w * f].reshape(h, f, w, f).mean((1, 3))


# ------------------------------------------------------------------------------------------------ stars
def star_list(L, nmax=4000):
    """Local peaks of the brightness: x, y, height above the surroundings; and the usual star width (FWHM, px)."""
    from scipy import ndimage
    g = ndimage.gaussian_filter(L, 1.0)
    hp = g - ndimage.uniform_filter(ndimage.minimum_filter(ndimage.gaussian_filter(g, 1.5)[::1, ::1], 15), 15)
    sig = _mad(hp[::3, ::3])
    pk = (g == ndimage.maximum_filter(g, 7)) & (hp > 8 * sig)
    y, x = np.nonzero(pk)
    if not len(x):
        return np.zeros((0, 3)), 3.0
    h = hp[y, x]
    o = np.argsort(-h)
    if len(o) > nmax:                                   # bright ones first, the rest evenly over brightness
        o = np.unique(np.r_[o[: nmax // 2], o[np.linspace(nmax // 2, len(o) - 1, nmax // 2).astype(int)]])
    x, y, h = x[o], y[o], h[o]
    m = 10
    ok = (x >= m) & (y >= m) & (x < L.shape[1] - m) & (y < L.shape[0] - m)
    x, y, h = x[ok], y[ok], h[ok]
    # width from the area above half height, for unsaturated, well exposed stars
    fw = []
    top = np.percentile(L, 99.97)
    for xi, yi in list(zip(x, y))[:: max(1, len(x) // 500)]:
        s = L[yi - m:yi + m + 1, xi - m:xi + m + 1]
        b = np.percentile(s, 25)
        if s[m, m] > .93 * top or s[m, m] - b < 12 * sig:
            continue
        lab, _n = ndimage.label(s > b + .5 * (s[m, m] - b))
        a = (lab == lab[m, m]).sum()
        if 3 < a < 150:
            fw.append(2 * np.sqrt(a / np.pi))
    return np.c_[x, y, h], float(np.clip(np.median(fw), 1.6, 12)) if len(fw) > 8 else 3.0


def _annuli(radii):
    n = int(np.ceil(max(r for _a, r in radii))) + 1
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
    rr = np.hypot(xx, yy)
    return n, [np.flatnonzero((rr >= a) & (rr < b)) for a, b in radii]


def _profiles(a, xy, radii):
    """Median in each annulus round every point: (points, annuli). The median ignores neighbouring stars."""
    n, idx = _annuli(radii)
    p = np.pad(a, n, mode="reflect")
    out = np.empty((len(xy), len(radii)), np.float32)
    for k, (x, y) in enumerate(xy):
        s = p[int(round(y)):int(round(y)) + 2 * n + 1, int(round(x)):int(round(x)) + 2 * n + 1].ravel()
        out[k] = [np.median(s[i]) for i in idx]
    return out


# ------------------------------------------------------------------------------------------------ colours
def judge_colours(rgb, palette=None):
    """What the colours mean. Returns dict(palette 'HOO' | 'SHO' | 'unsure', sure 0..1, neutral (r, g, b gains that make
    the stars white), text). palette given: your own choice is used."""
    from scipy import ndimage
    a = np.asarray(rgb, np.float32)
    f = max(1, int(max(a.shape[:2]) // 900))
    small = np.stack([_bin(a[..., c], f) for c in range(3)], -1)
    flat = np.stack([c - np.percentile(c, 8) for c in np.moveaxis(small, -1, 0)], -1)
    L = flat.mean(-1)
    star = L - ndimage.median_filter(L, 9)
    bright = (star > np.percentile(star, 99)) & (small.max(-1) < 250)
    med = np.maximum(np.median(flat[bright], 0), 1) if bright.sum() > 30 else np.ones(3)
    gain = med.mean() / med
    d = np.stack([ndimage.median_filter(flat[..., c], 11) for c in range(3)], -1) * gain          # the clouds alone
    sat = d.max(-1) - d.min(-1)
    noise = 3 * _mad(star)
    on = sat > max(4.0, noise, np.percentile(sat, 55))
    out = dict(palette="unsure", sure=0.0, neutral=[float(x) for x in gain], shares={})
    if on.mean() > .02:
        r, g, b = (d[on][:, k] for k in range(3))
        hue = (np.degrees(np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)) + 360) % 360
        w = sat[on]
        share = lambda lo, hi: float(w[((hue - lo) % 360) < (hi - lo)].sum() / w.sum())
        red, gold, blue = share(315, 385), share(25, 150), share(150, 265)
        out["shares"] = dict(red=round(red, 2), gold_green=round(gold, 2), teal_blue=round(blue, 2))
        if gold > .25 and gold > 1.3 * red:
            out.update(palette="SHO", sure=round(float(np.clip((gold - red) / .6, .3, 1)), 2))
        elif red > .2 or blue > .5:
            out.update(palette="HOO", sure=round(float(np.clip((red + .6 * blue - gold) / .8, .3, 1)), 2))
    if palette in ("HOO", "SHO"):
        out.update(palette=palette, sure=1.0, chosen=True)
    out["text"] = {"HOO": "Red is H-alpha; blue, teal and green are [O III]",
                   "SHO": "Green and gold are H-alpha; blue and teal are [O III]; deep red is [S II]",
                   "unsure": "The colours could not be read for certain: only blue and teal are called [O III]"}[out["palette"]]
    return out


def name_light(excess, colours):
    """(words, line) for the colour of a glow (r, g, b above its surroundings, stars made white)."""
    r, g, b = (max(0.0, float(v)) for v in excess)
    top = max(r, g, b)
    if top <= 0:
        return "no colour", ""
    sat = (top - min(r, g, b)) / top
    if sat < .28:
        return "white", "both or continuum"
    hue = (np.degrees(np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)) + 360) % 360
    pal = colours["palette"]
    if pal == "SHO" and 130 <= hue < 172:
        return "blue-green", "[O III] or H-alpha"
    if 150 <= hue < 262:
        return ("teal" if hue < 200 else "blue"), "[O III]"
    if 262 <= hue < 318:
        return "violet", "H-alpha and [O III]"
    if hue >= 318 or hue < 22:
        return "red", {"SHO": "[S II]"}.get(pal, "H-alpha")
    if 22 <= hue < 75:
        return "gold", "H-alpha"
    return "green", {"HOO": "[O III]", "SHO": "H-alpha"}.get(pal, "H-alpha or [O III]")


# ------------------------------------------------------------------------------------------------ the search
def search(rgb, scale, colours=None, progress=None, palette=None):
    """All glows of one picture (array H x W x 3 or H x W; scale in arcsec per pixel). Returns (finds, info)."""
    from scipy import ndimage
    say = progress or (lambda m: None)
    a = np.asarray(rgb, np.float32)
    mono = a.ndim == 2
    if mono:
        lo, hi = np.nanpercentile(a, [.5, 99.9])
        a = np.clip((a - lo) / (hi - lo + 1e-9), 0, 1.2) * 255
        a = np.nan_to_num(a)[..., None].repeat(3, -1)
    H, W = a.shape[:2]
    say("judging the colours")
    colours = colours or judge_colours(a, palette)
    if mono:
        colours = dict(colours, palette="unsure", text="One-colour picture: the light cannot be named", mono=True)
    a = a * np.asarray(colours["neutral"], np.float32) if not mono else a
    L = a.mean(-1)
    say("measuring the stars")
    stars, fw = star_list(L)
    grain = _mad((ndimage.gaussian_filter(L, .4 * fw) - ndimage.gaussian_filter(L, 2 * fw))[::2, ::2])   # a carpet of stars
    r_op = max(1.5, 1.2 * fw)
    n = int(np.ceil(r_op))
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
    foot = np.hypot(xx, yy) <= r_op
    op = [ndimage.grey_opening(ndimage.gaussian_filter(a[..., c], .6), footprint=foot) for c in range(1 if mono else 3)]
    burnt = L >= min(250.0, np.percentile(L, 99.995))
    smallest = STAR_WIDTHS * fw * scale
    cand = []
    for d in SIZES_ARCSEC:
        if d < smallest or d / scale > min(H, W) / 5:
            continue
        say(f"looking for glows about {d}\" across")
        f = max(1, int(d / 2 / scale // 5))
        r = d / 2 / scale / f
        C = [_flat(_bin(c, f), max(40, 7 * r)) for c in op]
        if mono:
            maps = [("white", C[0])]
        else:
            R, G, B = C
            maps = [("white", (R + G + B) / 3), ("teal", .5 * (G + B) - R), ("red", R - .5 * (G + B)),
                    ("green", G - .5 * (R + B)), ("blue", B - .5 * (R + G))]
        for name, M in maps:
            S = ndimage.gaussian_filter(M, .55 * r) - ndimage.gaussian_filter(M, 1.25 * r)       # a round glow of this size
            sg = max(_mad(S[::2, ::2]), .06)
            pk = (S == ndimage.maximum_filter(S, size=max(3, int(r) | 1))) & (S > 5 * sg)
            y, x = np.nonzero(pk)
            v = S[y, x] / sg
            o = np.argsort(-v)[:900]
            cand += [(float((x[i] + .5) * f - .5), float((y[i] + .5) * f - .5), d, name, float(v[i])) for i in o]
    say(f"{len(cand)} glows, checking each against the stars")
    finds = _check(a, L, op, cand, stars, fw, scale, burnt, colours, mono) if cand else []
    info = dict(stars=len(stars), star_width=round(fw * scale, 2), scale=scale, colours=colours, looked_at=len(cand),
                smallest=round(smallest, 1), crowded=bool(not mono and grain > 4))
    return finds, info


def _halos(a, stars, fw, reach):
    """For each channel: heights (bin centres) and the median light of stars of that height at 0, 1, 2 ... pixels."""
    n = int(reach)
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
    rr = np.hypot(xx, yy)
    idx = [np.flatnonzero((rr >= q - .5) & (rr < q + .5)) for q in range(n + 1)]
    H, W = a.shape[:2]
    st = stars[(stars[:, 0] > n) & (stars[:, 1] > n) & (stars[:, 0] < W - n - 1) & (stars[:, 1] < H - n - 1)]
    st = st[np.argsort(-st[:, 2])]
    st = np.r_[st[:250], st[250:][:: max(1, (len(st) - 250) // 450)]] if len(st) > 250 else st
    out = []
    for k in range(a.shape[2]):
        pr = []
        for x, y, _h in st.astype(int):
            s = a[y - n:y + n + 1, x - n:x + n + 1, k].ravel()
            v = np.array([np.median(s[i]) for i in idx])
            pr.append(v - np.median(v[-max(3, n // 5):]))
        pr = np.array(pr)
        if len(pr) < 30:
            out.append(None)
            continue
        h = pr[:, 0]
        o = np.argsort(h)
        groups = np.array_split(o, min(16, len(o) // 12))
        out.append((np.array([np.median(h[g]) for g in groups]), np.array([np.median(pr[g], 0) for g in groups]),
                    np.array([[_mad(pr[g][:, q]) for q in range(n + 1)] for g in groups])))
    return out


def _star_light(table, h, lo, hi):
    """(median light, scatter) of a star of height h between lo and hi pixels from its middle."""
    if table is None:
        return 0.0, 0.0
    hs, med, sig = table
    q = slice(int(max(0, lo)), int(min(med.shape[1], max(lo + 1, hi + 1))))
    m, s = med[:, q], sig[:, q]
    if m.shape[1] == 0:
        return 0.0, 0.0
    m, s = np.median(m, 1), np.median(s, 1)
    k = max(1.0, h / hs[-1]) if hs[-1] > 0 else 1.0
    return float(np.interp(h, hs, m) * k), float(np.interp(h, hs, s) * k)


def _clumps(c, x, y, r, fw, stars):
    """How far this glow stands above the other clumps of its size in the (star-free) light around it: about 1 inside a
    nebula that is full of knots and strands."""
    from scipy import ndimage
    w = int(max(7 * r, 25 * fw))
    x0, y0 = max(0, int(x) - w), max(0, int(y) - w)
    b = c[y0:int(y) + w, x0:int(x) + w]
    f = max(1, int(r // 6))
    b = _bin(b, f)
    yy, xx = np.mgrid[:b.shape[0], :b.shape[1]]
    q = np.hypot((xx + .5) * f - .5 + x0 - x, (yy + .5) * f - .5 + y0 - y)
    D = ndimage.gaussian_filter(b, .55 * r / f) - ndimage.gaussian_filter(b, 1.25 * r / f)
    free = np.ones(b.shape, bool)                       # what is left of the stars is not a clump
    near = stars[(stars[:, 0] > x0) & (stars[:, 1] > y0) & (stars[:, 0] < x0 + f * b.shape[1] - 1) & (stars[:, 1] < y0 + f * b.shape[0] - 1)]
    if len(near):
        m = np.ones(b.shape, bool)
        m[((near[:, 1] - y0) / f).astype(int), ((near[:, 0] - x0) / f).astype(int)] = False
        away = ndimage.distance_transform_edt(m) * f
        for reach in (1.6 * fw + .5 * r, 1.2 * fw, 0):
            free = away > reach
            if free.mean() > .25:
                break
    inn, out = D[q < max(.5 * r, f)], D[(q > 1.8 * r) & free]
    if not inn.size or out.size < 50:
        return 0.0
    return float(np.clip(inn.max() / (np.percentile(out, 97) + .02), 0, 99))


WHY = None                                             # a list here collects why a place was turned down (tests only)


def _why(*r):
    if WHY is not None:
        WHY.append(r)


def _check(a, L, op, cand, stars, fw, scale, burnt, colours, mono):
    from scipy import ndimage
    H, W = L.shape
    out = []
    bright = stars[np.argsort(-stars[:, 2])] if len(stars) else stars
    nch = 1 if mono else 3
    As = [ndimage.gaussian_filter(a[..., k], .6) for k in range(nch)]
    halo = _halos(a[..., :nch], stars, fw, int(max(12, min(70, 12 * fw)))) if len(stars) > 40 else [None] * nch
    full = np.array([min(235.0 * (1.0 if mono else colours["neutral"][k]), .9 * float(np.percentile(a[..., k], 99.99))) for k in range(nch)])
    floor = [float(np.percentile(a[::4, ::4, k], 15)) for k in range(nch)]
    for d in sorted({c[2] for c in cand}):
        cs = [c for c in cand if c[2] == d]
        r = d / 2 / scale
        if r > 24:                                     # big ones on a reduced copy: same numbers, much faster
            f = int(r // 12)
        else:
            f = 1
        ch = [_bin(a[..., k], f) for k in range(nch)]
        rr = r / f
        rings = [(0, .3 * rr), (.3 * rr, .62 * rr), (.62 * rr, .98 * rr), (1.45 * rr, 2.1 * rr)]
        rings[0] = (0, max(1.0, rings[0][1]))
        xy = np.array([((c[0] + .5) / f - .5, (c[1] + .5) / f - .5) for c in cs])
        ok = (xy[:, 0] > 2.3 * rr) & (xy[:, 1] > 2.3 * rr) & (xy[:, 0] < W / f - 2.3 * rr) & (xy[:, 1] < H / f - 2.3 * rr)
        xy, cs = xy[ok], [c for c, o in zip(cs, ok) if o]
        if not len(cs):
            continue
        P = np.stack([_profiles(c, xy, rings) for c in ch], 2)          # glow, ring, channel
        E = P[:, :3] - P[:, 3:4]                                         # above its own surroundings
        # noise of a ring mean in empty sky
        rng = np.random.default_rng(1)
        exy = np.c_[rng.uniform(2.3 * rr, W / f - 2.3 * rr, 500), rng.uniform(2.3 * rr, H / f - 2.3 * rr, 500)]
        ES = np.stack([_profiles(c, exy, rings) for c in ch], 2)
        ES = ES[:, :3] - ES[:, 3:4]
        for i, c in enumerate(cs):
            e = E[i]                                                     # rings x channels
            body = .45 * e[1] + .55 * e[2]
            k = int(np.argmax(body))                                     # the channel it is seen best in
            if body[k] <= 0:
                continue
            sky = _mad(.45 * ES[:, 1, k] + .55 * ES[:, 2, k])
            # every bright point in or beside the glow: how much of this light would that star alone give here?
            x, y = c[0], c[1]
            m = int(np.ceil(1.5 * r + 2 * fw))
            X0, Y0 = int(round(x)), int(round(y))
            by, bx = max(0, Y0 - m), max(0, X0 - m)
            s = As[k][by:Y0 + m + 1, bx:X0 + m + 1]
            base = float(P[i, 3, k])
            # only the sharp, point-like part of the light counts as a star: a shell's own rim must not
            sharp = np.where(s > 225, s - base, s - op[k][by:Y0 + m + 1, bx:X0 + m + 1])
            pk = np.argwhere((s == ndimage.maximum_filter(s, 5)) & (sharp > max(2.0, 1.2 * body[k])))
            star_med, star_sig, middle = 0.0, 0.0, 0.0
            pts = sorted(((float(sharp[v, u]), u + bx, v + by) for v, u in pk), reverse=True)[:6]
            for h, u, v in pts:
                dist = float(np.hypot(u - x, v - y))
                if dist < .4 * r:
                    m_, s_ = _star_light(halo[k], h, .3 * r, .98 * r)
                    middle = max(middle, h)
                else:
                    m_, s_ = _star_light(halo[k], h, max(0, dist - .7 * r), dist + .5 * r)
                    m_ *= .8
                star_med, star_sig = star_med + m_, max(star_sig, s_)
            star_sig = np.sqrt(star_sig ** 2 + sky ** 2 + (.3 * star_med) ** 2) + .15
            wide = (body[k] - star_med) / star_sig                       # more light than the stars there can give, in sigma
            snr = body[k] / max(sky, .15)
            if wide < 3 or snr < 4 or star_med > .5 * body[k]:
                _why(x, y, d, 'star', wide, snr, star_med / body[k])
                continue
            crowd = sum(h > 2 * body[k] for h, _u, _v in pts)
            # light on every side
            n = int(np.ceil(2.1 * rr))
            x0, y0 = int(round(xy[i, 0])), int(round(xy[i, 1]))
            yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
            box = ch[k][y0 - n:y0 + n + 1, x0 - n:x0 + n + 1]
            if box.shape != xx.shape:
                continue
            q, th = np.hypot(xx, yy), np.arctan2(yy, xx)
            sides, outs = [], []
            for t in range(8):
                w = np.abs(np.angle(np.exp(1j * (th - t * np.pi / 4)))) < np.pi / 8 + .05
                i_, o_ = box[w & (q > .25 * rr) & (q <= .95 * rr)], box[w & (q > 1.35 * rr) & (q <= 2.1 * rr)]
                sides.append(np.median(i_) - np.median(o_) if i_.size and o_.size else 0)
                outs.append(np.median(o_) if o_.size else base)
            sides = np.array(sides) / body[k]
            round_ = float(np.clip(np.mean(np.clip(sides, 0, 1.2)) - .6 * np.std(sides), 0, 1))
            if np.sort(sides)[1] < .25 or round_ < .35:           # 7 of 8 sides at least
                _why(x, y, d, 'sides', np.sort(sides)[1], round_)
                continue
            # does the light go on past the circle on some side? Then it is a strand or an edge of something larger.
            outs = np.array(outs)
            leak = float((np.sort(outs)[-2:].mean() - np.percentile(outs, 30)) / body[k])
            if leak > .55:
                _why(x, y, d, 'leak', leak)
                continue
            # a star's light falls away steeply from the middle; a shell or disc keeps its light out to the edge
            fall = float(e[1, k] / max(e[2, k], 1e-3))
            j = int(max(1, .45 * r))
            core = np.max([A_[max(0, Y0 - j):Y0 + j + 1, max(0, X0 - j):X0 + j + 1] for A_ in As])
            if d / scale < 12 * fw and fall > 1.12 and np.mean(core > full[:, None, None]) > .12:                 # a burnt-out star and its halo
                _why(x, y, d, 'burnt core', fall)
                continue
            peaked = float(e[0, k] / max(e[2, k], 1e-3))
            if fall > 1.5 and peaked > 1.8:                              # measured: 96 of 100 shells stay below, stars do not
                _why(x, y, d, 'star shape', fall, peaked)
                continue
            inside = sum(h > 1.5 * body[k] and np.hypot(u - x, v - y) < r + .5 * fw for h, u, v in pts)
            if inside >= 2 and d / scale < 7 * fw and fall * peaked > 1.3:
                _why(x, y, d, 'star group', inside)
                continue
            pale = float(np.min(body) / body[k]) if not mono else 0.0     # 1 = white, like starlight
            # how lumpy is the neighbourhood at this size: the same measure at 16 places around it
            ang = np.arange(16) * np.pi / 8
            far = np.r_[np.c_[xy[i, 0] + 3.3 * rr * np.cos(ang[::2]), xy[i, 1] + 3.3 * rr * np.sin(ang[::2])],
                        np.c_[xy[i, 0] + 5 * rr * np.cos(ang[1::2]), xy[i, 1] + 5 * rr * np.sin(ang[1::2])]]
            far = far[(far[:, 0] > 2.3 * rr) & (far[:, 1] > 2.3 * rr) & (far[:, 0] < W / f - 2.3 * rr) & (far[:, 1] < H / f - 2.3 * rr)]
            if len(far) < 5:
                continue
            F = _profiles(ch[k], far, rings)
            fb = .45 * (F[:, 1] - F[:, 3]) + .55 * (F[:, 2] - F[:, 3])
            alone = float(body[k] / (np.sqrt(np.mean(np.sort(np.abs(fb))[:-2] ** 2)) + .25 * sky + .1))
            # a burnt-out star inside or close by: its halo and reflections are not a shell
            m = int(1.2 * r)
            if burnt[max(0, int(y) - m):int(y) + m + 1, max(0, int(x) - m):int(x) + m + 1].sum() > max(3, .9 * fw ** 2):
                _why(x, y, d, 'burnt')
                continue
            if len(bright):
                b = bright[:60]
                dist = np.hypot(b[:, 0] - x, b[:, 1] - y)
                if np.any((dist > .5 * fw) & (dist < 7 * fw) & (b[:, 2] > 25 * body[k]) & (b[:, 2] > 120)):
                    _why(x, y, d, 'bright star near')
                    continue
            hollow = float(e[2, k] / max(e[0, k], 1e-3)) if middle < 4 * body[k] else None    # rim against middle
            embedded = max(0.0, base - floor[k]) / body[k]               # how bright the cloud is that it sits in
            hue, line = ("white", "") if mono else name_light(body, colours)
            out.append(dict(px=x, py=y, diameter_arcsec=float(d), wide=round(float(wide), 1), snr=round(float(snr), 1),
                            roundness=round(round_, 2), alone=round(alone, 1), level=round(float(body[k]), 2), colour=hue, light=line,
                            star_inside=bool(middle > 0), embedded=round(float(embedded), 1), leak=round(leak, 2), fall=round(fall, 2), peaked=round(peaked, 2), pale=round(pale, 2), crowd=int(crowd), shell=bool(hollow and hollow > 1.05),
                            rgb=[round(float(v), 2) for v in body], map=c[3]))
    for o in out:
        s = (np.clip((o["wide"] - 3) / 9, 0, 1) * .32 + np.clip((o["alone"] - 1.5) / 6, 0, 1) * .36
             + np.clip((o["roundness"] - .35) / .45, 0, 1) * .20 + np.clip((o["snr"] - 4) / 16, 0, 1) * .12)
        s -= .05 * np.clip(o["embedded"] - 2, 0, 5) + .06 * np.clip(o["crowd"] - 2, 0, 3) + .5 * np.clip(o["leak"] - .2, 0, .4)
        if o["pale"] > .45 and o["peaked"] > 1.6 or o["peaked"] > 3.5 and not o["star_inside"]:
            s = min(s, .45)                             # a white blob brightest in its middle: star or galaxy
        o["score"] = round(float(max(0, s)), 3)
    out.sort(key=lambda o: -o["score"])
    keep = []
    for o in out:                                       # one entry per place, at its best size
        if all(np.hypot(o["px"] - k["px"], o["py"] - k["py"]) > .55 * max(o["diameter_arcsec"], k["diameter_arcsec"]) / scale for k in keep):
            keep.append(o)
    for o in keep:
        o["grade"] = "A" if o["score"] >= .72 and o["alone"] >= 4 and o["wide"] >= 7 else "B" if o["score"] >= .5 and o["alone"] >= 2.5 else "C"
        o["clumps"] = None
        if o["grade"] != "C":
            o["clumps"] = round(_clumps(op[int(np.argmax(o["rgb"])) % nch], o["px"], o["py"], o["diameter_arcsec"] / 2 / scale, fw, stars), 1)
            if o["clumps"] < 2.0:                       # measured: real objects 4.6 to 19, knots of a remnant 1 to 2
                o["grade"] = "C"
            elif o["clumps"] < 3.5 and o["grade"] == "A":
                o["grade"] = "B"
            if o["pale"] > .45 and o["peaked"] > 1.35 and o["diameter_arcsec"] / scale < 5 * fw:
                o["grade"] = "C"                        # small, white and brightest in its middle: most often a star
    return keep


# ------------------------------------------------------------------------------------------------ for the app
def search_file(path, factor, scale_shown, palette=None, progress=None):
    """Reads the picture at its full size and searches it. px, py of the finds are pixels of that full picture."""
    import aletheia_upload as up
    grey, rgb, _h = up.read_image(path)                       # rows bottom to top
    a = (rgb if rgb is not None else grey)[::-1]
    f = 1
    while a.shape[0] * a.shape[1] / f ** 2 > MAX_PIXELS:      # a very large picture: 2 x 2 pixels together
        f += 1
    if f > 1:
        a = _bin(np.asarray(a, np.float32), f) if a.ndim == 2 else np.stack([_bin(np.asarray(a[..., k], np.float32), f) for k in range(3)], -1)
    finds, info = search(a, scale_shown / factor * f, palette=palette, progress=progress)
    order = lambda q: ("ABC".index(q["grade"]), -q["score"])
    for q in sorted(finds, key=order)[:40]:                   # the close-ups of the lens, cut at full sharpness
        q["lens"], q["span"] = _lens(a, q, scale_shown / factor * f)
    for q in finds:
        q["px"], q["py"] = (q["px"] + .5) * f - .5, (q["py"] + .5) * f - .5
        q.pop("map", None)
    info["full_height"], info["binned"] = int(grey.shape[0]), f
    return finds, info


def _lens(a, q, scale, side=440):
    """(JPEG as base64, width in arcsec) of a square round one find, for the zoom lens. a: full picture, row 0 = top."""
    import base64
    import io

    from PIL import Image
    h = int(round(max(1.6 * q["diameter_arcsec"] / scale, 18)))
    x, y = int(round(q["px"])), int(round(q["py"]))
    b = np.asarray(a[max(0, y - h):y + h + 1, max(0, x - h):x + h + 1], np.float32)
    lo, hi = float(np.nanpercentile(b, .5)), float(np.nanpercentile(b, 99.7))
    if b.ndim == 3:
        hi = max(hi, lo + 50)                                 # empty sky is not blown up to noise
    b = np.nan_to_num((b - lo) / (hi - lo + 1e-9))
    pad = ((max(0, h - y), max(0, y + h + 1 - a.shape[0])), (max(0, h - x), max(0, x + h + 1 - a.shape[1])))
    b = np.pad(b, pad + ((0, 0),) * (b.ndim - 2))             # at the picture's edge the rest stays black
    im = Image.fromarray((np.clip(b, 0, 1) * 255).astype("uint8")).convert("RGB").resize((side, side), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode(), (2 * h + 1) * scale


def _hms(ra, dec):
    t = round((ra % 360) / 15 * 360000) % (24 * 360000)       # hundredths of a second
    d = round(abs(dec) * 36000)                               # tenths of an arcsecond
    return (f"{t // 360000:02d}:{t // 6000 % 60:02d}:{t % 6000 / 100:05.2f}",
            f"{'-' if dec < 0 else '+'}{d // 36000:02d}:{d // 600 % 60:02d}:{d % 600 / 10:04.1f}")


def place(finds, info, sol, known=()):
    """Adds RA, Dec, the place on the shown picture and what is catalogued there."""
    F, Hf, H = int(sol["factor"]), info["full_height"], sol["disp"].shape[0]
    for q in finds:
        x = (q["px"] - (F - 1) / 2) / F
        y = (Hf - 1 - q["py"] - (F - 1) / 2) / F              # counted from the bottom, as the solution is
        ra, dec = sol["to_world"](x, y)
        q.update(ra=float(np.ravel(ra)[0]), dec=float(np.ravel(dec)[0]), x=float(x), y=float(H - 1 - y),
                 known=None, inside=None)
        for o in known or []:
            sep = np.hypot(o["x"] - q["x"], o["y"] - q["y"]) * float(sol["scale"])            # arcsec
            rad = 60 * float(o.get("radius") or 0)
            if sep <= max(12.0, .6 * q["diameter_arcsec"]) and (not rad or rad < 4 * q["diameter_arcsec"]):
                q["known"] = f"{o.get('plain') or o['name']} ({o['kind']})"
            elif rad and sep < 1.15 * rad:
                q["inside"] = f"{o.get('plain') or o['name']} ({o['kind']})"
    finds.sort(key=lambda q: ("ABC".index(q["grade"]), -q["score"]))
    for n, q in enumerate(finds, 1):
        q["n"] = n
    return finds


def _cutout(sol, q, side=132):
    """A close look at one find, from the shown picture (row 0 = top)."""
    import base64
    import io

    from PIL import Image
    a = (sol["rgb"] if sol.get("rgb") is not None else sol["disp"])[::-1]
    h = int(max(12, 1.5 * q["diameter_arcsec"] / float(sol["scale"])))
    x, y = int(round(q["x"])), int(round(q["y"]))
    b = np.asarray(a[max(0, y - h):y + h + 1, max(0, x - h):x + h + 1], float)
    lo, hi = np.nanpercentile(b, 1), np.nanpercentile(b, 99.6)
    im = Image.fromarray((np.clip((np.nan_to_num(b) - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype("uint8")).convert("RGB")
    im = im.resize((side, max(1, int(side * im.height / im.width))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=86)
    return base64.b64encode(buf.getvalue()).decode()


SHOWN = 12            # of grades A and B; the rest is kept behind "weaker"


def view_html(finds, info, sol, uid, jpeg):
    """The Finds view: your picture with numbered rings, and a list beside it. jpeg: base64 of the shown picture."""
    import html
    H, W = sol["disp"].shape
    good = [q for q in finds if q["grade"] in "AB"]
    first, rest = good[:SHOWN], good[SHOWN:] + [q for q in finds if q["grade"] == "C"]
    rest = rest[:24]
    asked = {q["n"] for q in first}
    k = max(W, H) / 1000.0
    col = lambda q: "#9AA3AD" if q["known"] else {"A": "#7FF0E0", "B": "#F0B45A"}.get(q["grade"], "#8A9098")

    def ring(q, weak):
        r = max(.62 * q["diameter_arcsec"] / float(sol["scale"]), 9 * k)
        return (f"<g class='fd-r{' weak' if weak else ''}' data-n='{q['n']}'><circle cx='{q['x'] + .5:.1f}' cy='{q['y'] + .5:.1f}' r='{r + 5 * k:.1f}' fill='transparent'/>"
                f"<circle cx='{q['x'] + .5:.1f}' cy='{q['y'] + .5:.1f}' r='{r:.1f}' fill='none' stroke='{col(q)}' stroke-width='{1.8 * k:.2f}'/>"
                f"<text x='{q['x'] + .5 + r + 3 * k:.1f}' y='{q['y'] + .5 - r * .55:.1f}' font-size='{27 * k:.1f}' fill='{col(q)}'>{q['n']}</text></g>")

    def see(q):
        if q["n"] not in asked:
            return ""
        return "<em class='fd-see' data-l='wait'>Looking in other surveys...</em>" + ("<em class='fd-aiw'></em>" if info.get("ai") else "")

    def row(q, weak):
        d = q["diameter_arcsec"]
        size = f"{d:.0f}\"" if d < 100 else f"{d / 60:.1f}'"
        what = [f"about {size}", q["light"] or "light not named"] + (["rim"] if q["shell"] else []) + (["star inside"] if q["star_inside"] else [])
        cat = (f"Known: {html.escape(q['known'])}" if q["known"] else f"Inside {html.escape(q['inside'])}" if q["inside"]
               else "Not catalogued in the lists checked so far")
        return (f"<button class='fd-i{' weak' if weak else ''}' data-n='{q['n']}' data-p='{q['ra']:.6f},{q['dec']:.6f},{d / 120:.4f}'>"
                f"<img src='data:image/jpeg;base64,{_cutout(sol, q)}' alt=''><span><b>{q['n']}</b><i class='g{q['grade']}'>{q['grade']}</i>"
                f"<span class='fd-w'>{html.escape(', '.join(what))}</span><em class='{'kn' if q['known'] else ''}'>{cat}</em>{see(q)}</span>" + ("<strong class='fd-ai' data-l='wait' title='The AI judge is looking'>...</strong>" if info.get("ai") and q["n"] in asked else "") + "</button>")
    c = info["colours"]
    hit = sum(bool(q["known"] or q["inside"]) for q in first)
    head = "No clear round glow found" if not first else (
        f"{len(first)} round glow{'s' if len(first) != 1 else ''} worth a look" + (f", {hit} matched to a catalogued object" if hit else ", none matched to a catalogued object yet"))
    notes = [html.escape(c["text"]) + (f" (read from your picture, {100 * c['sure']:.0f}% sure)." if c["palette"] != "unsure" and not c.get("chosen") else "."),
             f"Smallest size that can be told from a star here: about {info['smallest']:.0f}\"."]
    if info.get("crowded"):
        notes.append("This field is so full of stars that small glows are easily missed.")
    if len(good) > SHOWN:
        notes.append(f"{len(good) - SHOWN} more are under weaker finds: strands inside large nebulae often look like this.")
    opt = "".join(f"<option value='{v}'{' selected' if (c['palette'] if c.get('chosen') else '') == v else ''}>{t}</option>"
                  for v, t in (("", "Read the colours"), ("HOO", "HOO"), ("SHO", "SHO")))
    import json
    zoom = {}
    for q in first + rest:
        ra, dec = _hms(q["ra"], q["dec"])
        d = q["diameter_arcsec"]
        zoom[q["n"]] = dict(src=q.get("lens") or _cutout(sol, q, 440), ring=round(1.24 * d / (q.get("span") or 3 * d), 4), ra=ra, dec=dec,
                            col=col(q), x=round(q["x"] + .5, 1), y=round(q["y"] + .5, 1),
                            r=round(max(.62 * d / float(sol["scale"]), 9 * k), 1),
                            t=f"{q['n']} · {q['grade']} · " + (f'{d:.0f}"' if d < 100 else f"{d / 60:.1f}'"))
    zoom = json.dumps(zoom).replace("</", "<\\/")
    return f"""<div id="fd{uid}" class="fd"><div class="fd-pic"><svg viewBox="0 0 {W} {H}" preserveAspectRatio="xMinYMin meet">
<image href="data:image/jpeg;base64,{jpeg}" width="{W}" height="{H}"/>{''.join(ring(q, 0) for q in first)}{''.join(ring(q, 1) for q in rest)}</svg>
<div class="fd-z"><div class="fd-g"><div class="fd-lens"><img alt="" draggable="false"><u></u></div></div><div class="fd-c"><b></b><span></span><span></span></div></div></div>
<div class="fd-side"><h4>{head}</h4><p>{' '.join(notes)}</p>
<div class="fd-t"><select title="Which palette your picture uses">{opt}</select>{f'<label><input type="checkbox" class="fd-more"> weaker finds ({len(rest)})</label>' if rest else ''}</div>
<div class="fd-l">{''.join(row(q, 0) for q in first)}{''.join(row(q, 1) for q in rest)}</div>
<p class="fd-f">Press a number or a row to check that spot in the catalogues and surveys. A and B are only how clear the glow is; every one is a candidate until checked. {"The number on the right is the AI judge: how much it looks like a real nebula, 0 to 100. A dash is no opinion. " if info.get("ai") else ""}Other surveys: NSNS by Stefan Ziegenbalg (simg.de, CC BY-NC-SA 4.0), IPHAS, VPHAS+, SHS, Pan-STARRS, DECam, DSS2.</p></div></div>
<script>(() => {{ const r = document.getElementById("fd{uid}"); if (!r) return;
const call = (n, a) => window.aletheiaBridge ? window.aletheiaBridge(n, a) : Promise.reject();
const rows = [...r.querySelectorAll(".fd-i")], rings = [...r.querySelectorAll(".fd-r")];
const Z = {zoom}, W = {W}, H = {H}, pic = r.querySelector(".fd-pic"), svg = pic.querySelector("svg"), z = r.querySelector(".fd-z"), g = z.querySelector(".fd-g"),
  im = z.querySelector("img"), u = z.querySelector("u"), c = z.querySelector(".fd-c").children;
let cur = null, hot = null, docked = false;
const fit = () => {{                       // the lens goes in the empty space under (or beside) the picture; without any, it floats over it
  const w = pic.clientWidth, h = pic.clientHeight; if (!w || !h) return; const s = Math.min(w / W, h / H), fx = w - W * s - 14, fy = h - H * s - 14;
  const below = fy >= 170 && fy * w >= fx * h, side = !below && fx >= 170; docked = below || side; z.classList.toggle("float", !docked);
  const bw = below ? w : side ? fx : 176, bh = below ? fy : side ? h : 232, row = bw > bh * 1.55, D = Math.floor(Math.min(row ? bh : bw, row ? bw - 150 : bh - 64, 360));
  z.classList.toggle("row", row); z.style.width = bw + "px"; z.style.height = bh + "px"; g.style.width = g.style.height = D + "px";
  if (docked) {{ z.style.left = below ? "0" : W * s + 14 + "px"; z.style.top = below ? H * s + 14 + "px" : "0"; if (!cur && rows[0]) zoom(rows[0].dataset.n); }}
  else if (cur) corner(s); }};
const corner = (s) => {{ const q = Z[cur], w = W * s, h = H * s; z.style.left = (q.x * s < w / 2 ? w - 184 : 8) + "px"; z.style.top = (q.y * s < h / 2 ? h - 240 : 8) + "px"; }};
const zoom = (n) => {{ const q = Z[n]; if (!q) return; z.classList.add("show"); if (n === cur) return; cur = n; im.src = "data:image/jpeg;base64," + q.src; im.alt = "Close-up of find " + n;
  u.style.width = u.style.height = 100 * Math.min(q.ring, 1.2) + "%"; u.style.borderColor = q.col; c[0].textContent = q.t; c[1].textContent = "RA " + q.ra; c[2].textContent = "Dec " + q.dec;
  im.getAnimations().forEach((a) => a.cancel()); if (!matchMedia("(prefers-reduced-motion: reduce)").matches) im.animate([{{ opacity: .35, transform: "scale(.93)" }}, {{ opacity: 1, transform: "none" }}], {{ duration: 190, easing: "cubic-bezier(.23,1,.32,1)" }});
  if (!docked) corner(Math.min(pic.clientWidth / W, pic.clientHeight / H)); }};
const on = (n) => {{ if (n === hot) return; hot = n; for (const e of [...rows, ...rings]) e.classList.toggle("on", e.dataset.n === n); if (n) zoom(n); else if (!docked) z.classList.remove("show"); }};
const open = (n) => {{ const b = rows.find((e) => e.dataset.n === n); if (!b) return; for (const e of [...rows, ...rings]) e.classList.toggle("sel", e.dataset.n === n);
  const [a, d, q] = b.dataset.p.split(",").map(Number); call("aletheia.find", [a, d, q, +n]); }};
const at = (e) => {{                       // the ring nearest to the pointer, so crowded ones can be told apart
  const m = svg.getScreenCTM(); if (!m) return null; const x = (e.clientX - m.e) / m.a, y = (e.clientY - m.f) / m.d; let best = null, bd = 1e9;
  for (const q of rings) {{ if (q.classList.contains("weak") && !r.classList.contains("more")) continue; const t = Z[q.dataset.n], d = Math.hypot(t.x - x, t.y - y); if (d < t.r + 14 / m.a && d < bd) {{ bd = d; best = q.dataset.n; }} }}
  return best; }};
svg.addEventListener("pointermove", (e) => {{ const n = at(e); svg.style.cursor = n ? "pointer" : ""; on(n); }}); svg.addEventListener("pointerdown", (e) => on(at(e))); svg.addEventListener("pointerleave", () => on(null));
svg.addEventListener("click", (e) => {{ const n = at(e); if (n) open(n); }});
for (const e of rows) {{ const n = e.dataset.n; e.addEventListener("pointerenter", () => on(n)); e.addEventListener("focus", () => on(n)); e.addEventListener("pointerleave", () => on(null)); e.addEventListener("click", () => open(n)); }}
new ResizeObserver(fit).observe(pic); fit();
const m = r.querySelector(".fd-more"); if (m) m.addEventListener("change", () => r.classList.toggle("more", m.checked));
r.querySelector("select").addEventListener("change", (e) => call("aletheia.palette", [e.target.value])); }})();</script>"""


CSS = """
.fd { display:flex; gap:16px; height:calc(100vh - 226px); min-height:320px; } .fd-pic { flex:1 1 auto; min-width:0; position:relative; overflow:clip; } .fd-pic svg { width:100%; height:100%; display:block; }
.fd-pic image { image-rendering:auto; } .fd-r { cursor:pointer; } .fd-r text { font-family:var(--wsm,monospace); font-weight:600; paint-order:stroke; stroke:#000; stroke-width:.14em; }
.fd-r.on circle:nth-child(2), .fd-r.sel circle:nth-child(2) { stroke:#fff; } .fd-r.weak, .fd-i.weak { display:none; } .fd.more .fd-r.weak { display:inline; } .aletheia.ws .fd.more .fd-i.weak { display:flex !important; }
/* the zoom lens: a round piece of liquid glass with the flowing metal rim of the verdict */
.fd-z { position:absolute; display:flex; flex-direction:column; align-items:center; justify-content:center; gap:10px; opacity:0; transition:opacity .16s ease-out; } .fd-z.show { opacity:1; } .fd-z.row { flex-direction:row; gap:18px; } .fd-z.float { pointer-events:none; }
.fd-g { position:relative; isolation:isolate; flex:none; border-radius:50%; --a:244,120,178; --b:176,150,246; --c:250,160,84; } .fd-g .ws-metal { z-index:-1; border-radius:50%; clip-path:circle(50%); }
.fd-g::before { content:""; position:absolute; inset:0; z-index:-1; border-radius:50%; background:conic-gradient(from 20deg,#f5f7fa,#7c8490,#e4e8ee,#6f7783,#f5f7fa,#8a929e,#f5f7fa); } .fd-g.has-metal::before { display:none; }
.fd-lens { position:absolute; inset:3px; border-radius:50%; overflow:hidden; background:#0A0B0D; } .fd-lens img { width:100%; height:100%; display:block; border-radius:50%; }
.fd-lens u { position:absolute; left:50%; top:50%; transform:translate(-50%,-50%); box-sizing:border-box; border:1px solid; border-radius:50%; opacity:.55; }
.fd-lens::after { content:""; position:absolute; inset:0; border-radius:50%; pointer-events:none; background:radial-gradient(ellipse 62% 30% at 50% 5%,rgba(255,255,255,.30),rgba(255,255,255,.05) 60%,transparent 72%),radial-gradient(ellipse 46% 14% at 52% 98%,rgba(255,255,255,.16),transparent 75%),radial-gradient(circle,transparent 64%,rgba(0,0,0,.34) 100%);
  box-shadow:inset 0 0 0 1px rgba(255,255,255,.14),inset 0 2px 5px rgba(255,255,255,.28),inset 0 -8px 20px rgba(0,0,0,.45); }
.fd-g::after { content:""; position:absolute; inset:0; border-radius:50%; padding:3px; pointer-events:none; mix-blend-mode:hard-light; -webkit-mask:linear-gradient(#000 0 0) content-box exclude,linear-gradient(#000 0 0); mask:linear-gradient(#000 0 0) content-box exclude,linear-gradient(#000 0 0);
  background:linear-gradient(100deg,rgba(var(--a),.9),rgba(var(--b),.75) 18%,transparent 42% 56%,rgba(var(--c),.9) 76%,rgba(var(--a),.8)) 0 0/150% 100%; animation:nvDrift 11s ease-in-out infinite alternate; }
.fd-c { text-align:center; font:500 13px/1.45 "Aletheia Mono",var(--wsm,monospace); color:#E9ECEF; white-space:nowrap; user-select:text; } .fd-z.row .fd-c { text-align:left; } .fd-c b, .fd-c span { display:block; } .fd-c b { font:500 12px/1.5 "Aletheia Sans","Segoe UI",sans-serif; color:#A7ACB2; }
.fd-z.float .fd-c { padding:5px 12px 6px; border-radius:14px; background:rgba(12,14,16,.82); } .fd-z.float { gap:6px; }
.aletheia.ws.night .fd-lens img { filter:grayscale(1) sepia(1) saturate(6) hue-rotate(-50deg) brightness(.55); } .aletheia.ws.night .fd-g::after { display:none; } .aletheia.ws.night .fd-g::before { background:#6E2622; } .aletheia.ws.night .fd-lens u { border-color:#D9534D !important; } .aletheia.ws.night .fd-lens::after { background:none; box-shadow:none; }
@media (prefers-reduced-motion:reduce) { .fd-g::after { animation:none; } }
/* a narrow window: the picture above, the list below */
.aletheia.ws .fd-l button.fd-i, .aletheia.ws .fd-l button.fd-i > span, .aletheia.ws .fd-l button.fd-i em { white-space:normal !important; } .aletheia.ws .fd-l button.fd-i > span { flex:1 1 0; min-width:0; }
@media (min-width:1241px) { .fd-side { width:330px; min-width:0; max-width:330px; } }
@media (max-width:1240px) { .fd { flex-direction:column; height:auto; } .fd-pic { flex:none; width:100%; height:52vh; } .fd-side { flex:none; width:100%; } .fd-l { overflow:visible; } }
.fd-side { flex:0 0 330px; display:flex; flex-direction:column; min-height:0; font-size:13px; line-height:1.5; color:var(--ink,#E6E2D8); } .fd-side h4 { line-height:1.3 !important; font-size:15px; font-weight:600; margin:0 0 4px; } .fd-side p { margin:0 0 8px; color:#A3A8AE; font-size:12px; }
.fd-t { display:flex; gap:12px; align-items:center; margin-bottom:8px; font-size:12px; } .aletheia.ws .fd .fd-t select { background:#15171A; color:inherit; border:1px solid #33383E; border-radius:8px; padding:3px 8px; font-family:inherit !important; font-size:12px !important; } .fd-t label { display:flex; gap:6px; align-items:center; }
.fd-l { flex:1 1 auto; min-height:0; overflow:auto; display:flex; flex-direction:column; gap:6px; padding-right:4px; } .fd-f { margin:8px 0 0 !important; }
.aletheia.ws .fd-l button.fd-i { display:flex; align-items:center; gap:10px; width:100%; height:auto !important; flex:none; text-align:left; padding:6px !important; border-radius:10px !important; white-space:normal; line-height:1.4 !important; }
.aletheia.ws .fd-l button.fd-i.weak { display:none; } .aletheia.ws .fd-l button.fd-i.on, .aletheia.ws .fd-l button.fd-i.sel { background:#24282D !important; }
.fd-i img { width:58px; height:58px; object-fit:cover; border-radius:6px; flex:none; } .fd-i > span { min-width:0; font-size:12px; font-weight:400; } .fd-i b { font-size:13px; margin-right:6px; }
.fd-i i { font-style:normal; font-weight:600; margin-right:6px; } .gA { color:#7FF0E0; } .gB { color:#F0B45A; } .gC { color:#8A9098; } .fd-i em { display:block; font-style:normal; color:#A3A8AE; }
.fd-i em.fd-see::before { content:""; display:inline-block; width:7px; height:7px; border-radius:50%; margin-right:6px; background:#6B7178; } .fd-i em.fd-see[data-l=real]::before { background:#6FD98C; } .fd-i em.fd-see[data-l=one]::before { background:#A9DDB6; }
.fd-i em.fd-see[data-l=star]::before, .fd-i em.fd-see[data-l=missing]::before { background:#F0B45A; } .fd-i em.fd-see[data-l=trace]::before { background:#CFD4DA; } .aletheia.ws.night .fd-i em.fd-see::before { background:#B2433E !important; }
.fd-i em.fd-aiw:empty { display:none; } .aletheia.ws .fd-l button.fd-i .fd-ai { flex:none; min-width:36px; text-align:right; font-size:18px; font-weight:600; font-variant-numeric:tabular-nums; color:#8A9098; padding-right:4px; }
.aletheia.ws .fd-l button.fd-i .fd-ai[data-l=high] { color:#6FD98C; } .aletheia.ws .fd-l button.fd-i .fd-ai[data-l=mid] { color:#F0B45A; } .aletheia.ws.night .fd-l button.fd-i .fd-ai { color:#E0605A; }
.aletheia.ws.night .fd image { filter:grayscale(1) sepia(1) saturate(6) hue-rotate(-50deg) brightness(.55); } .aletheia.ws.night .fd-i img { filter:grayscale(1) sepia(1) saturate(6) hue-rotate(-50deg) brightness(.55); }
.aletheia.ws.night .fd, .aletheia.ws.night .fd * { color:#D9534D !important; } .aletheia.ws.night .fd-r circle:nth-child(2) { stroke:#D9534D; } .aletheia.ws.night .fd-r text { fill:#D9534D; } .aletheia.ws.night .fd-t select { background:#1F0909; }
"""


def seen_script(uid, q):
    """Writes the outcome of the survey check into the row of one find."""
    import json
    s = q["seen"]
    say = {"seen": "seen", "star": "a star", "trace": "faint trace", "missing": "missing", "none": "not seen", "no data": "not covered", "no answer": "no answer"}
    tip = "\n".join(f"{r['name']}: {say.get(r['result'], r['result'])}" + (f" ({r['sigma']:g})" if r.get("sigma") is not None else "") for r in s["rows"] if r.get("name"))
    a = json.dumps([str(uid), str(q["n"]), s["words"], s["level"], tip]).replace("</", "<\\/")
    return f"""<script>(() => {{ const [u, n, w, l, t] = {a}; const e = document.querySelector("#fd" + u + ' .fd-i[data-n="' + n + '"] .fd-see'); if (e) {{ e.textContent = w; e.dataset.l = l; e.title = t; }} }})();</script>"""


def ai_script(uid, q):
    """Writes the AI judge's score and reasons into the row of one find."""
    import json
    v = q["ai"]
    s = v["score"]
    lev = "none" if s is None else "high" if s >= 60 else "mid" if s >= 35 else "low"
    names = ("nebula", "stars", "galaxy", "gas edge or fault", "empty sky")
    tip = v["words"] + ("\n" + "\n".join(w[0].upper() + w[1:] for w in v["why"]) if v["why"] else "")
    if v.get("shares"):
        tip += "\n" + ", ".join(f"{n} {100 * p:.0f}" for n, p in zip(names, v["shares"]))
    line = v["words"].split(", ")[0] if s is None else v["words"]      # short in the row; the reasons show on pointing at it
    a = json.dumps([str(uid), str(q["n"]), "\u2013" if s is None else str(s), lev, line, tip]).replace("</", "<\\/")
    return f"""<script>(() => {{ const [u, n, s, l, w, t] = {a}; const b = document.querySelector("#fd" + u + ' .fd-i[data-n="' + n + '"]'); if (!b) return; const e = b.querySelector(".fd-ai"), m = b.querySelector(".fd-aiw");
if (e) {{ e.textContent = s; e.dataset.l = l; e.title = t; }} if (m) {{ m.textContent = w; m.title = t; }} }})();</script>"""


def order_script(uid, numbers):
    """The rows of the list in the AI judge's order; every find keeps its number and stays in the list."""
    import json
    return f"""<script>(() => {{ const l = document.querySelector("#fd{uid} .fd-l"); if (!l) return; const first = l.querySelector(".fd-i.weak"); for (const n of {json.dumps([str(n) for n in numbers])}) {{ const b = l.querySelector('.fd-i[data-n="' + n + '"]'); if (b && !b.classList.contains("weak")) l.insertBefore(b, first); }} }})();</script>"""


def main(argv):
    """python aletheia_shells.py <job.json>: one search in a process of its own, so the page stays quick."""
    import json
    import os
    try:
        os.nice(8)
    except OSError:
        pass
    job = json.loads(open(argv[0], encoding="utf-8").read())
    finds, info = search_file(job["path"], job["factor"], job["scale"], job.get("palette") or None,
                              lambda m: print("STEP " + m, flush=True))
    tmp = job["out"] + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(dict(finds=finds, info=info), f, default=lambda v: v.item() if hasattr(v, "item") else float(v))
    os.replace(tmp, job["out"])


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
