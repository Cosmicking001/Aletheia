"""
Aletheia: the AI judge (Session 59). A small network, trained by this project on survey pictures of known nebulae and of what
gets mistaken for them, says how much a find looks like a real nebula. It sorts the finds and never hides one.

  * It looks at the same five survey pictures it was trained on (H-alpha, red, green, DSS2 red and blue, six finds wide) and
    at H-alpha minus red, where stars cancel and gas stays. The preparation below must stay as it was in training.
  * Where the surveys show nothing, and for sizes it never learned (outside 6 to 75 arcsec), it has NO OPINION: a faint
    [O III] shell that no survey reaches must not get a low score for that.
  * The trained file (ai_judge.npz) is private and is not part of this repository; without it Finds works as before.
  * A score is not a probability that something is a planetary nebula. Every find stays a candidate.
"""
import json
import math
import time
from pathlib import Path

import numpy as np

LOW, HIGH = 6.0, 75.0
N, WIDE = 128, 6.0
SHARP = {"iphas": 1.2, "vphas": 1.1, "shs": 2.5, "ps": 1.35, "decaps": 1.25, "dss2": 2.9}
NAMES = {"iphas": "IPHAS", "vphas": "VPHAS+", "shs": "SHS", "ps": "Pan-STARRS", "decaps": "DECaPS", "dss2": "DSS2"}
VIEWS = ((1.0, 0.0, 0), (.95, 1.3, 1), (1.08, 2.9, 0), (1.0, 4.4, 1))      # size, turn, mirror: the mean of four looks
BUDGET_S = 120
_NET = {}


def load(path):
    """The trained networks, or None when the file is not on this computer."""
    p = Path(path)
    if not p.exists():
        return None
    key = (str(p), p.stat().st_mtime)
    if key not in _NET:
        z = np.load(p, allow_pickle=False)
        _NET.clear()
        _NET[key] = ({k: z[k] for k in z.files if k != "about"}, json.loads(str(z["about"])))
    return _NET[key]


# ------------------------------------------------------------------ the network, in plain numpy
def _conv(x, w, b, stride):
    k = w.shape[2]
    if k == 1:
        y = np.einsum("bchw,oc->bohw", x[:, :, ::stride, ::stride], w[:, :, 0, 0], optimize=True)
    else:
        v = np.lib.stride_tricks.sliding_window_view(np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1))), (3, 3), axis=(2, 3))[:, :, ::stride, ::stride]
        B, C, H, W = v.shape[:4]
        y = (v.transpose(0, 2, 3, 1, 4, 5).reshape(B * H * W, C * 9) @ w.reshape(w.shape[0], -1).T).reshape(B, H, W, -1).transpose(0, 3, 1, 2)
    return y + b[None, :, None, None]


def _forward(P, k, x, q):
    relu = lambda a: np.maximum(a, 0)
    h = relu(_conv(x, P[k + "stem.w"], P[k + "stem.b"], 1))
    for i, s in enumerate((2, 2, 2, 1)):
        y = _conv(relu(_conv(h, P[f"{k}{i}a.w"], P[f"{k}{i}a.b"], s)), P[f"{k}{i}b.w"], P[f"{k}{i}b.b"], 1)
        h = relu((_conv(h, P[f"{k}{i}s.w"], P[f"{k}{i}s.b"], s) if f"{k}{i}s.w" in P else h) + y)
    f = np.concatenate([h.mean((2, 3)), h.max((2, 3)), h[:, :, 3:5, 3:5].mean((2, 3)), q], 1)
    f = relu(f @ P[k + "f1.w"].T + P[k + "f1.b"]) @ P[k + "f2.w"].T + P[k + "f2.b"]
    e = np.exp(f - f.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def classify(net, x, q):
    """Class shares (nebula, stars, galaxy, strand, empty) of a batch of views, mean of the three networks."""
    return np.mean([_forward(net[0], f"n{s}.", x, q) for s in (1, 2, 3)], axis=0)


# ------------------------------------------------------------------ what it looks at (exactly as in training)
def surveys(ra, dec):
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    g = SkyCoord(ra * u.deg, dec * u.deg).galactic
    l, b = g.l.deg, g.b.deg
    ha = []
    if 28 < l < 217 and abs(b) < 5.6:
        ha.append(("iphas", "CDS/P/IPHAS/DR2/halpha", "CDS/P/IPHAS/DR2/r"))
    if (l > 208 or l < 42) and abs(b) < (10.6 if (l > 348 or l < 12) else 5.6):
        ha.append(("vphas", "CDS/P/VPHAS/DR4/Halpha", "CDS/P/VPHAS/DR4/r"))
    if dec < 3.5 and abs(b) < 14:
        ha.append(("shs", "CDS/P/SHS", None))
    ps, dc = dec > -30, dec < -23.5 and abs(b) < 10.5
    red = ([("ps", "CDS/P/PanSTARRS/DR1/r")] if ps else []) + ([("decaps", "CDS/P/DECaPS/DR2/r")] if dc else [])
    green = ([("ps", "CDS/P/PanSTARRS/DR1/g")] if ps else []) + ([("decaps", "CDS/P/DECaPS/DR2/g")] if dc else [])
    return ha, red, green


def _pack(a):
    f = np.isfinite(a) & (a != 0)
    med = float(np.median(a[f]))
    mad = 1.4826 * float(np.median(np.abs(a[f] - med))) or float(a[f].std()) or 1.0
    return np.where(f, np.clip((a - med) / mad, -60000, 60000), np.nan).astype(np.float32)


def pictures(ra, dec, d, get):
    """(five pictures, which survey each is from). get(hips, fov_arcsec) -> array, or None where the survey has nothing."""
    fov = max(WIDE * d, 48.0)

    def ok(h):
        a = get(h, fov)
        if a is None:
            return None
        a = np.asarray(a, np.float32)
        bad = ~np.isfinite(a) | (a == 0)
        return None if a.shape != (N, N) or bad.mean() > .35 or np.nanstd(a) == 0 else _pack(a)
    ha, red, green = surveys(ra, dec)
    out, src = np.full((5, N, N), np.nan, np.float32), [""] * 5
    for name, h, r in ha:
        a = ok(h)
        if a is not None:
            out[0], src[0] = a, name
            b = ok(r) if r else None
            if b is not None:
                out[1], src[1] = b, name
            break
    for k, todo in ((1, red), (2, green), (3, [("dss2", "CDS/P/DSS2/red")]), (4, [("dss2", "CDS/P/DSS2/blue")])):
        for name, h in ([] if src[k] else todo):
            a = ok(h)
            if a is not None:
                out[k], src[k] = a, name
                break
    return out, src, fov


def minus(h, r, soft=1.1):
    """H-alpha minus plain red: k from the stars of the picture, so that stars cancel and gas stays. (map, bright stars)"""
    from scipy import ndimage
    f = lambda a: ndimage.gaussian_filter(np.where(np.isfinite(a), a, 0).astype(np.float32), soft)
    bad = ~np.isfinite(h) | ~np.isfinite(r)
    h, r = f(h), f(r)
    h, r = h - np.median(h), r - np.median(r)
    s = 1.4826 * np.median(np.abs(r)) + 1e-6
    peak = (r == ndimage.maximum_filter(r, 5)) & (r > 12 * s) & (r < np.percentile(r, 99.9) + 1) & ~bad
    if peak.sum() < 5:
        return None
    k = np.median(h[peak] / r[peak])
    return h - k * r, ndimage.binary_dilation(r > 25 * s, iterations=2) | bad


def _turned(a, size, width, turn, flip):
    from scipy import ndimage
    n, s = a.shape[-1], width / size
    g = (np.arange(size) - (size - 1) / 2) * s
    yy, xx = np.meshgrid(g, g, indexing="ij")
    if flip:
        xx = -xx
    c, d = np.cos(turn), np.sin(turn)
    y, x = (n - 1) / 2 + c * yy + d * xx, (n - 1) / 2 - d * yy + c * xx
    bad = ~np.isfinite(a)
    b = np.where(bad, 0, a)
    if s > 1.2:
        b = ndimage.gaussian_filter(b, .42 * s)
    v = ndimage.map_coordinates(b, [y, x], order=1, mode="reflect")
    if bad.any():
        v = np.where(ndimage.map_coordinates(bad.astype(np.float32), [y, x], order=1, mode="reflect") > .5, np.nan, v)
    return v.astype(np.float32)


def _squash(v):
    med = np.nanmedian(v)
    mad = 1.4826 * np.nanmedian(np.abs(v - med)) + 1e-6
    return np.nan_to_num(np.arcsinh((v - med) / mad / 2) / 2.2)


def views(x, src, d, fov):
    """Four looks at one place, as the network wants them: (4, 12, 64, 64) and (4, 6)."""
    gas = minus(x[0], x[1]) if src[0] and src[1] else None
    X = np.zeros((len(VIEWS), 12, 64, 64), np.float32)
    for v, (scale, turn, flip) in enumerate(VIEWS):
        w = min(5.0 * d / (fov / N) * scale, 124 / (math.sqrt(2) if turn else 1))
        for k in range(5):
            if src[k]:
                X[v, k], X[v, 5 + k] = _squash(_turned(x[k], 64, w, turn, flip)), 1
        if gas is not None:
            X[v, 10], X[v, 11] = _squash(_turned(gas[0], 64, w, turn, flip)), 1
    q = [math.log10(d / 20)] + [d / SHARP.get(b, 3) / 20 if b else 0 for b in src]
    return X, np.tile(np.array(q, np.float32), (len(VIEWS), 1)), gas


def gas_sigma(gas, d_px):
    """How far the gas in the find's circle stands out from chance, in sigmas; None when it cannot be told."""
    import aletheia_seen as se
    if gas is None:
        return None
    e, star = gas
    rad = max(1.5, .5 * d_px)
    g, g0 = se.glow_map(np.where(star, np.nan, e), rad, .3), se.glow_map(e, rad)
    g = np.where(np.isfinite(g), g, g0)
    c = (N - 1) / 2
    yy, xx = np.mgrid[:N, :N]
    q = np.hypot(xx - c, yy - c)
    ref = g[(q > 2.4 * rad) & np.isfinite(g)]
    near = g[q <= max(1.5, .35 * rad)]
    if len(ref) < 150 or not np.isfinite(near).any():
        return None
    med = np.median(ref)
    return float((np.nanmax(near) - med) / (1.4826 * np.median(np.abs(ref - med)) + 1e-6))


# ------------------------------------------------------------------ the verdict, in words
def in_picture(q):
    """Session 61: what the person's own picture says of an [O III] glow, measured by the search (not by the network).
    None for other light: [O III] is the one the surveys have no filter for, so they can neither show nor refuse it.
    Otherwise dict(wider, look, words): look = clearly wider than stars and round."""
    if q.get("light") != "[O III]":
        return None
    h, st, rnd = q.get("half"), q.get("star_half"), q.get("roundness") or 0
    wider = h / st if h and st else None
    look = bool(wider and wider >= 1.6 and rnd >= .6 and q.get("grade") in ("A", "B"))
    words = f"in your picture: {'a round' if rnd >= .6 else 'an uneven'} [O III] {'ring' if q.get('shell') else 'glow'}" + (f", {wider:.1f} times as wide as a star" if wider else "")
    return dict(wider=wider, look=look, words=words)


def verdict(p, src, gas, spread, level, photo=None):
    """dict(score 0 to 100 or None, words, why). p: the five shares; level: what the check in other surveys said."""
    neb, top = float(p[0]), int(np.argmax(p))
    why = []
    if gas is not None:
        points = spread is not None and spread < .2
        why.append(f"no clear gas left when the stars are taken away ({NAMES[src[0]]})" if gas < 4 else f"some H-alpha light is left, as bright or red stars often leave it ({NAMES[src[0]]})" if points and neb < .5
                   else f"gas stays when the stars are taken away ({NAMES[src[0]]})")
    if spread is not None:
        why.append("the light is spread out, like a cloud" if spread >= .35 else "the light sits in points, like stars" if spread < .2 else "the light is partly spread out")
    blind = (gas is None or gas < 4) and level in (None, "open", "trace", "missing")
    if level is None and top == 1 and p[1] >= .6 and spread is not None and spread < .2:
        blind = False                                        # a weaker find, not looked for in other surveys: clearly stars
    if neb < .5 and (top == 4 or blind) and not (photo and photo["look"]):
        return dict(score=None, words="AI: no opinion, the surveys show nothing clear here", why=why)
    if photo and neb < .5 and not (photo["wider"] and photo["wider"] < (1.6 if level == "star" else 1.35)):
        # a low score would only mean that the surveys, which have no [O III] filter, show the stars around it (StDr 160: 24)
        return dict(score=None, look=photo["look"], why=[photo["words"], "the surveys it learned from have no [O III] filter, so they cannot show this light"],
                    words="AI: cannot judge [O III] light yet" + (", worth a close look" if photo["look"] else ""))
    s = int(round(100 * neb))
    if s >= 80:
        w = "looks like a real nebula"
    elif s >= 60:
        w = "probably a nebula"
    elif s >= 35:
        w = "not sure, please look"
    else:
        w = {1: "looks like stars", 2: "looks like a galaxy", 3: "looks like the edge of a gas cloud or a fault in a picture"}.get(top if top else int(np.argmax(p[1:])) + 1, "does not look like a nebula")
    return dict(score=s, words=f"AI: {w}", why=why)


def judge_all(finds, net, fetcher=None, going=None, done=None, workers=6):
    """Each find gets q["ai"] = dict(score, words, why, shares, pictures). done(q) after each one. going() -> False ends it."""
    from concurrent.futures import ThreadPoolExecutor

    import astropy.units as u
    from astropy.coordinates import SkyCoord

    import aletheia_panels as pn
    import aletheia_seen as se
    fetch, going, t0 = fetcher or pn._fetch, going or (lambda: True), time.time()

    def one(q):
        d = float(q["diameter_arcsec"])
        level = (q.get("seen") or {}).get("level")
        if not LOW <= d <= HIGH:
            return dict(score=None, words=f"AI: no opinion, it has only learned sizes from {LOW:.0f}\" to {HIGH:.0f}\" so far", why=[])
        c, failed = SkyCoord(q["ra"] * u.deg, q["dec"] * u.deg), []

        def get(h, fov):
            if not going() or time.time() - t0 > BUDGET_S:
                failed.append(h)
                return None
            for i in range(2):
                try:
                    return np.asarray(fetch(h, c, fov / 60.0, N, "fits")[0].data, np.float32)
                except Exception as exc:
                    if "404" in str(exc) or "400" in str(exc):
                        return None
                    time.sleep(1)
            failed.append(h)
            return None
        x, src, fov = pictures(q["ra"], q["dec"], d, get)
        if sum(bool(s) for s in src) < 2 or not (src[0] or src[2] or src[1]) or len(failed) > 1:
            return dict(score=None, words="AI: no opinion, " + ("the surveys did not answer" if failed else "no sharp survey covers this place"), why=[])
        X, Q, gas = views(x, src, d, fov)
        p = classify(net, X, Q).mean(0)
        px = fov / N
        g = gas_sigma(gas, d / px)
        sp = None
        for k in (0, 2, 1):
            if src[k] and src[k] != "shs":
                yy, xx = np.mgrid[:N, :N]
                far = np.hypot(xx - (N - 1) / 2, yy - (N - 1) / 2)
                r = .5 * d / px
                try:
                    sp = float(np.clip(se.spread(x[k].astype(float), far, r, far > 2.6 * r)[0], 0, 1))
                except Exception:
                    sp = None
                break
        return dict(verdict(p, src, g, sp, level, in_picture(q)), shares=[round(float(v), 3) for v in p], pictures=src, gas=None if g is None else round(min(g, 9999), 1))

    def safe(q):
        try:
            a = one(q)
        except Exception as exc:
            a = dict(score=None, words="AI: no opinion, this place could not be measured", why=[], error=" ".join(str(exc).split())[:120])
        if going():
            q["ai"] = a
            if done:
                done(q)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(safe, finds))
    return finds


def order(finds):
    """Best first: 50 and more by score, then [O III] glows worth a close look, then the rest without an opinion, then the
    lower scores. Nothing is left out."""
    s = lambda q: (q.get("ai") or {}).get("score")
    return sorted(finds, key=lambda q: (0, -s(q)) if s(q) is not None and s(q) >= 50 else (.5 if q["ai"].get("look") else 1, q["n"]) if s(q) is None and q.get("ai") else (1, q["n"]) if s(q) is None else (2, -s(q)))
