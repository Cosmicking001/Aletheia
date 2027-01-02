"""
aletheia_seen: is it really there? (Session 55)

For every find graded A or B, the same spot is looked at in pictures taken by other telescopes. A real glow should be
there too, if that survey is deep enough; a reflection or an editing mark of one picture is not.

How one survey is judged (judge; real sky, 2 Jan 2027: 75 of 111 known nebulae 0.25 to 1.6 arcmin seen, 1 of 77 bright stars and star knots called real, 14 nebulae noted as stars):
  * sharp points of light (stars) are taken out with an opening a little wider than the survey's own star image;
  * the light inside the find's circle is compared with a ring round it, and the same is done at every other place of the
    cutout: the find has to stand out from what the survey shows by chance anywhere nearby;
  * nebula or knot of stars? A wide-field picture blends a few stars into a round glow. In a sharp survey the light of a
    nebula is spread over the circle, that of stars sits in points (spread; Session 56: real nebulae against the brightest
    star knots of 26 Milky Way fields). DSS2, SHS and Pan-STARRS r cannot tell the two apart below about 1 arcmin, so
    their light alone is never given as proof for a small find;
  * "missing" is only said when the survey demonstrably shows the OTHER glows of your picture near this find at the strength
    your picture predicts, and this one not. Otherwise a glow that is not seen means nothing: the survey may be too shallow.
Nothing is ever hidden or downgraded because of this check.
"""
import numpy as np

# key, name, family (one telescope and project counts once), HiPS at CDS, star image in arcsec, kind of light
#   O: a filter that passes [O III] 5007; H: passes H-alpha; narrow: made for that line
SURVEYS = [
    ("nsns_oiii", "NSNS [O III]", "NSNS", "simg.de/P/NSNS/DR0_2/oiii", 10.0, "O", True),
    ("nsns_ha", "NSNS H-alpha", "NSNS", "simg.de/P/NSNS/DR0_2/halpha", 10.0, "H", True),
    ("iphas_ha", "IPHAS H-alpha", "IPHAS", "CDS/P/IPHAS/DR2/halpha", 1.2, "H", True),
    ("vphas_ha", "VPHAS+ H-alpha", "VPHAS+", "CDS/P/VPHAS/DR4/Halpha", 1.1, "H", True),
    ("shs_ha", "SHS H-alpha", "SHS", "CDS/P/SHS", 2.5, "H", True),
    ("ps_g", "Pan-STARRS g", "Pan-STARRS", "CDS/P/PanSTARRS/DR1/g", 1.4, "O", False),
    ("decaps_g", "DECaPS g", "DECam", "CDS/P/DECaPS/DR2/g", 1.3, "O", False),
    ("legacy_g", "Legacy g", "DECam", "CDS/P/DESI-Legacy-Surveys/DR10/g", 1.4, "O", False),
    ("dss2_blue", "DSS2 blue", "DSS2", "CDS/P/DSS2/blue", 3.0, "O", False),
    ("ps_r", "Pan-STARRS r", "Pan-STARRS", "CDS/P/PanSTARRS/DR1/r", 1.3, "H", False),
    ("decaps_r", "DECaPS r", "DECam", "CDS/P/DECaPS/DR2/r", 1.2, "H", False),
    ("dss2_red", "DSS2 red", "DSS2", "CDS/P/DSS2/red", 2.8, "H", False),
]
CREDIT = ("NSNS: Northern Sky Narrowband Survey, Stefan Ziegenbalg (simg.de), CC BY-NC-SA 4.0. IPHAS, VPHAS+ (ESO), SHS (AAO/UKST), "
          "Pan-STARRS1, DECaPS2, DESI Legacy Surveys, DSS2 (STScI). Images through CDS hips2fits.")
SEEN, TRACE = 5.0, 3.0            # times the chance scatter of the same measurement nearby
SPREAD = .20                      # part of the light that is left when everything narrower than .4 of the find is taken away: stars below, nebulae above
TELLS = {"iphas_ha", "vphas_ha", "ps_g", "decaps_g", "legacy_g", "nsns_oiii", "nsns_ha"}      # surveys that tell stars from a small nebula
WIDE = 60.0                       # arcsec: from this size on every survey tells them apart
NSNS_SURE = 150.0                 # arcsec: NSNS takes stars out and loses small bright nebulae with them (M 57): no "missing" below this
SMALLEST = 3.0                    # a find must be this many star images wide in a survey
BUDGET_S = 150


def lines_of(light):
    """Which kinds of filter to ask for a find's light."""
    o, h = "[O III]" in (light or ""), "H-alpha" in (light or "") or "[S II]" in (light or "")
    return {"O", "H"} if o == h else {"O"} if o else {"H"}


def choose(q, covering=None):
    """The surveys to ask for one find. covering: the HiPS that have data in this field, None when not known."""
    want = lines_of(q.get("light"))
    small = q["diameter_arcsec"] < WIDE                        # the sharp surveys tell stars best, whatever the colour
    out = [s for s in SURVEYS if (s[5] in want or (small and s[0] in ("ps_g", "decaps_g", "iphas_ha", "vphas_ha"))) and q["diameter_arcsec"] >= SMALLEST * s[4] and (covering is None or s[3] in covering)]
    return [s for s in out if not (s[0] == "legacy_g" and any(t[0] == "decaps_g" for t in out))]


def grid(d, star):
    """(field in arcmin, pixels) of the cutout: 14 times the find, sharp enough for the survey's stars where possible."""
    fov = max(14.0 * d, 40 * star)
    n = int(np.clip(fov / max(star / 2.2, 1e-3), 120, 340))
    return fov / 60.0, n


def without_stars(a, star_px):
    """The picture with its sharp points replaced by the light under them."""
    from scipy import ndimage
    a = np.asarray(a, np.float32)
    bad = ~np.isfinite(a)
    b = np.where(bad, np.nanmedian(a), a)
    r = max(1.0, 1.15 * star_px)
    k = int(np.ceil(r))
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    op = ndimage.grey_opening(ndimage.gaussian_filter(b, .5), footprint=np.hypot(xx, yy) <= r + .3)
    op = ndimage.gaussian_filter(op, max(.6, .5 * r))
    sharp = b - op
    med = np.median(sharp)
    s = 1.4826 * np.median(np.abs(sharp - med)) + 1e-9
    star = ndimage.binary_dilation(sharp > med + 5 * s, iterations=max(1, int(round(.6 * star_px))))
    out = np.where(star, op + med, b)
    out[bad] = np.nan
    return out, star


def spread(a, far, r, off):
    """(part, extra). part: how much of the light inside the find's circle is spread out and not in points (0 stars only,
    1 a smooth glow). extra: the light between the points, above what stars of that brightness leave around them elsewhere
    in this cutout, in times its chance scatter: a faint shell with stars in front of it has some, a knot of stars has not."""
    from scipy import ndimage
    b = np.where(np.isfinite(a), a, np.nanmedian(a))
    b = ndimage.gaussian_filter(b, .5)
    k = max(1.5, .4 * r)
    m = int(np.ceil(k))
    y, x = np.mgrid[-m:m + 1, -m:m + 1]
    o = ndimage.grey_opening(b, footprint=np.hypot(x, y) <= k)
    wide, pts = glow_map(o, r), glow_map(b - o, r)
    c = int(round((a.shape[0] - 1) / 2))
    w, p = float(wide[c, c]), float(pts[c, c])
    q = far / r
    sky = np.nanmedian(b[(q > 1.5) & (q < 2.3)])
    total = float(b[q <= 1].mean() - sky)
    part = float(o[q <= 1].mean() - sky) / total if total > 0 else 1.0
    use = off & np.isfinite(wide) & np.isfinite(pts)
    W, P = wide[use], pts[use]
    bright = P > max(np.percentile(P, 97), 1e-12)               # the brightest stars of the neighbourhood: how much halo do they leave?
    leak = float(np.percentile(W[bright] / P[bright], 80)) if bright.sum() > 20 else .1
    s = 1.4826 * float(np.median(np.abs(W - np.median(W)))) + 1e-12
    extra = (w - np.median(W) - 1.5 * max(leak, .03) * max(p, 0)) / s
    if p > 3 * np.percentile(P, 99.5) and part < SPREAD:       # nothing as bright nearby to compare with: no claim
        extra = 0.0
    return part, float(extra)


def glow_map(a, r, part=.7):
    """At every pixel: mean light in a circle of radius r minus the ring round it. NaN near the edge and in holes
    (less than the given part of the circle or ring has data)."""
    from scipy.signal import fftconvolve
    k = int(np.ceil(2.3 * r))
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    q = np.hypot(xx, yy)
    ok = np.isfinite(a).astype(np.float64)
    b = np.nan_to_num(np.asarray(a, np.float64) - np.nanmedian(a))
    res = []
    for ker in ((q <= r).astype(float), ((q > 1.45 * r) & (q <= 2.3 * r)).astype(float)):
        w = fftconvolve(ok, ker, "same")
        res.append(np.where(w > part * ker.sum(), fftconvolve(b, ker, "same") / np.maximum(w, 1e-6), np.nan))
    return res[0] - res[1]


def judge(survey, mine, fov_arcmin, diameter_arcsec, star_arcsec, mine_star_arcsec=3.0, can_miss=True):
    """One survey cutout (square, find in the middle) against the same cutout of your picture (or None).
    Returns dict(result seen / trace / missing / none / no data, sigma)."""
    a = np.asarray(survey, float)
    n = a.shape[0]
    a = np.where(a == 0, np.nan, a) if (a == 0).mean() > .02 else a
    c = (n - 1) / 2
    yy, xx = np.mgrid[:n, :n]
    far = np.hypot(xx - c, yy - c)
    px = fov_arcmin * 60 / n
    r = .5 * diameter_arcsec / px
    if np.isfinite(a[far < 2.3 * r]).mean() < .9 or np.nanstd(a) == 0:
        return dict(result="no data", sigma=None)
    from scipy import ndimage
    clean, star = without_stars(a, star_arcsec / px)
    bare = glow_map(np.where(star, np.nan, clean), r, .45)     # star places left out altogether ...
    g = np.where(np.isfinite(bare), bare, glow_map(clean, r))  # ... unless nearly nothing would be left
    tol = max(1, int(round(.3 * r)))                           # the find's middle is not known better than this
    near = ndimage.maximum_filter(np.nan_to_num(g, nan=-1e30), size=2 * tol + 1)
    off = (far > 2.6 * r) & np.isfinite(g) & (near > -1e29)
    if off.sum() < 200:
        return dict(result="no data", sigma=None)
    ref, here = near[off], float(near[int(round(c)), int(round(c))])
    med = float(np.median(ref))
    s = 1.4826 * float(np.median(np.abs(ref - med))) + 1e-12
    z = (here - med) / s
    place = float((ref < here).mean())                         # how much of the neighbourhood is fainter
    if z >= TRACE and place > .96:
        full = z >= SEEN and place > .985
        part, extra = spread(a, far, r, off)
        part = round(float(np.clip(part, 0, 1)), 2)
        if part < SPREAD and extra < SEEN and diameter_arcsec >= 8 * star_arcsec:      # a tiny nebula looks like a point in a blurred survey
            return dict(result="star", sigma=round(z, 1), spread=part)
        return dict(result="seen" if full else "trace", sigma=round(z, 1), spread=part)
    if mine is not None and can_miss:
        m = np.asarray(mine, float)
        if np.isfinite(m[far < 2.3 * r]).mean() > .95:
            mc, mstar = without_stars(m, max(mine_star_arcsec, px) / px)
            gm = glow_map(np.where(mstar, np.nan, mc), r, .45)
            use = off & np.isfinite(gm) & np.isfinite(bare)
            at = (far <= tol) & np.isfinite(gm) & np.isfinite(bare)
            if use.sum() > 200 and at.any():
                x, y = gm[use] - np.median(gm[use]), g[use] - np.median(g[use])
                lim = 4 * 1.4826 * np.median(np.abs(x - np.median(x)))
                sy = 1.4826 * np.median(np.abs(y - np.median(y)))
                # other glows of your picture that the survey shows as well: at least two of them, apart from each other
                both = use & (gm - np.median(gm[use]) > lim) & (g - np.median(g[use]) > 3 * sy)
                lab, m_ = ndimage.label(ndimage.binary_dilation(both, iterations=max(1, int(.3 * r))))
                big = sum(both[lab == v].sum() > .25 * np.pi * r * r for v in range(1, m_ + 1))
                if big >= 2 and x.std() > 0 and y.std() > 0 and np.corrcoef(x, y)[0, 1] > .6:
                    k = float((x * y).sum() / (x * x).sum())
                    left = 1.4826 * float(np.median(np.abs(y - k * x - np.median(y - k * x)))) + 1e-12
                    mine_here = float(gm[at].max()) - float(np.median(gm[use]))
                    there = float(g[at].max()) - float(np.median(g[use]))
                    if k * mine_here / left > 12 and there < .2 * k * mine_here:
                        return dict(result="missing", sigma=round(z, 1), expected=round(k * mine_here / left, 1))
    return dict(result="none", sigma=round(z, 1))


def verdict(rows, diameter_arcsec=WIDE):
    """(words, level) for one find. level: real, one, star, trace, missing, open."""
    got = {k: [r for r in rows if r["result"] == k] for k in ("seen", "star", "trace", "missing", "none")}
    tells = (lambda r: True) if diameter_arcsec >= WIDE else (lambda r: r["key"] in TELLS)
    fam = []
    for r in sorted(got["seen"], key=lambda r: (not tells(r), -(r["sigma"] or 0))):
        if r["family"] not in [f["family"] for f in fam]:
            fam.append(r)
    names = " and ".join(r["name"] for r in fam[:2])
    sure, stars = [r for r in got["seen"] if tells(r)], [r for r in got["star"] if tells(r)]
    line = [r for r in sure if r["key"].endswith(("_ha", "_oiii"))]
    if stars and line:
        return f"Glow in {line[0]['name']}, but stars sit here too in {stars[0]['name']}: look at it closely", "one"
    if stars or (got["star"] and not sure):
        return f"Stars sit here in {(stars or got['star'])[0]['name']}: blended, they may be your glow. Look closely, a faint nebula can hide among them", "star"
    if sure and len(fam) >= 2:
        return f"Seen in {len(fam)} other surveys: {names}" + (" and more" if len(fam) > 2 else ""), "real"
    if sure:
        return f"Seen in another survey: {names}", "one"
    if fam:
        return f"Light in {names}, too blurred to tell a small nebula from stars", "trace"
    if got["missing"]:
        return f"Not in {got['missing'][0]['name']}, which does show other glows of your picture nearby: may be a reflection or an editing mark", "missing"
    if got["trace"]:
        return f"Faint trace in {got['trace'][0]['name']}", "trace"
    n = len({r["family"] for r in got["none"]})
    if n:
        return f"Not seen in {n} survey{'s' if n > 1 else ''}; {'they' if n > 1 else 'it'} may be too shallow to show it", "open"
    if any(r["result"] == "no answer" for r in rows):
        return "The surveys did not answer; press Solve again later", "open"
    return "No survey here can show a glow of this size", "open"


def my_cut(sol, coord, fov, n, rgb):
    """Your picture on the survey's grid, in the colour the find shines in. None when it does not reach that far."""
    import aletheia_compare as cm
    import aletheia_panels as pn
    try:
        grey, col, cov = cm.resample(sol, pn.grid_wcs(coord, fov, n), n)
    except Exception:
        return None
    if cov.mean() < .5:
        return None
    if col is None or not rgb:
        return grey
    k = int(np.argmax([v if v is not None else -1 for v in rgb]))
    return np.where(cov, np.asarray(col[..., k], float), np.nan)


def check_all(finds, sol, star_arcsec, covering=None, fetcher=None, going=None, done=None, workers=6):
    """Checks every find; done(q) is called as soon as one is finished. Each find gets q["seen"] = dict(words, level, rows).
    going() -> False ends it. Two requests in a row without an answer from one survey: it is not asked again."""
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    import astropy.units as u
    from astropy.coordinates import SkyCoord

    import aletheia_panels as pn
    fetch = fetcher or pn._fetch
    going = going or (lambda: True)
    t0, silent = time.time(), {}

    def one(q, s):
        key, name, family, hips, star, _line, _narrow = s
        row = dict(key=key, name=name, family=family, sigma=None)
        if not going() or silent.get(key, 0) >= 2 or time.time() - t0 > BUDGET_S:
            return dict(row, result="no answer")
        fov, n = grid(q["diameter_arcsec"], star)
        c = SkyCoord(q["ra"] * u.deg, q["dec"] * u.deg)
        try:
            a = np.asarray(fetch(hips, c, fov, n, "fits")[0].data, float)
            silent[key] = 0
        except Exception as exc:
            if "404" in str(exc):
                return dict(row, result="no data")
            silent[key] = silent.get(key, 0) + 1
            return dict(row, result="no answer", why=" ".join(str(exc).split())[:120])
        try:
            return dict(row, **judge(a, my_cut(sol, c, fov, n, q.get("rgb")) if sol is not None else None, fov, q["diameter_arcsec"], star, star_arcsec, family != "NSNS" or q["diameter_arcsec"] >= NSNS_SURE))
        except Exception as exc:
            return dict(row, result="no answer", why="measuring: " + " ".join(str(exc).split())[:100])

    pool = ThreadPoolExecutor(workers)
    try:
        jobs, left = {}, {}
        for q in finds:
            todo = choose(q, covering)
            q["seen"] = None
            left[q["n"]] = len(todo)
            q["_rows"] = []
            for s in todo:
                jobs[pool.submit(one, q, s)] = q
            if not todo:
                _finish(q, done)
        try:
            for f in as_completed(jobs, timeout=BUDGET_S + 40):
                q = jobs[f]
                q["_rows"].append(f.result())
                left[q["n"]] -= 1
                if left[q["n"]] == 0 and going():
                    _finish(q, done)
        except TimeoutError:
            pass
        for q in finds:
            if q.get("seen") is None and going():
                q["_rows"].append(dict(key="", name="", family="", sigma=None, result="no answer", why="time limit"))
                _finish(q, done)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return finds


def _finish(q, done):
    order = [s[0] for s in SURVEYS]
    rows = sorted(q.pop("_rows", []), key=lambda r: order.index(r["key"]) if r["key"] in order else 99)
    words, level = verdict(rows, q["diameter_arcsec"])
    q["seen"] = dict(words=words, level=level, rows=rows)
    if done:
        done(q)
