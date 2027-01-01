"""
aletheia_upload: your own images (Session 17)

read_image(path)      FITS (2D or colour cube), JPG, PNG, TIFF -> grey image in FITS orientation (row 0 = bottom),
                      colour version if any, FITS header if any.
plate_solve(path)     uses the WCS already in the file if there is one; otherwise sends a reduced copy (at most
                      2000 px, private, never public) to astrometry.net with your key. Then checks the answer
                      against Gaia DR3: stars found in your image are matched to Gaia and the typical offset is
                      reported in arcsec.
viewer_html(sol)      your image with live RA/Dec under the mouse; a click picks that position.

The display grid is the reduced image. Display pixel (xs, ys) maps to the solution's own pixel grid through
the factor k (k = reduction factor when the WCS came from the file, k = 1 when astrometry.net solved the
reduced copy), so the file's own WCS, including any distortion terms, is used exactly.
"""
import base64
import io
import json
import re
import time
from pathlib import Path

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

IMAGE_TYPES = (".fits", ".fit", ".fts", ".jpg", ".jpeg", ".png", ".tif", ".tiff")
MAX_SIDE = 2000          # longest side of the reduced copy
NOVA = "https://nova.astrometry.net"
SOLVE_LIMIT_S = 480      # astrometry.net: give up after 8 minutes
GRID_STEP = 16           # hover grid spacing in display pixels


# ----------------------------------------------------------------------------- reading
def _to_uint8(a):
    a = np.asarray(a, dtype=np.float32)
    lo, hi = np.nanpercentile(a, [1, 99.8])
    return (np.clip((a - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8)


READ_MAX_SIDE = 6000     # Session 41: very large pictures (mosaics) are reduced while they are read


def _read_factor(w, h):
    return max(1, int(np.ceil(max(w, h) / READ_MAX_SIDE)))


def _scale_header(header, f):
    """A FITS WCS for a picture reduced by f while reading (pixel centres move with the block average)."""
    if header is None or f <= 1:
        return header
    h = header.copy()
    for k in ("CRPIX1", "CRPIX2"):
        if k in h:
            h[k] = (h[k] - 0.5) / f + 0.5
    for k in ("CDELT1", "CDELT2", "CD1_1", "CD1_2", "CD2_1", "CD2_2"):
        if k in h:
            h[k] = h[k] * f
    for k in ("NAXIS1", "NAXIS2"):
        if k in h:
            h[k] = int(h[k] // f)
    for k in [k for k in h if k.startswith(("A_", "B_", "AP_", "BP_"))]:
        del h[k]                    # distortion terms do not survive the reduction; the linear WCS stays
    return h


def read_image(path):
    """Returns (grey float32 2D, rgb uint8 HxWx3 or None, header or None); rows run bottom to top (FITS).
    Session 41: pictures longer than READ_MAX_SIDE are reduced while reading (JPEG decodes small directly), so
    mosaics of 20,000+ pixels load in seconds and fit in memory."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".fits", ".fit", ".fts"):
        with fits.open(p, memmap=True) as hdul:
            hdu = next((h for h in hdul if getattr(h, "data", None) is not None and h.data.ndim in (2, 3)), None)
            if hdu is None:
                raise ValueError("this FITS file has no image")
            raw = hdu.data
            hw = raw.shape[-2:] if raw.ndim == 2 or raw.shape[0] == 3 else raw.shape[:2]
            f = _read_factor(hw[1], hw[0])
            if raw.ndim == 2:
                d = reduce(np.asarray(raw), f) if f > 1 else np.asarray(raw, dtype=np.float32)
            elif raw.shape[0] == 3:
                d = np.stack([reduce(np.asarray(raw[i]), f) for i in range(3)]) if f > 1 else \
                    np.asarray(raw, dtype=np.float32)
            else:
                d = reduce(np.asarray(raw), f) if f > 1 else np.asarray(raw, dtype=np.float32)
            d, header = np.asarray(d, dtype=np.float32), _scale_header(hdu.header.copy(), f)
        if d.ndim == 2:
            return d, None, header
        cube = np.moveaxis(d, 0, -1) if d.shape[0] == 3 else d
        if cube.shape[-1] != 3:
            raise ValueError(f"unexpected FITS cube shape {d.shape}")
        return cube.mean(axis=2), _to_uint8(cube), header
    if ext in (".tif", ".tiff"):
        import tifffile
        arr = tifffile.memmap(p) if _tiff_plain(p) else tifffile.imread(p)
        f = _read_factor(arr.shape[1], arr.shape[0])
        if f > 1:   # block average in bands of rows, so the full-size picture is never held as floats
            rows = []
            for y0 in range(0, (arr.shape[0] // f) * f, f * 256):
                rows.append(reduce(np.asarray(arr[y0:min(y0 + f * 256, (arr.shape[0] // f) * f)]), f))
            red = np.concatenate(rows)
            arr = red.astype(arr.dtype) if np.issubdtype(arr.dtype, np.integer) else red
        else:
            arr = np.asarray(arr)
    elif ext in (".jpg", ".jpeg", ".png"):
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None          # mosaics are large on purpose
        im = Image.open(p)
        f = _read_factor(*im.size)
        if f > 1:
            if ext in (".jpg", ".jpeg"):
                im.draft("RGB" if im.mode != "L" else "L", (im.size[0] // f, im.size[1] // f))   # fast small decode
            f2 = _read_factor(*im.size)
            if f2 > 1:
                im = im.reduce(f2)
        arr = np.asarray(im if im.mode in ("L", "I;16", "I") else im.convert("RGB"))
    else:
        raise ValueError(f"file type {ext} not supported (use {', '.join(IMAGE_TYPES)})")
    arr = np.flipud(arr)   # picture files store the top row first; FITS stores the bottom row first
    if arr.ndim == 3:
        arr = arr[..., :3]
        rgb = arr if arr.dtype == np.uint8 else _to_uint8(arr)
        return arr.astype(np.float32).mean(axis=2), rgb, None
    return arr.astype(np.float32), None, None


def _tiff_plain(p):
    try:
        import tifffile
        with tifffile.TiffFile(p) as t:
            return t.pages[0].is_memmappable
    except Exception:
        return False


def reduce(a, f):
    """Block average by an integer factor (2D or HxWx3)."""
    if f <= 1:
        return a
    h, w = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    b = a[:h, :w].astype(np.float32)
    shp = (h // f, f, w // f, f) + b.shape[2:]
    return b.reshape(shp).mean(axis=(1, 3))


def header_wcs(header):
    """A usable celestial WCS from the file, or None."""
    if header is None:
        return None
    try:
        w = WCS(header, naxis=2)
    except Exception:
        return None
    if not w.has_celestial or not str(w.wcs.ctype[0]).startswith("RA"):
        return None
    try:
        s = w.proj_plane_pixel_scales()
        if not all(np.isfinite([float(x.value if hasattr(x, "value") else x) for x in s])):
            return None
    except Exception:
        return None
    return w


def hints_from_header(header, f):
    """Position and scale hints for astrometry.net from common capture-software keywords (speeds solving)."""
    if header is None:
        return {}
    out = {}
    ra, dec = header.get("RA"), header.get("DEC")
    if ra is None and header.get("OBJCTRA"):
        try:
            c = SkyCoord(header["OBJCTRA"], header["OBJCTDEC"], unit=(u.hourangle, u.deg))
            ra, dec = c.ra.deg, c.dec.deg
        except Exception:
            ra = None
    if isinstance(ra, (int, float)) and isinstance(dec, (int, float)):
        out.update(center_ra=float(ra), center_dec=float(dec), radius=3.0)
    fl, px = header.get("FOCALLEN"), header.get("XPIXSZ")
    if isinstance(fl, (int, float)) and isinstance(px, (int, float)) and fl > 0:
        scale = 206.265 * px / fl * f   # arcsec per pixel of the reduced copy (XPIXSZ includes binning)
        out.update(scale_units="arcsecperpix", scale_lower=0.8 * scale, scale_upper=1.2 * scale)
    return out


# ----------------------------------------------------------------------------- astrometry.net
def solve_nova(fits_bytes, key, hint=None, progress=print, limit_s=SOLVE_LIMIT_S, http=None):
    """Private upload to astrometry.net; returns (header with the solution, job id)."""
    import requests
    http = http or requests
    r = waited(lambda: http.post(f"{NOVA}/api/login", data={"request-json": json.dumps({"apikey": key})},
                                 timeout=60).json(), 60, "astrometry.net login")
    if r.get("status") != "success":
        raise RuntimeError(f"astrometry.net login failed: {r.get('errormessage', r)}")
    req = dict(session=r["session"], publicly_visible="n", allow_modifications="n", allow_commercial_use="n",
               tweak_order=2)
    req.update(hint or {})
    up = waited(lambda: http.post(f"{NOVA}/api/upload", data={"request-json": json.dumps(req)},
                                  files={"file": ("aletheia_upload.fits", fits_bytes, "application/octet-stream")},
                                  timeout=300).json(), 300, "astrometry.net upload")
    if up.get("status") != "success":
        raise RuntimeError(f"astrometry.net upload failed: {up.get('errormessage', up)}")
    sub, t0, job, status = up["subid"], time.time(), None, None
    while time.time() - t0 < limit_s:
        for _ in range(6):
            time.sleep(0.5)
            tick()
        try:
            jobs = [j for j in waited(lambda: http.get(f"{NOVA}/api/submissions/{sub}", timeout=30).json(), 30,
                                      "astrometry.net").get("jobs", []) if j]
        except TimeoutError:
            continue        # a slow answer: simply ask again (the overall limit still applies)
        if not jobs:
            progress(f"waiting in the astrometry.net queue ({time.time() - t0:.0f} s)")
            continue
        job = jobs[0]
        try:
            status = waited(lambda: http.get(f"{NOVA}/api/jobs/{job}", timeout=30).json(), 30,
                            "astrometry.net").get("status")
        except TimeoutError:
            continue
        progress(f"astrometry.net is solving ({status}, {time.time() - t0:.0f} s)")
        if status in ("success", "failure"):
            break
    if status != "success":
        raise RuntimeError("astrometry.net could not solve this image" if status == "failure" else
                           f"astrometry.net did not finish within {limit_s // 60} minutes")
    raw = waited(lambda: http.get(f"{NOVA}/wcs_file/{job}", timeout=60).content, 60, "astrometry.net result")
    with fits.open(io.BytesIO(raw)) as h:
        return h[0].header.copy(), job


def _fits_bytes(a):
    """16-bit copy (half the size of 32-bit floats, same stars): a quicker upload (Session 20)."""
    a = np.nan_to_num(np.asarray(a, dtype=np.float32), nan=float(np.nanmedian(a)))
    lo, hi = np.percentile(a, [0.5, 99.99])
    q = (np.clip((a - lo) / (hi - lo + 1e-9), 0, 1) * 65535).astype(np.uint16)
    buf = io.BytesIO()
    fits.PrimaryHDU(q).writeto(buf)   # astropy stores uint16 as BITPIX 16 with BZERO 32768
    return buf.getvalue()


class StopRequested(BaseException):
    """Session 27c: the Stop button. A BaseException, so the many 'try another way' handlers
    (except Exception) let it through and the whole solve ends at once."""


TICK = None   # set by the screen: called during long waits; may raise StopRequested


def tick():
    if TICK is not None:
        TICK()


def waited(fn, limit_s, what):
    """Session 27g: runs fn (a web request) in a helper thread and waits for it here at most limit_s,
    calling tick() every 0.3 s, so Stop works at once and a service that does not answer can never hold
    the screen (requests' own timeout only counts silence between bytes, not the whole call)."""
    import threading
    box = {}

    def run():
        try:
            box["v"] = fn()
        except BaseException as exc:   # noqa: BLE001 (handed back below)
            box["e"] = exc
    th = threading.Thread(target=run, daemon=True)
    t0 = time.time()
    th.start()
    while True:
        th.join(0.3)
        if not th.is_alive():
            break
        tick()
        if time.time() - t0 > limit_s:
            raise TimeoutError(f"{what}: no answer within {limit_s:.0f} s")
    if "e" in box:
        raise box["e"]
    return box.get("v")


# ----------------------------------------------------------------------------- checking
def engine_stars(d, nmax=200, bright=False):
    """Session 41e: the stars for the astrometry.net engine, found by astrometry.net's own detector (image2xy,
    installed with the engine), brightest first. It copes with crowded Milky Way fields full of nebulosity
    where find_stars picks knots of nebula; tested on the G304.4-3.1 picture, which solved in 2 s with these
    stars and never with find_stars. Falls back to find_stars when image2xy is not installed."""
    import shutil
    import subprocess
    import tempfile
    # Session 44b: SEP first. It finds the same stars in 0.1 s; image2xy took 5 to 10 s per picture on the PC
    # (twice per solve), and the tuned SEP list (42c) solved Abell 1, abell.png and G304.4-3.1 in tests.
    try:
        import sep
        a = np.ascontiguousarray(np.nan_to_num(np.asarray(d, dtype=np.float32), nan=float(np.nanmedian(d))))
        bk = sep.Background(a, bw=16, bh=16)
        o = sep.extract(a - bk, 5.0, err=bk.globalrms, minarea=3, deblend_cont=0.005)
        ell = o["a"] / np.maximum(o["b"], 1e-3)
        if bright:
            # Session 44e: the brightest stars kept (blended and large ones too). The index files are built from
            # the brightest stars, so the compact list below misses dense Milky Way fields (PaRasMoMi 1); this one
            # misses nebulous fields where knots pass as stars (Abell 1, G304). Both are tried together.
            o = o[(o["flag"] < 16) & (ell < 2.0)]
        else:
            o = o[(o["flag"] == 0) & (ell < 1.5) & (o["npix"] < 200)]
        o = o[np.argsort(-o["flux"])][:nmax]
        if len(o) >= 30:
            return np.column_stack([np.asarray(o["x"], float), np.asarray(o["y"], float)])
    except Exception:
        pass
    exe = shutil.which("image2xy")
    if exe:
        try:
            with tempfile.TemporaryDirectory(prefix="aletheia_xy_") as tmp:
                src, out = Path(tmp) / "img.fits", Path(tmp) / "img.xy.fits"
                a = np.nan_to_num(np.asarray(d, dtype=np.float32), nan=float(np.nanmedian(d)))
                fits.PrimaryHDU(a).writeto(src, overwrite=True)
                subprocess.run([exe, "-O", "-o", str(out), str(src)], capture_output=True, timeout=120)
                with fits.open(out) as h:
                    t = h[1].data
                    x, y, fl = (np.asarray(t["X"], float) - 1.0, np.asarray(t["Y"], float) - 1.0,
                                np.asarray(t["FLUX"], float))
            o = np.argsort(-fl)[:nmax]
            if len(o) >= 8:
                return np.column_stack([x[o], y[o]])
        except Exception:
            pass
    try:   # SEP (Source Extractor as a Python library): same kind of detector, installed with Aletheia
        import sep
        a = np.ascontiguousarray(np.nan_to_num(np.asarray(d, dtype=np.float32), nan=float(np.nanmedian(d))))
        bk = sep.Background(a, bw=16, bh=16)      # Session 42c: a fine background follows the nebulosity
        o = sep.extract(a - bk, 5.0, err=bk.globalrms, minarea=3, deblend_cont=0.005)
        o = o[o["flag"] == 0]
        ell = o["a"] / np.maximum(o["b"], 1e-3)
        o = o[(ell < 1.5) & (o["npix"] < 200)]   # round and compact: stars, not knots of nebula
        o = o[np.argsort(-o["flux"])][:nmax]
        if len(o) >= 8:
            return np.column_stack([np.asarray(o["x"], float), np.asarray(o["y"], float)])
    except Exception:
        pass
    return find_stars(d, nmax=nmax)


def find_stars(d, nmax=300):
    """Bright, isolated peaks with simple centroids (display pixels)."""
    from scipy import ndimage
    d = np.nan_to_num(np.asarray(d, dtype=np.float32), nan=float(np.nanmedian(d)))
    b = 32
    hh, ww = max(1, d.shape[0] // b), max(1, d.shape[1] // b)
    coarse = np.median(d[:hh * b, :ww * b].reshape(hh, b, ww, b).transpose(0, 2, 1, 3).reshape(hh, ww, -1), axis=2) \
        if d.shape[0] >= b and d.shape[1] >= b else np.full((1, 1), np.median(d))
    bkg = ndimage.zoom(coarse, (d.shape[0] / coarse.shape[0], d.shape[1] / coarse.shape[1]), order=1)
    r = ndimage.gaussian_filter(d - bkg, 1.0)
    sig = 1.4826 * np.median(np.abs(r - np.median(r))) or 1.0
    peaks = (r == ndimage.maximum_filter(r, 7)) & (r > 5 * sig)
    peaks[:4, :] = peaks[-4:, :] = peaks[:, :4] = peaks[:, -4:] = False
    ys, xs = np.nonzero(peaks)
    # Session 23d: rank by the light in a 9x9 box, not by the peak. In a stretched 8-bit picture (a JPG for the
    # web) every bright star is flattened at the same top value, so peaks cannot tell them apart and the
    # "brightest" list became almost random; the summed light still grows with the size of the star's disc.
    pos = np.clip(d - bkg, 0, None)
    box = ndimage.uniform_filter(pos, 9) * 81.0
    order = np.argsort(-box[ys, xs])[:nmax]
    out = []
    # Session 23d: centroids re-centred three times in a 7x7 window. A saturated star is a flat disc: the peak
    # pixel is anywhere on it, and one 5x5 centroid around that pixel was pulled up to 2 px off the true centre.
    Hh, Ww = r.shape
    gy, gx = np.mgrid[-3:4, -3:4]
    for y, x in zip(ys[order], xs[order]):
        cx, cy = float(x), float(y)
        good = True
        for _ in range(3):
            ix, iy = int(round(cx)), int(round(cy))
            if not (3 <= ix < Ww - 3 and 3 <= iy < Hh - 3):
                good = False
                break
            w = np.clip(pos[iy - 3:iy + 4, ix - 3:ix + 4], 0, None)
            if w.sum() <= 0:
                good = False
                break
            cx, cy = ix + (gx * w).sum() / w.sum(), iy + (gy * w).sum() / w.sum()
        if good:
            out.append((cx, cy))
    return np.array(out).reshape(-1, 2)


def _local_gaia(centre, radius_deg, glim, n=None):
    """Session 32: (ra, dec, G) brightest first from the PixInsight Gaia files on this computer, or None."""
    try:
        import aletheia_xpsd as xp
        d = xp.gaia_cone(centre.ra.deg, centre.dec.deg, radius_deg, g_max=glim)
    except Exception:
        return None
    if d is None or not d or len(d["g"]) < 8:      # no local coverage here: the online catalogue decides
        return None
    o = np.argsort(d["g"])[: n or None]
    return d["ra"][o], d["dec"][o], d["g"][o]


def _gaia(centre, radius_deg, glim):
    loc = _local_gaia(centre, min(radius_deg, 5.0), glim)
    if loc is not None:
        return SkyCoord(loc[0] * u.deg, loc[1] * u.deg)
    from astroquery.vizier import Vizier
    v = Vizier(columns=["RA_ICRS", "DE_ICRS", "Gmag"], column_filters={"Gmag": f"<{glim}"}, row_limit=8000)
    v.TIMEOUT = 120
    t = v.query_region(centre, radius=radius_deg * u.deg, catalog="I/355/gaiadr3")[0]
    return SkyCoord(np.array(t["RA_ICRS"], float) * u.deg, np.array(t["DE_ICRS"], float) * u.deg)


def gaia_check(disp, to_world, centre, radius_deg, scale_arcsec, gaia=None):
    """Median offset (arcsec) between your stars and Gaia DR3, with the number of matches."""
    stars = find_stars(disp)
    if len(stars) < 5:
        return dict(n=0, note="too few stars found in the image to check")
    ra, dec = to_world(stars[:, 0], stars[:, 1])
    mine = SkyCoord(ra * u.deg, dec * u.deg)
    glim = 13 if radius_deg > 1.5 else (15 if radius_deg > 0.5 else 17)
    ref = gaia(centre, radius_deg, glim) if gaia else _gaia(centre, min(radius_deg, 5.0), glim)
    idx, sep, _ = mine.match_to_catalog_sky(ref)
    tol = max(5.0, 3 * scale_arcsec)
    good = sep.arcsec[sep.arcsec <= tol]
    if len(good) < 5:
        return dict(n=int(len(good)), note="fewer than 5 stars matched Gaia: the solution may be wrong")
    return dict(n=int(len(good)), of=int(len(stars)), median=float(np.median(good)),
                p90=float(np.percentile(good, 90)), limit=float(max(2.0, 0.5 * scale_arcsec)))


# ----------------------------------------------------------------------------- the whole step
# ----------------------------------------------------------------------------- quick solve (Session 20)
QUICK_LIMIT_S = 40       # the quick solve gives up after this and hands over to astrometry.net
# Web edition: a new visitor's pixel scale is unknown, so a ladder of scales (arcsec per pixel of the reduced copy)
# is tried, each with a wide (30 per cent) tolerance; together they cover about 0.5 to 35 arcsec per pixel.
SCALE_LADDER = (2.6, 4.1, 1.6, 6.6, 1.0, 10.5, 17.0, 0.62, 27.0)
LADDER_STEP_S = 15
LADDER_LIMIT_S = 120
LOCAL_BUDGET_S = 60      # Session 44: every solve on this computer (engine, whole sky, ASTAP) ends within this
GAIA_TIMEOUT_S = 45
GAIA_TIERS = (0.12, 0.35, 1.0, 3.0)   # deg: at most four Gaia downloads per solve, shared by the scales tried


def _tiered(gaia_fn):
    """Session 23c: Gaia stars are downloaded once per radius tier and reused (brightest first) by every
    scale whose search radius falls in that tier, instead of one download per scale (each can take 10 to
    60 s). A tier is never used for a radius less than a third of its own: the brightest 6000 stars of a
    wide circle are too few and too bright for a small field."""
    cache = {}
    get_log = []

    def get(centre, radius, n=6000):
        t = next((x for x in GAIA_TIERS if x >= radius), radius)
        key = (round(centre.ra.deg, 6), round(centre.dec.deg, 6), t)
        if key not in cache:
            cache[key] = tuple(np.asarray(a, float) for a in gaia_fn(centre, t, n))
        ra, dec, g = cache[key]
        get_log.append((radius, t))
        sel = SkyCoord(ra * u.deg, dec * u.deg).separation(centre).deg <= radius
        return ra[sel][:n], dec[sel][:n], g[sel][:n]
    get.downloads = lambda: len(cache)
    get.log = get_log
    return get


def _gaia_bright(centre, radius_deg, n=6000):
    """Brightest Gaia DR3 stars around a position: (ra, dec, G) arrays, brightest first."""
    loc = _local_gaia(centre, radius_deg, 19, n)
    if loc is not None:
        return loc
    from astroquery.vizier import Vizier
    v = Vizier(columns=["RA_ICRS", "DE_ICRS", "+Gmag"], column_filters={"Gmag": "<19"}, row_limit=n)
    v.TIMEOUT = GAIA_TIMEOUT_S
    t = v.query_region(centre, radius=radius_deg * u.deg, catalog="I/355/gaiadr3")[0]
    return np.array(t["RA_ICRS"], float), np.array(t["DE_ICRS"], float), np.array(t["Gmag"], float)


def _tangent(ra, dec, c):
    """Gnomonic (TAN) projection around c, in arcsec."""
    a, d = np.radians(ra), np.radians(dec)
    a0, d0 = np.radians(c.ra.deg), np.radians(c.dec.deg)
    cosc = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    xi = np.cos(d) * np.sin(a - a0) / cosc
    eta = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / cosc
    return np.degrees(xi) * 3600, np.degrees(eta) * 3600


def _triangles(p, k=5):
    """Triangles of each star with pairs of its k nearest neighbours: vertex indices ordered by the length of the
    opposite side (longest first), the two side ratios (unchanged by rotation, scale and mirroring) and the
    longest side."""
    from itertools import combinations
    from scipy.spatial import cKDTree
    k = min(k, len(p) - 1)
    _, nn = cKDTree(p).query(p, k + 1)
    tris = np.array(sorted({tuple(sorted((i, a, b))) for i in range(len(p)) for a, b in combinations(nn[i, 1:], 2)}))
    P = p[tris]
    opp = np.stack([np.hypot(*(P[:, 2] - P[:, 1]).T), np.hypot(*(P[:, 0] - P[:, 2]).T),
                    np.hypot(*(P[:, 1] - P[:, 0]).T)], axis=1)        # side opposite each vertex
    order = np.argsort(-opp, axis=1)
    tris = np.take_along_axis(tris, order, axis=1)
    L = np.take_along_axis(opp, order, axis=1)
    ok = L[:, 2] > 1e-6
    return tris[ok], np.c_[L[ok, 1] / L[ok, 0], L[ok, 2] / L[ok, 0]], L[ok, 0]


def _match_patterns(img, cat, s0, tol_scale=0.12, tol_inv=0.015, max_tries=4000):
    """Image star positions (px) against catalogue positions (arcsec, tangent plane). Every pair of similar
    triangles proposes a transform (rotation, mirror, scale near s0, shift); the one that lines up the most stars
    wins. Returns (A 2x2, t, inlier image indices, matched catalogue indices) or None."""
    from scipy.spatial import cKDTree
    ti, ii, li = _triangles(img)
    tc, ic, lc = _triangles(cat)
    pairs = cKDTree(ic).query_ball_point(ii, tol_inv)
    cand = [(a, b) for a, bs in enumerate(pairs) for b in bs if abs(lc[b] / (li[a] * s0) - 1) < tol_scale]
    if not cand:
        return None
    rng = np.random.default_rng(0)
    if len(cand) > max_tries:
        # Session 23d: both lists are brightest first, so a true pair joins stars of similar brightness rank;
        # those pairs are tried first (three quarters), the rest picked at random (one quarter)
        A = np.array(cand)
        score = np.abs(ti[A[:, 0]] / float(len(img)) - tc[A[:, 1]] / float(len(cat))).sum(axis=1)
        order = np.argsort(score, kind="stable")
        best = order[:int(0.75 * max_tries)]
        rest = order[int(0.75 * max_tries):]
        pick = np.concatenate([best, rng.choice(rest, max_tries - len(best), replace=False)])
        cand = [cand[i] for i in pick]
    tree = cKDTree(cat)
    tol = max(3.0, 2.5 * s0)
    # Session 23d: each pair of triangles gives a similarity transform (rotation, scale, mirror, shift: a least
    # squares fit, steadier than an exact three-point affine); stars are first counted with a loose tolerance
    # (a small triangle extrapolated across the whole picture lands a few pixels off), then the best few are
    # refined with every matched star and counted again with the strict tolerance.
    loose = max(3.0, 7.0 * s0)
    top = []
    for a, b in cand:
        sim = _similarity(img[ti[a]], cat[tc[b]])
        if sim is None:
            continue
        A, t, k = sim
        if abs(k / s0 - 1) > tol_scale:
            continue                                # not at about the right scale
        d, j = tree.query(img @ A.T + t)
        n = int((d < loose).sum())
        if n >= 6:
            top.append((n, A, t))
    if not top:
        return None
    top.sort(key=lambda x: -x[0])
    best = (0, None)
    for n0, A, t in top[:10]:
        for tol_i in (loose, 0.5 * (loose + tol), tol):
            d, j = tree.query(img @ A.T + t)
            ok = d < tol_i
            if ok.sum() < 6:
                break
            M = np.c_[img[ok], np.ones(int(ok.sum()))]
            sol, *_ = np.linalg.lstsq(M, cat[j[ok]], rcond=None)   # affine from every matched star
            A, t = sol[:2].T, sol[2]
        d, j = tree.query(img @ A.T + t)
        n = int((d < tol).sum())
        if n > best[0]:
            best = (n, (A, t))
    if best[1] is None or best[0] < 8:
        return None
    A, t = best[1]
    d, j = tree.query(img @ A.T + t)
    keep = d < tol
    return A, t, np.nonzero(keep)[0], j[keep]


def _similarity(X, Y):
    """Least squares rotation + scale (+ mirror) + shift taking points X onto Y: (A 2x2, t, scale) or None."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    best = None
    for refl in (1.0, -1.0):
        z = Xc[:, 0] + 1j * refl * Xc[:, 1]
        wv = Yc[:, 0] + 1j * Yc[:, 1]
        den = float((np.abs(z) ** 2).sum())
        if den <= 0:
            return None
        a = (np.conj(z) * wv).sum() / den
        A = np.array([[a.real, -a.imag], [a.imag, a.real]]) @ np.diag([1.0, refl])
        res = float(((Xc @ A.T - Yc) ** 2).sum())
        if best is None or res < best[0]:
            best = (res, A, my - mx @ A.T, abs(a))
    return best[1], best[2], best[3]


def quick_solve(disp, centre, scale, wide=False, gaia=None, progress=print, limit_s=QUICK_LIMIT_S, tol_scale=0.12):
    """Seconds-fast solve when a rough position and the pixel scale (within about 10 per cent) are known: the
    brightest stars of your image are matched to Gaia DR3 by their triangle patterns, whatever the rotation and
    even if the image is mirrored; a TAN solution is then fitted to every matched star and checked.
    wide=True when the rough position is a target somewhere in the image rather than its centre.
    Returns (WCS for the display copy, number of matched stars)."""
    import time
    from astropy.wcs.utils import fit_wcs_from_points
    t0 = time.time()
    H, W = disp.shape
    xy = find_stars(disp, nmax=400)
    if len(xy) < 15:
        raise RuntimeError(f"only {len(xy)} stars found in the image")
    half = 0.5 * np.hypot(W, H) * scale / 3600.0            # image half-diagonal, deg
    radius = min((2.1 if wide else 1.3) * half, 3.0)
    ra, dec, g = (gaia or _gaia_bright)(centre, radius)
    if len(ra) < 15:
        raise RuntimeError("too few Gaia stars around that position")
    allsky = SkyCoord(ra * u.deg, dec * u.deg)
    gx, gy = _tangent(ra, dec, centre)
    plane = np.c_[gx, gy]
    # Session 23d: the triangles are made from each star's nearest neighbours, so the Gaia list must be as
    # crowded as your star list: the Gaia circle is several times larger than the picture, so it needs that
    # many times more stars (before, it had 2 to 4 times too few, and real images found no match).
    area = (np.pi * (radius * 3600.0) ** 2) / (W * H * scale ** 2)
    passes = []
    for n_img in (60, 100, 150):
        for k in (1.0, 1.6):
            n_cat = int(min(len(plane), max(40, k * n_img * area)))
            if (min(n_img, len(xy)), n_cat) not in passes:
                passes.append((min(n_img, len(xy)), n_cat))
    for n_img, n_cat in passes:
        if time.time() - t0 > limit_s:
            break
        m = _match_patterns(xy[:n_img], plane[:n_cat], scale, tol_scale=tol_scale)
        if m is None:
            continue
        A, t, ii, jj = m
        w = fit_wcs_from_points((xy[ii, 0], xy[ii, 1]), allsky[jj], proj_point="center", projection="TAN")
        for _ in range(2):   # refine with every star in the image that has a Gaia star where the solution puts it
            wra, wdec = w.all_pix2world(xy[:, 0], xy[:, 1], 0)
            i, sep, _ = SkyCoord(wra * u.deg, wdec * u.deg).match_to_catalog_sky(allsky)
            ok = sep.arcsec <= max(2.5, 1.5 * scale)
            if ok.sum() < 10:
                break
            w = fit_wcs_from_points((xy[ok, 0], xy[ok, 1]), allsky[i[ok]], proj_point="center", projection="TAN")
        if ok.sum() >= 10 and np.median(sep.arcsec[ok]) <= max(2.0, 1.0 * scale) and _not_chance(w, xy, ok, allsky,
                                                                                                    W, H, scale):
            progress(f"quick solve: {int(ok.sum())} stars matched to Gaia in {time.time() - t0:.0f} s")
            return w, int(ok.sum())
    raise RuntimeError(f"no match found in {time.time() - t0:.0f} s")


def _not_chance(w, xy, ok, allsky, W, H, scale):
    """Session 23c: refuses a false match. The fitted scale must be near the scale tried, and far more of your
    stars must sit on Gaia stars than chance alone would give in a field this crowded."""
    from astropy.wcs.utils import proj_plane_pixel_scales
    fitted = float(np.mean(proj_plane_pixel_scales(w))) * 3600
    if not 0.65 < fitted / scale < 1.5:
        return False
    try:
        px, py = w.all_world2pix(allsky.ra.deg, allsky.dec.deg, 0, quiet=True)
    except Exception:
        px, py = w.wcs_world2pix(allsky.ra.deg, allsky.dec.deg, 0)
    n_in = int(((px >= 0) & (px < W) & (py >= 0) & (py < H)).sum())
    tol_px = max(2.5, 1.5 * scale) / fitted
    p_chance = min(1.0, n_in * np.pi * tol_px ** 2 / float(W * H))
    frac = ok.sum() / float(len(xy))
    return frac >= max(0.15, 5 * p_chance)


def remembered_scale(scales_file, shape):
    """Arcsec per pixel of an image of this size (same camera and telescope) from an earlier solve, or None."""
    try:
        return float(json.loads(Path(scales_file).read_text())[f"{shape[1]}x{shape[0]}"])
    except Exception:
        return None


def remember_scale(scales_file, shape, scale):
    try:
        f = Path(scales_file)
        data = json.loads(f.read_text()) if f.exists() else {}
        data[f"{shape[1]}x{shape[0]}"] = round(float(scale), 5)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(data, indent=1))
    except Exception:
        pass


def parse_width(text):
    """Image width typed by the user -> degrees, or None. '1.2', '1.2 deg', '45\'', '45 arcmin', '90"'."""
    t = (text or "").strip().lower().replace("°", " deg")
    m = re.match(r"^([0-9]*\.?[0-9]+)\s*(deg|d|degrees?|'|arcmin|amin|m|\"|arcsec|asec|s)?$", t)
    if not m:
        return None
    v, unit = float(m.group(1)), m.group(2) or "deg"
    if unit in ("'", "arcmin", "amin", "m"):
        v /= 60.0
    elif unit in ('"', "arcsec", "asec", "s"):
        v /= 3600.0
    return v if 0.01 <= v <= 60 else None


def plate_solve(path, key=None, progress=print, http=None, gaia=None, cache_dir=None, hint=None, scales_file=None,
                quick_gaia=None, index_dirs=None, index_fetch=None, width_deg=None, budget_s=None, preview=None):
    """hint: rough position (SkyCoord) of anything in the image, optional; scales_file: remembered pixel scales.
    index_dirs: (local folder, Drive folder) for the astrometry.net index files of the local solve (Session 23e);
    None = no local solve. index_fetch: replaces the index download (tests)."""
    t_start = time.time()
    budget = float(budget_s or LOCAL_BUDGET_S)
    progress(f"reading {Path(path).name}...")
    grey, rgb, header = read_image(path)
    f = max(1, int(np.ceil(max(grey.shape) / MAX_SIDE)))
    disp, disp_rgb = reduce(grey, f), (reduce(rgb, f).astype(np.uint8) if rgb is not None else None)
    if preview is not None:      # Session 45: the screen shows the picture while it is being solved
        preview(disp, disp_rgb)
    w = header_wcs(header)
    saved = Path(cache_dir) / f"{Path(path).stem}_solved.fits" if cache_dir else None
    if w is not None:
        k, method, job = f, "solution already in the file", None
    elif saved is not None and saved.exists() and saved.stat().st_mtime >= Path(path).stat().st_mtime:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w = WCS(fits.getheader(saved), naxis=2)
        k, method, job = 1, "saved solution", None
    else:
        hh = hints_from_header(header, f)
        scale_guess = 0.5 * (hh["scale_lower"] + hh["scale_upper"]) if "scale_lower" in hh else None
        scale_from_memory = False
        if scale_guess is None and scales_file:
            mem = remembered_scale(scales_file, grey.shape)
            scale_guess = mem * f if mem else None
            scale_from_memory = bool(mem)
        if width_deg:      # Session 32: the image width you typed (most reliable when given)
            scale_guess = float(width_deg) * 3600.0 / disp.shape[1]
            scale_from_memory = False
            progress(f"using your image width: {width_deg:.3g} deg ({scale_guess / f:.2f} arcsec per pixel)")
        centre_guess, wide = (hint, True) if hint is not None else (
            (SkyCoord(hh["center_ra"] * u.deg, hh["center_dec"] * u.deg), False) if "center_ra" in hh else (None, False))
        w = job = None
        quick_note = ""
        engine_ran = False
        xy_once = {}

        def stars():   # Session 44b: found once per solve (was found again for every method)
            if "xy" not in xy_once:
                xy_once["xy"] = engine_stars(disp, nmax=200)
            return xy_once["xy"]

        def stars_bright():   # Session 44e: the second list, searched alongside the first
            if "xyb" not in xy_once:
                try:
                    xy_once["xyb"] = engine_stars(disp, nmax=200, bright=True)
                except Exception:
                    xy_once["xyb"] = None
            return xy_once["xyb"]
        quick_sky = None
        if index_dirs is not None and index_dirs[1] is None:
            # Session 44b: the whole-sky library first, but only the picture size solved last time and the wide
            # fields: about 1 s when it matches (Abell 1: 1 s), a few seconds lost when it does not
            try:
                import aletheia_index as ix
                if ix.sky_ready(index_dirs[0]):
                    width_q = (max(disp.shape) * scale_guess / 60.0) if (scale_guess and not scale_from_memory) else None
                    res = ix.solve_sky(stars(), disp.shape, index_dirs[0], progress, width_arcmin=width_q,
                                       xy_alt=stars_bright(),
                                       limit_total_s=min(15.0, 0.25 * budget), quick=True,
                                       memory_file=(Path(scales_file).with_name("sky_solves.json")
                                                    if scales_file else None))
                    w, k = res["wcs"], 1
                    method = (f"astrometry.net engine on this computer, whole sky ({res['stage']}, "
                              f"{res['matched']} stars matched, {res['seconds']:.0f} s)")
            except StopRequested:
                raise
            except Exception as exc:
                quick_sky = getattr(exc, "tried_groups", None)
        if w is None and centre_guess is not None and index_dirs is not None:
            # Session 23e: the real astrometry.net engine, here, with index files kept in your Drive. It needs
            # no pixel scale and no Gaia download, and takes seconds once the index files are in place.
            try:
                import aletheia_index as ix
                xy = stars()
                field = max(disp.shape) * scale_guess / 60.0 if scale_guess else None
                # Session 44: with the whole-sky library on this computer nothing is downloaded during a solve
                # (a missing file used to start a web download that could hold the solve for a minute or more)
                offline = index_dirs[1] is None and ix.sky_ready(index_dirs[0])
                res = ix.solve(xy, disp.shape, centre_guess.ra.deg, centre_guess.dec.deg, index_dirs, progress,
                               field_arcmin=field, fetch=index_fetch, offline=offline,
                               limit_total_s=min(20, 0.5 * budget) if offline else 420)
                w, k = res["wcs"], 1
                method = f"astrometry.net engine on this computer ({res['matched']} stars matched)"
            except Exception as exc:
                engine_ran = bool(getattr(exc, "engine_ran", False))
                quick_note = " ".join(str(exc).split())[:160]
                progress(f"local solve did not work ({quick_note})")
        # Session 32: no position, but the whole-sky index files are on this computer: the astrometry.net
        # engine searches the whole sky here, like the website does
        sky_tried = False
        if w is None and index_dirs is not None:   # Session 42c: also when a position was given but did not match
            try:
                import aletheia_index as ix
                if ix.sky_ready(index_dirs[0]):
                    sky_tried = True
                    width_am = (max(disp.shape) * scale_guess / 60.0) if scale_guess else None
                    res = ix.solve_sky(stars(), disp.shape, index_dirs[0], progress, skip=quick_sky,
                                       xy_alt=stars_bright(),
                                       width_arcmin=width_am if not scale_from_memory else None,
                                       limit_total_s=max(10.0, budget - (time.time() - t_start) - 8),
                                       memory_file=(Path(scales_file).with_name("sky_solves.json")
                                                    if scales_file else None))
                    w, k = res["wcs"], 1
                    method = (f"astrometry.net engine on this computer, whole sky ({res['stage']}, "
                              f"{res['matched']} stars matched, {res['seconds']:.0f} s)")
            except StopRequested:
                raise
            except Exception as exc:
                note = " ".join(str(exc).split())[:160]
                quick_note = (quick_note + "; " if quick_note else "") + f"whole-sky engine: {note}"
                progress(f"whole-sky solve did not work ({note})")
        # Session 31b: ASTAP on this computer, when installed: solves with or without a position, offline, so
        # astrometry.net (a website that can be down) is only the last resort.
        if w is None:
            try:
                import aletheia_astap as astp
                if not astp.available():
                    quick_note = (quick_note + "; " if quick_note else "") + f"ASTAP: {astp.why_not()}"
                    progress(f"ASTAP cannot run: {astp.why_not()}")
                if astp.available():
                    left = budget - (time.time() - t_start) if engine_ran or sky_tried else astp.TOTAL_LIMIT_S
                    if left < 6:
                        raise RuntimeError(f"no time left within {budget:.0f} s")
                    res = astp.solve(disp, scale_guess, centre_guess, progress, limit_s=left,
                                     also_ladder=scale_from_memory)
                    w, k = res["wcs"], 1
                    method = f"ASTAP on this computer ({res['database'].upper()} star database, {res['seconds']:.0f} s)"
            except StopRequested:
                raise
            except Exception as exc:
                note = " ".join(str(exc).split())[:120]
                quick_note = (quick_note + "; " if quick_note else "") + f"ASTAP: {note}"
                progress(f"ASTAP did not solve it ({note})")
        # Session 27f: no position anywhere. The local blind solve only works for fields over about 40', so it
        # is tried only when a remembered pixel scale shows the field is that wide; every other image goes
        # straight to astrometry.net, which solves any field with no position at all.
        blind_wide = False
        if w is None and centre_guess is None and index_dirs is not None and scale_guess:
            import aletheia_index as ix
            blind_wide = max(disp.shape) * scale_guess / 60.0 >= ix.BLIND[2]
        if w is None and centre_guess is None and index_dirs is not None and (blind_wide or not key):
            if not blind_wide:
                raise RuntimeError("no rough position and no astrometry.net key: add your free key in "
                                   "Aletheia/config/aletheia.env (then no position is ever needed), or type a rough "
                                   "position (an object name, or the RA Dec of anything in the picture)")
            # Session 24: a blind solve on the whole sky (wide fields only)
            try:
                import aletheia_index as ix
                res = ix.solve_blind(stars(), disp.shape, index_dirs, progress, fetch=index_fetch)
                w, k = res["wcs"], 1
                method = f"astrometry.net engine on this computer, blind ({res['matched']} stars matched)"
            except Exception as exc:
                quick_note = " ".join(str(exc).split())[:120]
                progress(f"blind solve did not work ({quick_note})")
        if budget_s is not None and w is None:   # Session 44: a strict budget (a circle cut-out): no slow fall-backs
            raise RuntimeError(f"no match on this computer within {budget:.0f} s")
        if w is None and centre_guess is not None and (scale_guess or not engine_ran) and \
                not (sky_tried and time.time() - t_start > budget):   # Session 44: no extra minutes after the budget
            # the known or remembered scale first; then (unknown scale, or a remembered one that does not fit
            # this image, e.g. another telescope with the same camera) a ladder of common scales
            ladder = [] if engine_ran else [(s, 0.3, LADDER_STEP_S) for s in SCALE_LADDER]
            tries = ([(scale_guess, 0.12, QUICK_LIMIT_S)] if scale_guess else []) + ladder
            t_q = time.time()
            local_note, quick_note = quick_note, ""
            gaia_shared = _tiered(quick_gaia or _gaia_bright)
            for n, (s_try, tol, lim) in enumerate(tries, 1):
                if n == 1 and scale_guess:
                    progress("quick solve: matching your stars to Gaia DR3...")
                else:
                    if time.time() - t_q > LADDER_LIMIT_S:
                        quick_note = f"no match within {LADDER_LIMIT_S} s"
                        break
                    k_ = n - (1 if scale_guess else 0)
                    progress(f"quick solve: trying a pixel scale of about {s_try * 1.0 / f:.1f}\"/px "
                             f"({k_} of {len(ladder)}, {time.time() - t_q:.0f} s so far)...")
                try:
                    w, _ = quick_solve(disp, centre_guess, s_try, wide, gaia_shared, lambda m: None, lim, tol)
                    k, method = 1, "quick solve (Gaia DR3)"
                    break
                except Exception as exc:
                    quick_note = " ".join(str(exc).split())[:60]
                    if "Gaia" in quick_note and "few" not in quick_note:
                        break
            if local_note:
                quick_note = local_note + (f"; quick solve: {quick_note}" if quick_note else "")
            if w is None and key:
                progress(f"quick solve did not work ({quick_note}); asking astrometry.net")
        if w is None:
            if not key:
                if centre_guess is None:
                    raise RuntimeError("type a rough position in the box (an object name, or the RA Dec of anything in "
                                       "the picture, even 2 or 3 degrees off) and press Plate solve again"
                                       + (f" ({quick_note})" if quick_note else ""))
                raise RuntimeError(f"the stars could not be matched near that position ({quick_note}). Check the "
                                   "rough position is inside the picture; a less stretched image or a FITS file helps")
            if scale_guess and "scale_lower" not in hh:
                hh.update(scale_units="arcsecperpix", scale_lower=0.85 * scale_guess, scale_upper=1.15 * scale_guess)
            if hint is not None:
                half = 0.5 * np.hypot(*disp.shape) * (scale_guess or 3.0) / 3600.0
                hh.update(center_ra=hint.ra.deg, center_dec=hint.dec.deg, radius=float(min(10.0, max(1.0, 2.5 * half))))
            progress(("no position needed: " if centre_guess is None else "")
                     + "sending a reduced, private copy to astrometry.net" + (" with hints" if hh else "")
                     + " (usually 1 to 5 minutes, up to 8 when its queue is busy; Stop works)...")
            try:
                hdr, job = solve_nova(_fits_bytes(disp), key, hh, progress, http=http)
            except Exception as exc:   # say what was tried before astrometry.net (Session 23b)
                before = (f"the quick solve did not match first ({quick_note})" if centre_guess is not None else
                          (f"tried first: {quick_note}; " if quick_note else "") +
                          "no rough position was given, so the quick solve (seconds) could not run. Type the image "
                          "width (e.g. 1.2 deg or 45') so ASTAP needs only one try, or an object name or the RA Dec "
                          "of anything in the picture, and try again")
                raise RuntimeError(f"{' '.join(str(exc).split())[:90]}; {before}") from exc
            w, k, method = WCS(hdr, naxis=2), 1, "astrometry.net"

    def to_world(xs, ys):
        return w.all_pix2world(np.asarray(xs, float) * k + (k - 1) / 2.0,
                               np.asarray(ys, float) * k + (k - 1) / 2.0, 0)
    def to_pixel(ra, dec):   # sky -> display pixel (FITS orientation, row 0 = bottom)
        ra, dec = np.atleast_1d(np.asarray(ra, float)), np.atleast_1d(np.asarray(dec, float))
        try:
            sx, sy = w.all_world2pix(ra, dec, 0, quiet=True)
        except Exception:
            sx, sy = w.wcs_world2pix(ra, dec, 0)
        return (sx - (k - 1) / 2.0) / k, (sy - (k - 1) / 2.0) / k
    H, W_ = disp.shape
    cx, cy = (W_ - 1) / 2.0, (H - 1) / 2.0
    c0, cn = to_world([cx, cx], [cy, cy + 10])
    centre = SkyCoord(c0[0] * u.deg, cn[0] * u.deg)
    up = SkyCoord(c0[1] * u.deg, cn[1] * u.deg)
    scale = centre.separation(up).arcsec / 10.0
    pa_up = centre.position_angle(up).deg % 360          # direction of the image's "up", east of north
    cor = to_world([0, W_ - 1], [0, H - 1])
    radius = max(SkyCoord(cor[0] * u.deg, cor[1] * u.deg).separation(centre).deg)
    if method.startswith(("astrometry.net engine", "ASTAP", "saved solution", "position from")):
        # Session 44: these matches are already verified against a star catalogue (the engine and ASTAP accept a
        # match only when many stars agree); the extra Gaia check could add up to 45 s to every solve
        check = dict(n=0, note="not needed: the match was verified by the solver itself")
    else:
        progress("checking the solution against Gaia DR3 (at most 45 s)...")
        check = _limited(lambda: gaia_check(disp, to_world, centre, radius, scale, gaia), 45,
                         dict(n=0, note="skipped: Gaia DR3 did not answer within 45 s"))
    if scales_file and ((check.get("median") is not None and check["median"] <= check["limit"])
                        or method.startswith("astrometry.net engine")):
        remember_scale(scales_file, grey.shape, scale / f)   # next image from this camera solves quickly
    return dict(path=str(path), method=method, job=job, factor=f, k=k, wcs=w, to_world=to_world, to_pixel=to_pixel,
                seconds=round(time.time() - t_start, 1),
                disp=disp,
                rgb=disp_rgb, centre=centre, scale=scale, pa_up=pa_up, radius=radius,
                width_arcmin=W_ * scale / 60, height_arcmin=H * scale / 60, check=check)


def _limited(fn, limit_s, fallback):
    """Session 23e: runs fn in a thread and stops waiting after limit_s (a slow catalogue service must never
    hold the screen); an error is reported in the fallback's note."""
    import threading
    box = {}

    def run():
        try:
            box["v"] = fn()
        except Exception as exc:
            box["e"] = exc
    th = threading.Thread(target=run, daemon=True)
    th.start()
    th.join(limit_s)
    if "v" in box:
        return box["v"]
    if "e" in box:
        return dict(fallback, note=f"could not run: {' '.join(str(box['e']).split())[:60]}")
    return dict(fallback)


def summary(sol):
    c, ch = sol["centre"], sol["check"]
    s = (f"{Path(sol['path']).name}: {sol['method']}" + (f" in {sol['seconds']:.0f} s" if sol.get("seconds") else "")
         + f"; centre RA {c.ra.to_string(u.hour, sep=':', precision=1)} "
         f"Dec {c.dec.to_string(sep=':', precision=0, alwayssign=True)}; {sol['scale']:.2f}\"/px on the "
         f"reduced copy (x{sol['factor']}); field {sol['width_arcmin']:.1f}' x {sol['height_arcmin']:.1f}'; "
         f"image up points {sol['pa_up']:.1f} deg east of north")
    if ch.get("median") is not None:
        ok = ch["median"] <= ch["limit"]
        s += (f"; Gaia check: {ch['n']} stars matched, typical offset {ch['median']:.2f}\" "
              f"({'within' if ok else 'ABOVE'} the {ch['limit']:.1f}\" limit)")
    else:
        s += f"; Gaia check: {ch.get('note', 'not done')}"
    return s


def save_solution(sol, folder):
    """Text summary, plus the astrometry.net solution (valid for the reduced copy) so it is never solved twice.
    Solutions that came with the file are not copied: the original file already holds them."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = Path(sol["path"]).stem
    if sol["method"] not in ("solution already in the file", "saved solution"):   # solved here: keep it (Session 44: all solvers)
        hdr = sol["wcs"].to_header(relax=True)
        hdr["ALETHF"] = (sol["factor"], "solution is for the copy reduced by this factor")
        fits.PrimaryHDU(header=hdr).writeto(folder / f"{stem}_solved.fits", overwrite=True)
    (folder / f"{stem}_solution.txt").write_text(summary(sol) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- hover viewer
def hover_grid(sol, step=GRID_STEP):
    """RA/Dec on a coarse grid in screen order (row 0 = top), RA unwrapped around the centre."""
    H, W_ = sol["disp"].shape
    xs = np.unique(np.r_[np.arange(0, W_, step), W_ - 1]).astype(float)
    ys_screen = np.unique(np.r_[np.arange(0, H, step), H - 1]).astype(float)
    X, Y = np.meshgrid(xs, ys_screen)
    ra, dec = sol["to_world"](X, (H - 1) - Y)
    ra0 = sol["centre"].ra.deg
    ra = ((ra - ra0 + 180.0) % 360.0) - 180.0 + ra0
    return xs, ys_screen, np.round(ra, 7), np.round(dec, 7)


def _jpeg(sol):
    """The display copy as a JPEG (screen order, top row first); JPEG keeps the notebook small."""
    from PIL import Image
    d = sol["disp"]
    lo, hi = np.nanpercentile(d, 5), np.nanpercentile(d, 99.7)
    img = sol["rgb"] if sol["rgb"] is not None else \
        (np.arcsinh(5 * np.clip((d - lo) / (hi - lo + 1e-9), 0, 1)) / np.arcsinh(5) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(np.flipud(img))).save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode()


def viewer_html(sol, uid, width=760, callback="aletheia.pick", known=None, circle_callback="aletheia.circle"):
    """Your image with a crosshair: wheel to zoom, drag to pan, live RA/Dec, a magnifier, click to pin a point
    (optionally snapped to the nearest star's centre); the last pin is sent to the position box."""
    xs, ys, ra, dec = hover_grid(sol)
    H, W_ = sol["disp"].shape
    st = find_stars(sol["disp"], nmax=4000)       # precise centres from the real data, for snapping
    stars = [[round(float(x), 2), round(float((H - 1) - y), 2)] for x, y in st]
    cfg = dict(W=W_, H=H, xs=xs.tolist(), ys=ys.tolist(), ra=ra.tolist(), dec=dec.tolist(), cb=callback,
               scale=float(sol["scale"]), stars=stars, known=known or [], cb2=circle_callback,
               rmax=round(max(0.5, min(60.0, min(W_, H) * float(sol["scale"]) / 120.0)), 2))
    cw = int(min(width, round(width * W_ / H)))     # tall images: keep the canvas within width x width
    ch = int(round(cw * H / W_))
    return """
<div id="V{uid}" style="font-family:monospace;color:#E6E2D8;display:flex;gap:12px;align-items:flex-start">
 <div>
  <div style="margin-bottom:4px;font-size:11px;color:#A3A8AE">
   <button id="F{uid}">Fit</button>
   <label><input id="S{uid}" type="checkbox" checked> snap to nearest star</label>
   <button id="X{uid}">Clear pins</button>
   <label><input id="O{uid}" type="checkbox" checked> catalogued objects</label>
   <label title="RA/Dec grid with labels, compass and scale bar"><input id="R{uid}" type="checkbox" checked> grid</label>
   <span class="ws-hint">&nbsp;wheel = zoom · drag = pan · click = pin</span>
  </div>
  <div style="margin-bottom:6px;font-size:12px;color:#A3A8AE;display:flex;align-items:center;gap:8px">
   <button id="Q{uid}" title="Circle tool: click to place, or press and drag to draw it to the nebula's size">Circle</button>
   <input id="Z{uid}" type="range" min="0.05" max="{rmax}" step="0.05" value="1" style="width:180px" title="Circle radius, up to 1 degree">
   <span id="Y{uid}" style="min-width:90px">radius 1.00'</span>
   <button id="A{uid}" title="Analyse the area inside the circle and use it in the report">Analyse circle</button>
  </div>
  <canvas id="M{uid}" width="{w}" height="{h}" style="background:#000;cursor:none;display:block;border-radius:0"></canvas>
  <div id="C{uid}" style="color:#EC8442;margin-top:4px">RA --  Dec --</div>
  <div id="G{uid}" style="font-size:11px;margin-top:2px"></div>
 </div>
 <div style="width:240px">
  <canvas id="L{uid}" width="200" height="200" style="background:#000;border:1px solid #333"></canvas>
  <div style="color:#A3A8AE;font-size:11px">magnifier (x8 of the screen)</div>
  <div id="P{uid}" style="font-size:12px;margin-top:8px;white-space:pre-line"></div>
  <div id="K{uid}" style="color:#EC8442;font-size:12px;margin-top:6px"></div>
 </div>
</div>
<script>
(function() {{
 const aletheiaCall = (name, args) => {{   // Colab, or the web edition's bridge (Session 22)
   if (window.google && google.colab && google.colab.kernel) return google.colab.kernel.invokeFunction(name, args, {{}});
   if (window.aletheiaBridge) return window.aletheiaBridge(name, args);
   throw new Error("not connected to Aletheia"); }};
 const g = {cfg}, $ = (k) => document.getElementById(k + "{uid}") || {{style: {{}}, value: "", textContent: "", classList: {{add() {{}}, remove() {{}}, toggle() {{}}}}}};   // Session 44: a replaced viewer no longer throws
 const cv = $("M"), cx = cv.getContext("2d"), lp = $("L"), lx = lp.getContext("2d");
 const img = new Image();
 let U = 1, s = 1, ox = 0, oy = 0, mouse = null, down = null, pins = [];
 let circleMode = false, circ = null, rArc = 1.0;      // circle tool (Session 21): centre in image pixels, radius in arcmin
 function setR(v) {{ rArc = Math.min(Math.max(v, 0.05), g.rmax); $("Z").value = rArc; $("Y").textContent = "radius " + rArc.toFixed(2) + "'"; }}
 function idx(a, v) {{ let i = 0; while (i < a.length - 2 && a[i + 1] < v) i++; return i; }}
 function sky(px, py) {{
   const i = idx(g.xs, px), j = idx(g.ys, py);
   const tx = Math.min(Math.max((px - g.xs[i]) / (g.xs[i + 1] - g.xs[i]), 0), 1);
   const ty = Math.min(Math.max((py - g.ys[j]) / (g.ys[j + 1] - g.ys[j]), 0), 1);
   const b = (A) => (1 - ty) * ((1 - tx) * A[j][i] + tx * A[j][i + 1]) + ty * ((1 - tx) * A[j + 1][i] + tx * A[j + 1][i + 1]);
   return [((b(g.ra) % 360) + 360) % 360, b(g.dec)];
 }}
 function hms(d) {{ let h = d / 15, H = Math.floor(h), m = (h - H) * 60, M = Math.floor(m), S = (m - M) * 60;
   if (S >= 59.995) {{ S = 0; M += 1; }} if (M >= 60) {{ M = 0; H = (H + 1) % 24; }}
   return String(H).padStart(2, "0") + ":" + String(M).padStart(2, "0") + ":" + S.toFixed(2).padStart(5, "0"); }}
 function dms(d) {{ const sg = d < 0 ? "-" : "+"; d = Math.abs(d); let D = Math.floor(d), m = (d - D) * 60, M = Math.floor(m), S = (m - M) * 60;
   if (S >= 59.95) {{ S = 0; M += 1; }} if (M >= 60) {{ M = 0; D += 1; }}
   return sg + String(D).padStart(2, "0") + ":" + String(M).padStart(2, "0") + ":" + S.toFixed(1).padStart(4, "0"); }}
 // canvas position <-> image pixel (pixel centres at integers, y downwards as on screen)
 const toImg = (x, y) => [ox + x / s - 0.5, oy + y / s - 0.5];
 const toCv = (px, py) => [(px + 0.5 - ox) * s, (py + 0.5 - oy) * s];
 function fit() {{ s = Math.min(cv.width / g.W, cv.height / g.H); ox = (g.W - cv.width / s) / 2; oy = (g.H - cv.height / s) / 2; draw(); }}
 function snap(px, py) {{   // nearest star found by Aletheia (centres measured on the real data), within 6 pixels
   let best = null, bd = 36;
   g.stars.forEach((t) => {{ const d = (t[0] - px) ** 2 + (t[1] - py) ** 2; if (d < bd) {{ bd = d; best = t; }} }});
   return best ? best : [px, py];
 }}
 function draw() {{
   {{ const R = cv.getBoundingClientRect(); U = R.width > 40 ? Math.min(2.2, Math.max(1, cv.width / R.width)) : 1; }}      // Session 48: labels keep their size when the picture is shown smaller
   cx.fillStyle = "#000"; cx.fillRect(0, 0, cv.width, cv.height);
   if (img.complete && img.naturalWidth) {{ cx.imageSmoothingEnabled = s < 2;
     cx.drawImage(img, ox, oy, cv.width / s, cv.height / s, 0, 0, cv.width, cv.height); }}
   cx.strokeStyle = "#E8A33D"; cx.fillStyle = "#E8A33D"; cx.font = (12 * U).toFixed(1) + "px 'IBM Plex Sans Condensed', -apple-system, 'Segoe UI', sans-serif";
   if ($("O").checked) {{ cx.font = (11 * U).toFixed(1) + "px 'IBM Plex Sans Condensed', -apple-system, 'Segoe UI', sans-serif"; const boxes = [];
     g.known.forEach((o) => {{ const c = toCv(o.x, o.y); if (c[0] < -20 || c[1] < -20 || c[0] > cv.width + 20 || c[1] > cv.height + 20) return;
       cx.strokeStyle = cx.fillStyle = colour(o.kind); cx.beginPath();
       if (o.kind === "your catalogue") cx.rect(c[0] - 8, c[1] - 8, 16, 16); else cx.arc(c[0], c[1], 9, 0, 2 * Math.PI);
       cx.stroke();
       const w = cx.measureText(o.name).width; let y = c[1] + 4;   // move a label down until it overlaps no other
       while (boxes.some((b) => c[0] + 11 < b[0] + b[2] && b[0] < c[0] + 11 + w && Math.abs(b[1] - y) < 13)) y += 13;
       boxes.push([c[0] + 11, y, w]);
       if (y !== c[1] + 4) {{ cx.beginPath(); cx.moveTo(c[0] + 9, c[1] + 2); cx.lineTo(c[0] + 11, y - 4); cx.stroke(); }}
       cx.fillText(o.name, c[0] + 11, y); }}); }}
   if (circ) {{ const c = toCv(circ[0], circ[1]), R = rArc * 60 / g.scale * s;
     cx.save(); cx.strokeStyle = "#E2694F"; cx.lineWidth = 1.6; cx.setLineDash([6, 4]); cx.beginPath(); cx.arc(c[0], c[1], R, 0, 2 * Math.PI); cx.stroke();
     cx.setLineDash([]); cx.beginPath(); cx.moveTo(c[0] - 5, c[1]); cx.lineTo(c[0] + 5, c[1]); cx.moveTo(c[0], c[1] - 5); cx.lineTo(c[0], c[1] + 5); cx.stroke();
     cx.fillStyle = "#E5484D"; cx.font = (12 * U).toFixed(1) + "px 'IBM Plex Sans Condensed', -apple-system, 'Segoe UI', sans-serif";
     cx.fillText("r " + rArc.toFixed(2) + "'", c[0] + R * 0.72 + 4, c[1] - R * 0.72 - 4); cx.restore(); }}
   if ($("R").checked) graticule();
   cx.strokeStyle = "#E8A33D"; cx.fillStyle = "#E8A33D"; cx.font = (12 * U).toFixed(1) + "px 'IBM Plex Sans Condensed', -apple-system, 'Segoe UI', sans-serif";
   pins.forEach((p, n) => {{ const c = toCv(p[0], p[1]);
     if (n === pins.length - 1) {{   // Session 33: the current target in corner brackets
       const h = 22, k = 7; cx.lineWidth = 1.6; cx.beginPath();
       [[-1, -1], [1, -1], [-1, 1], [1, 1]].forEach(([sx, sy]) => {{ const x = c[0] + sx * h, y = c[1] + sy * h;
         cx.moveTo(x, y - sy * k); cx.lineTo(x, y); cx.lineTo(x - sx * k, y); }}); cx.stroke(); cx.lineWidth = 1;
       cx.fillText(String(n + 1), c[0] + h + 4, c[1] - h + 4); }}
     else {{ cx.beginPath(); cx.arc(c[0], c[1], 7, 0, 2 * Math.PI); cx.stroke(); cx.fillText(String(n + 1), c[0] + 9, c[1] - 9); }} }});
   if (mouse) {{
     cx.strokeStyle = "rgba(190,200,210,0.75)"; cx.lineWidth = 1; cx.beginPath();
     cx.moveTo(0, mouse[1] + 0.5); cx.lineTo(mouse[0] - 6, mouse[1] + 0.5); cx.moveTo(mouse[0] + 6, mouse[1] + 0.5); cx.lineTo(cv.width, mouse[1] + 0.5);
     cx.moveTo(mouse[0] + 0.5, 0); cx.lineTo(mouse[0] + 0.5, mouse[1] - 6); cx.moveTo(mouse[0] + 0.5, mouse[1] + 6); cx.lineTo(mouse[0] + 0.5, cv.height);
     cx.stroke();
     const q = toImg(mouse[0], mouse[1]), r = 12.5 / s;   // magnifier: 25 screen pixels -> 200
     lx.fillStyle = "#000"; lx.fillRect(0, 0, 200, 200); lx.imageSmoothingEnabled = false;
     if (img.complete) lx.drawImage(img, q[0] + 0.5 - r, q[1] + 0.5 - r, 2 * r, 2 * r, 0, 0, 200, 200);
     lx.strokeStyle = "#E8A33D"; lx.beginPath(); lx.moveTo(0, 100); lx.lineTo(90, 100); lx.moveTo(110, 100); lx.lineTo(200, 100);
     lx.moveTo(100, 0); lx.lineTo(100, 90); lx.moveTo(100, 110); lx.lineTo(100, 200); lx.stroke();
   }}
 }}
 // Session 33: RA/Dec grid with edge labels, compass and scale bar (from the solution itself)
 const nice = (v, list) => list.reduce((a, b) => Math.abs(Math.log(b / v)) < Math.abs(Math.log(a / v)) ? b : a);
 function graticule() {{
   const nI = g.xs.length, nJ = g.ys.length, jm = Math.floor(nJ / 2), im = Math.floor(nI / 2);
   const ra0 = g.ra[jm][im], un = (v) => ((v - ra0 + 540) % 360) - 180;
   let dmin = 1e9, dmax = -1e9, rmin = 1e9, rmax = -1e9;
   for (let j = 0; j < nJ; j++) for (let i = 0; i < nI; i++) {{ const d = g.dec[j][i], r = un(g.ra[j][i]);
     dmin = Math.min(dmin, d); dmax = Math.max(dmax, d); rmin = Math.min(rmin, r); rmax = Math.max(rmax, r); }}
   const visible = (dmax - dmin) / Math.max(1, s * g.W / cv.width);
   const dstep = nice(Math.max(visible / 4, 1 / 3600), [1/3600, 2/3600, 5/3600, 10/3600, 15/3600, 30/3600, 1/60, 2/60, 5/60, 10/60, 15/60, 30/60, 1, 2, 5, 10]);
   const cosd = Math.max(0.05, Math.cos(g.dec[jm][im] * Math.PI / 180));
   const rstep = nice(dstep / cosd, [1/240, 2/240, 5/240, 10/240, 15/240, 30/240, 1/4, 2/4, 5/4, 10/4, 15/4, 30/4, 15, 30, 75]);
   cx.save(); cx.lineWidth = 1; cx.strokeStyle = "rgba(170,180,190,0.30)"; cx.fillStyle = "rgba(200,206,212,0.85)";
   cx.font = (11 * U).toFixed(1) + "px 'Aletheia Mono', 'Cascadia Mono', Consolas, monospace";
   const line = (pts, label, where) => {{ if (pts.length < 2) return; cx.beginPath();
     pts.forEach((p, k) => {{ const c = toCv(p[0], p[1]); k ? cx.lineTo(c[0], c[1]) : cx.moveTo(c[0], c[1]); }}); cx.stroke();
     const vis = pts.map((p) => toCv(p[0], p[1])).filter((c) => c[0] >= 0 && c[1] >= 0 && c[0] <= cv.width && c[1] <= cv.height);
     if (!vis.length) return;
     const sx = vis.map((p) => p[0]), sy = vis.map((p) => p[1]);      // Session 48: a line that runs across is labelled at the left, one that runs down at the top
     where = Math.max(...sx) - Math.min(...sx) > Math.max(...sy) - Math.min(...sy) ? "left" : "top";
     const c = where === "left" ? vis.reduce((a, b) => b[0] < a[0] ? b : a) : vis.reduce((a, b) => b[1] < a[1] ? b : a);
     const w = cx.measureText(label).width;
     const x = where === "left" ? Math.max(3, c[0] + 3) : Math.min(cv.width - w - 3, Math.max(3, c[0] - w / 2));
     const y = where === "left" ? Math.min(cv.height - 4 * U, Math.max(12 * U, c[1] - 3 * U)) : 13 * U;
     cx.fillStyle = "rgba(11,11,12,0.72)"; cx.fillRect(x - 2 * U, y - 10 * U, w + 4 * U, 13 * U); cx.fillStyle = "rgba(210,215,220,0.92)"; cx.fillText(label, x, y); }};
   for (let v = Math.ceil(dmin / dstep) * dstep; v <= dmax; v += dstep) {{ const pts = [];   // constant Dec
     for (let i = 0; i < nI; i++) for (let j = 0; j < nJ - 1; j++) {{ const a = g.dec[j][i], b = g.dec[j + 1][i];
       if ((a - v) * (b - v) <= 0 && a !== b) {{ pts.push([g.xs[i], g.ys[j] + (v - a) / (b - a) * (g.ys[j + 1] - g.ys[j])]); break; }} }}
     line(pts, dms(v).replace(/\\.\\d$/, "").replace(/:00$/, ""), "left"); }}
   for (let v = Math.ceil((ra0 + rmin) / rstep) * rstep - ra0; v <= rmax; v += rstep) {{ const pts = [];   // constant RA
     for (let j = 0; j < nJ; j++) for (let i = 0; i < nI - 1; i++) {{ const a = un(g.ra[j][i]), b = un(g.ra[j][i + 1]);
       if ((a - v) * (b - v) <= 0 && a !== b) {{ pts.push([g.xs[i] + (v - a) / (b - a) * (g.xs[i + 1] - g.xs[i]), g.ys[j]]); break; }} }}
     line(pts, hms(((v + ra0) % 360 + 360) % 360).replace(/\\.\\d\\d$/, "").replace(/:00$/, ""), "top"); }}
   // compass (N and E from the solution) and scale bar, bottom right
   const q0 = toImg(cv.width / 2, cv.height / 2), p0 = sky(q0[0], q0[1]), p1 = sky(q0[0] + 1, q0[1]), p2 = sky(q0[0], q0[1] + 1);
   const a = (un(p1[0]) - un(p0[0])) * cosd, b = (un(p2[0]) - un(p0[0])) * cosd, c = p1[1] - p0[1], d = p2[1] - p0[1], det = a * d - b * c;
   if (Math.abs(det) > 0) {{ const n = [-b / det, a / det], e = [d / det, -c / det];   // image vectors of +Dec and +RA
     const ox_ = cv.width - 46 * U, oy_ = cv.height - 60 * U, L = 26 * U;
     const arrow = (v, t) => {{ const m = Math.hypot(v[0], v[1]) || 1, ex = ox_ + v[0] / m * L, ey = oy_ + v[1] / m * L;
       cx.strokeStyle = cx.fillStyle = "rgba(226,162,59,0.95)"; cx.lineWidth = 1.4; cx.beginPath(); cx.moveTo(ox_, oy_); cx.lineTo(ex, ey); cx.stroke();
       cx.font = (11 * U).toFixed(1) + "px 'Segoe UI', system-ui, sans-serif"; cx.fillText(t, ex + v[0] / m * 8 * U - 3 * U, ey + v[1] / m * 8 * U + 4 * U); }};
     arrow(n, "N"); arrow(e, "E"); }}
   const fieldArc = g.W * g.scale / 60 / (s * g.W / cv.width);
   const lenArc = nice(fieldArc / 6, [0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60]), px = lenArc * 60 / g.scale * s;
   cx.strokeStyle = cx.fillStyle = "rgba(220,224,228,0.9)"; cx.lineWidth = 1.5; cx.beginPath();
   cx.moveTo(cv.width - 14 - px, cv.height - 14); cx.lineTo(cv.width - 14, cv.height - 14); cx.stroke();
   cx.font = (11 * U).toFixed(1) + "px 'Aletheia Mono', 'Cascadia Mono', Consolas, monospace"; const lab = lenArc >= 1 ? lenArc + "'" : Math.round(lenArc * 60) + '"';
   cx.fillText(lab, cv.width - 14 - cx.measureText(lab).width, cv.height - 14 - 5 * U);
   cx.restore(); }}
 const COLOURS = {{"PN": "#F2D27A", "possible PN": "#F2D27A", "H II region": "#E5484D", "SNR": "#C98BD9",
                   "possible SNR": "#C98BD9", "reflection nebula": "#8FB3C9", "your catalogue": "#8CC084",
                   "planetarynebulae.net": "#F7E3A8"}};
 const colour = (k) => COLOURS[k] || "#B0B0B0";
 function nearKnown(q) {{ if (!$("O").checked) return "";
   let best = null, bd = (10 / s) ** 2;
   g.known.forEach((o) => {{ const d = (o.x - q[0]) ** 2 + (o.y - q[1]) ** 2; if (d < bd) {{ bd = d; best = o; }} }});
   return best ? "   ·   " + best.name + " (" + best.kind + ")" : ""; }}
 function legend() {{ const n = {{}}; g.known.forEach((o) => n[o.kind] = (n[o.kind] || 0) + 1);
   const parts = Object.keys(n).map((k) => '<span style="color:' + colour(k) + '">' + k + " " + n[k] + "</span>");
   $("G").innerHTML = parts.length ? "catalogued here: " + parts.join(" · ") + ' <span style="color:#6E6E73">(anything glowing without a marker is not in these lists)</span>'
                                   : '<span style="color:#6E6E73">no catalogued nebulae in this image</span>'; }}
 function wsReadout(p, q) {{ const el = document.querySelector(".ws-readout"); if (!el) return;   // Session 33: status bar
   el.innerHTML = "α <b>" + hms(p[0]) + "</b>&nbsp;&nbsp; δ <b>" + dms(p[1]) + "</b>&nbsp;&nbsp; x, y <b>" + q[0].toFixed(0) + ", " + q[1].toFixed(0) + "</b>"; }}
 function readout(q) {{ const p = sky(q[0], q[1]); wsReadout(p, q);
   $("C").textContent = "RA " + hms(p[0]) + "   Dec " + dms(p[1]) + "   (" + p[0].toFixed(5) + ", " + p[1].toFixed(5) + ")   x " +
     q[0].toFixed(1) + " y " + q[1].toFixed(1) + "   zoom x" + (s * g.W / cv.width).toFixed(1) + nearKnown(q); }}
 function pos(ev) {{ const r = cv.getBoundingClientRect(); return [(ev.clientX - r.left) * cv.width / r.width, (ev.clientY - r.top) * cv.height / r.height]; }}
 cv.addEventListener("mousemove", (ev) => {{ const m = pos(ev);
   if (down && circleMode) {{ const q = toImg(m[0], m[1]); circ = down[3];
     setR(Math.hypot(q[0] - circ[0], q[1] - circ[1]) * g.scale / 60); down[2] += 10; }}
   else if (down) {{ ox -= (m[0] - down[0]) / s; oy -= (m[1] - down[1]) / s; down = [m[0], m[1], down[2] + Math.abs(m[0] - down[0]) + Math.abs(m[1] - down[1])]; }}
   mouse = m; readout(toImg(m[0], m[1])); draw(); }});
 cv.addEventListener("mouseleave", () => {{ mouse = null; down = null; draw(); }});
 cv.addEventListener("mousedown", (ev) => {{ const m = pos(ev); down = [m[0], m[1], 0, toImg(m[0], m[1])]; }});
 cv.addEventListener("mouseup", (ev) => {{ const moved = down ? down[2] : 0; down = null;
   if (circleMode) {{ if (moved <= 3) {{ const m = pos(ev); circ = toImg(m[0], m[1]); }}
     const p = sky(circ[0], circ[1]); $("K").textContent = "circle at " + hms(p[0]) + " " + dms(p[1]) + ", radius " + rArc.toFixed(2) + "': press Analyse circle"; draw(); return; }}
   if (moved > 3) return;
   const m = pos(ev); let q = toImg(m[0], m[1]); if ($("S").checked) q = snap(q[0], q[1]);
   pins.push(q); const p = sky(q[0], q[1]), txt = hms(p[0]) + " " + dms(p[1]);
   $("P").textContent = pins.map((t, n) => {{ const k = sky(t[0], t[1]); return "#" + (n + 1) + "  " + hms(k[0]) + " " + dms(k[1]); }}).join("\\n");
   try {{ aletheiaCall(g.cb, [p[0], p[1]]); $("K").textContent = "#" + pins.length + " " + txt + " is in the position box: press Analyse field"; }}
   catch (e) {{ $("K").textContent = "#" + pins.length + " " + txt + " (copy it into the position box)"; }}
   draw(); }});
 cv.addEventListener("wheel", (ev) => {{ ev.preventDefault();
   if (circleMode && circ && ev.shiftKey) {{ setR(rArc * (ev.deltaY < 0 ? 1.08 : 1 / 1.08)); draw(); return; }}
   const m = pos(ev), q = toImg(m[0], m[1]);
   const f = ev.deltaY < 0 ? 1.25 : 0.8, smin = Math.min(cv.width / g.W, cv.height / g.H);
   s = Math.min(Math.max(s * f, smin), 16); ox = q[0] + 0.5 - m[0] / s; oy = q[1] + 0.5 - m[1] / s;
   readout(toImg(m[0], m[1])); draw(); }}, {{passive: false}});
 $("F").onclick = fit; $("O").onchange = draw; $("R").onchange = draw; legend(); $("X").onclick = () => {{ pins = []; circ = null; $("P").textContent = ""; $("K").textContent = ""; draw(); }};
 $("Q").onclick = () => {{ circleMode = !circleMode; $("Q").classList.toggle("al-circle-on", circleMode);
   $("Q").style.background = circleMode ? "#E5484D" : ""; $("Q").style.color = circleMode ? "#fff" : ""; $("Q").textContent = circleMode ? "Circle: on" : "Circle";
   $("K").textContent = circleMode ? "Circle tool: click the nebula, or press and drag outwards to its edge; shift + wheel or the slider changes the size" : ""; }};
 $("Z").oninput = () => {{ setR(parseFloat($("Z").value)); draw(); }};
 $("A").onclick = () => {{ if (!circ) {{ $("K").textContent = "Place a circle first: press Circle, then click the nebula"; return; }}
   const p = sky(circ[0], circ[1]);
   try {{ aletheiaCall(g.cb2, [p[0], p[1], rArc]);
     $("K").textContent = "Analysing the circle at " + hms(p[0]) + " " + dms(p[1]) + " (radius " + rArc.toFixed(2) + "'): results appear below"; }}
   catch (e) {{ $("K").textContent = "Circle " + hms(p[0]) + " " + dms(p[1]) + ", diameter " + (2 * rArc).toFixed(2) + "' (type these into Search a position)"; }} }};
 setR(1.0);
 img.onload = fit;
 img.src = "data:image/jpeg;base64,{jpg}";
}})();
</script>""".format(uid=uid, w=cw, h=ch, jpg=_jpeg(sol), cfg=json.dumps(cfg), rmax=cfg["rmax"])


# ----------------------------------------------------------------------------- what is already known in the image
FIELD_TYPES = {"PN": "PN", "PN?": "possible PN", "HII": "H II region", "SNR": "SNR", "SNR?": "possible SNR",
               "RNe": "reflection nebula", "EmO": "emission object", "bub": "bubble"}


def _simbad_field(centre, radius_deg):
    from astroquery.simbad import Simbad
    types = ", ".join(f"'{t}'" for t in FIELD_TYPES)
    q = ("SELECT TOP 800 main_id, otype, ra, dec FROM basic WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', "
         f"{centre.ra.deg}, {centre.dec.deg}, {radius_deg})) = 1 AND otype IN ({types})")
    t = Simbad.query_tap(q)
    cols = {c.lower(): c for c in t.colnames}
    return [(" ".join(str(r[cols["main_id"]]).split()), str(r[cols["otype"]]).strip(), float(r[cols["ra"]]),
             float(r[cols["dec"]])) for r in t]


def library_field(centre, radius_deg):
    """Session 29: the catalogued nebulae of the image from the local sky library (same shape as _simbad_field)."""
    import aletheia_library as lib
    if not (lib.has("simbad_pn") and lib.has("simbad_field")):
        raise RuntimeError("SIMBAD did not answer and there is no sky library yet")
    return [(e["name"], e["otype"], e["ra"], e["dec"])
            for e in lib.cone(["simbad_pn", "simbad_field"], centre, radius_deg * 60.0)]


def known_in_field(sol, own=None, extra=None, querier=None):
    """Catalogued nebulae inside your image (SIMBAD), plus your own catalogue and the planetarynebulae.net copy.
    Returns dicts with name, kind and screen position (x right, y down) for the viewer."""
    c, r = sol["centre"], min(sol["radius"], 5.0)
    sol["known_from"] = "SIMBAD and the lists on this computer"     # Session 54: told in the discovery record
    if querier:
        rows = querier(c, r)
        sol["known_from"] = "the sky library on this computer (SIMBAD was slow)"
    else:
        try:
            rows = _simbad_field(c, r)
        except Exception:
            try:
                sol["known_from"] = "the sky library on this computer (SIMBAD did not answer)"
                rows = library_field(c, r)   # Session 29: SIMBAD failed; the local sky library answers (or raises)
            except Exception:                # Session 48: your own lists are on this computer: they are always marked
                rows, sol["known_partial"], sol["known_from"] = [], True, "only the own lists on this computer (SIMBAD did not answer)"
    items = [dict(name=n, kind=FIELD_TYPES.get(t, t), ra=ra, dec=dec) for n, t, ra, dec in rows]
    for o in own or []:
        try:
            items.append(dict(name=o.get("designation") or o["own_id"], kind="your catalogue",
                              ra=float(o["ra_deg"]), dec=float(o["dec_deg"])))
        except (KeyError, TypeError, ValueError):
            continue
    for e in extra or []:
        items.append(dict(name=e.get("label", e["name"]), kind="planetarynebulae.net", ra=e["coord"].ra.deg,
                          dec=e["coord"].dec.deg, radius=e.get("radius_arcmin"), plain=e["name"], category=e.get("category")))
    if not items:
        return []
    ra, dec = np.array([i["ra"] for i in items]), np.array([i["dec"] for i in items])
    near = SkyCoord(ra * u.deg, dec * u.deg).separation(c).deg <= r   # far-away points can fold into the image
    H, W_ = sol["disp"].shape
    out = []
    x, y = sol["to_pixel"](ra[near], dec[near])
    for it, xi, yi in zip([i for i, n in zip(items, near) if n], x, y):
        if np.isfinite(xi) and np.isfinite(yi) and -0.5 <= xi < W_ - 0.5 and -0.5 <= yi < H - 0.5:
            it["name"] = str(it["name"]).removeprefix("NAME ")          # SIMBAD's own marker, not part of the name
            out.append(dict(name=it["name"], kind=it["kind"], x=round(float(xi), 2), y=round(float(H - 1 - yi), 2),
                            ra=float(it["ra"]), dec=float(it["dec"]), radius=it.get("radius"),      # Session 48: for Run all
                            plain=it.get("plain") or it["name"], category=it.get("category")))
    return out


CHUNK_BYTES = 768 * 1024   # each piece sent to Python (about 1 MB once encoded)


def uploader_html(callback="aletheia.chunk", where="My Drive › Aletheia › uploads"):
    """Drop zone (Session 21b): drag images onto it or click to choose. Files go to Python in pieces through Colab's
    kernel channel (the ipywidgets Upload button proved unreliable in Colab, Session 17), with a smooth bar."""
    uid = abs(hash(("uploader", time.time()))) % 10 ** 8
    return """
<style>
 #D{uid} {{ display:flex; align-items:center; gap:16px; padding:18px 20px; margin:6px 0 10px; border-radius:0;
   border:1.5px dashed rgba(236,132,66,0.35); background:rgba(28,28,30,0.55); cursor:pointer;
   transition:border-color .2s ease, background .2s ease, transform .2s ease;
   font-family:'IBM Plex Sans Condensed',-apple-system,'Segoe UI',sans-serif; color:#E6E2D8; }}
 #D{uid}:hover, #D{uid}.over {{ border-color:#EC8442; background:rgba(236,132,66,0.12); transform:translateY(-1px); }}
 #D{uid} .ic {{ width:42px; height:42px; border-radius:0; display:flex; align-items:center; justify-content:center;
   background:linear-gradient(135deg, rgba(236,132,66,0.35), rgba(236,132,66,0.15)); flex:none; }}
 #D{uid} .t1 {{ font-size:14px; font-weight:600; }}
 #D{uid} .t1 span {{ color:#EC8442; }}
 #D{uid} .t2 {{ font-size:12px; color:#A3A8AE; margin-top:3px; }}
 #D{uid} .bar {{ height:4px; border-radius:0; background:rgba(255,255,255,0.08); margin-top:10px; overflow:hidden;
   width:320px; display:none; }}
 #D{uid} .fill {{ height:100%; width:0; border-radius:0; background:linear-gradient(90deg,#EC8442,#EC8442);
   box-shadow:0 0 10px rgba(236,132,66,0.6); transition:width .45s cubic-bezier(.22,.9,.24,1); }}
 #D{uid} .msg {{ font-size:12px; color:#CFCAC0; margin-top:6px; min-height:16px; }}
</style>
<div id="D{uid}" title="Drop images here, or click to choose">
 <div class="ic"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#E6E2D8" stroke-width="1.8"
   stroke-linecap="round" stroke-linejoin="round"><path d="M12 16V4"/><path d="M7 9l5-5 5 5"/>
   <path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/></svg></div>
 <div>
  <div class="t1">Drop your images here <span>or click to choose</span></div>
  <div class="t2">FITS, JPG, PNG, TIFF · any size · saved to {where}</div>
  <div class="bar"><div class="fill"></div></div>
  <div class="msg" id="T{uid}"></div>
 </div>
 <input id="I{uid}" type="file" multiple accept="{accept}" style="display:none">
</div>
<script>
(function() {{
 const zone = document.getElementById("D{uid}"), inp = document.getElementById("I{uid}"),
       out = document.getElementById("T{uid}"), bar = zone.querySelector(".bar"), fill = zone.querySelector(".fill");
 const aletheiaCall = (name, args) => {{   // Colab, or the web edition's bridge (Session 22)
   if (window.google && google.colab && google.colab.kernel) return google.colab.kernel.invokeFunction(name, args, {{}});
   if (window.aletheiaBridge) return window.aletheiaBridge(name, args);
   throw new Error("not connected to Aletheia"); }};
 const CH = {chunk}, OK = {accept_js};
 let busy = false;
 function b64(buf) {{ const u = new Uint8Array(buf); let s = "";
   for (let k = 0; k < u.length; k += 32768) s += String.fromCharCode.apply(null, u.subarray(k, k + 32768));
   return btoa(s); }}
 async function send(files) {{
   if (busy || !files.length) return; busy = true; bar.style.display = "block"; out.style.color = "#CFCAC0";
   for (const f of files) {{
     const ext = "." + f.name.split(".").pop().toLowerCase();
     if (!OK.includes(ext)) {{ out.textContent = f.name + ": not an image type Aletheia reads"; out.style.color = "#EC8442"; continue; }}
     const n = Math.max(1, Math.ceil(f.size / CH));
     try {{
       for (let i = 0; i < n; i++) {{
         const piece = await f.slice(i * CH, (i + 1) * CH).arrayBuffer();
         await aletheiaCall("{cb}", [f.name, i, n, b64(piece)]);
         const pc = Math.round(100 * (i + 1) / n);
         fill.style.width = pc + "%";
         out.textContent = "Sending " + f.name + " · " + pc + "% of " + (f.size / 1e6).toFixed(1) + " MB";
       }}
       out.textContent = "Saved " + f.name + " · type a rough position below, then press Plate solve";
     }} catch (e) {{ out.textContent = "Could not send " + f.name + ": " + e; out.style.color = "#EC8442"; break; }}
   }}
   busy = false; inp.value = ""; setTimeout(() => {{ bar.style.display = "none"; fill.style.width = "0"; }}, 1200);
 }}
 zone.addEventListener("click", () => {{ if (!busy) inp.click(); }});
 inp.addEventListener("change", () => send(Array.from(inp.files)));
 ["dragenter", "dragover"].forEach((t) => zone.addEventListener(t, (e) => {{ e.preventDefault(); zone.classList.add("over"); }}));
 ["dragleave", "drop"].forEach((t) => zone.addEventListener(t, (e) => {{ e.preventDefault(); zone.classList.remove("over"); }}));
 zone.addEventListener("drop", (e) => send(Array.from(e.dataTransfer.files)));
}})();
</script>""".format(uid=uid, accept=",".join(IMAGE_TYPES), accept_js=json.dumps(list(IMAGE_TYPES)), chunk=CHUNK_BYTES,
                    cb=callback, where=where)
