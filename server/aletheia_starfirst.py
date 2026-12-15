"""
aletheia_starfirst: the star-first search (Session 42)

Normal hunting starts from a smudge and then looks for its star. This runs the other way round, for old, large,
faint planetary nebula candidates that eyes miss in survey images:

  Step 1  PROFILE   Learn what known PN central stars look like: Gaia colour, absolute magnitude, distance,
                    proper motion, GALEX FUV and NUV, temperature (Weidmann 2020), nebula size (your HASH copy)
                    and galactic latitude. -> results/starfirst/profile/ (table, numbers, plots)
  Step 2  STARS     Find hot stars that match that profile, in the band 2 to 20 deg either side of the galactic
                    plane (or any area you give), not already linked to a known PN. From each star's distance,
                    predict how large an old shell would look. -> candidates.csv
  Step 3  SHELLS    Around each star: survey g minus r ([O III] 5007 sits in g, H-alpha in r), and H-alpha minus r
                    where IPHAS, VPHAS+ or SHS cover it. Stars masked, smoothed, then rings and arcs measured at
                    many radii, in 8 sectors (which side is brighter, compared with the star's motion).
  Step 4  TEST      The same shell search on known PN central stars and on control positions without a PN:
                    how often the real shell is found, how often a false one appears. Sets the threshold.
  Step 5  QUEUE     The ranked list for deep imaging: star, shell, both survey views, distance, temperature,
                    visibility from India, best month, suggested [O III] time, and every flag.
                    -> results/starfirst/queue/index.html (copied to Reports/Star-first)

Extras in every entry: motion direction (bow-shaped shells are brighter on the leading side), binary or variable
hints (Gaia RUWE, variability flag), infrared and H II checks (look-alike catalogues).

Everything here is a ranking for your own eyes. A flagged shell is a candidate to image, never a discovery.
Runs on the PC (needs VizieR, CDS XMatch and hips2fits). Every step is resumable and writes its results as it
goes.
"""
import csv
import datetime as dt
import json
import math
import time
from pathlib import Path

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord

CW21 = "J/A+A/656/A110"            # Chornay & Walton 2021, Gaia EDR3 central stars of PNe
WEIDMANN = "J/A+A/640/A10/catalog"  # Weidmann et al. 2020, CSPN catalogue (temperatures, types)
GAIA = "I/355/gaiadr3"
GF21 = "J/MNRAS/508/3877/maincat"   # Gentile Fusillo et al. 2021, Gaia EDR3 white dwarf candidates
GUV = "II/335/galex_ais"            # Bianchi et al. 2017 GUVcat

LUCKNOW_LAT = 26.85
BAND_B = (2.0, 20.0)                # |b| range of the main search
TILE_DEG = 5.0
PRED_SIZE_ARCMIN = (3.0, 40.0)      # shells we look for
TEFF_MIN = 25000.0                  # Session 42b: hot enough to light a nebula (you can lower it, e.g. 18000)
SHELL_SURVEYS = {                   # g-like and r-like pairs: g minus r is an [O III] stand-in
    "Pan-STARRS": ("CDS/P/PanSTARRS/DR1/g", "CDS/P/PanSTARRS/DR1/r", "Pan-STARRS1"),
    "DECaPS": ("CDS/P/DECaPS/DR2/g", "CDS/P/DECaPS/DR2/r", "DECaPS2"),
    "DSS2": ("CDS/P/DSS2/blue", "CDS/P/DSS2/red", "DSS2 (STScI)"),
}
HA_SURVEYS = {
    "IPHAS": ("CDS/P/IPHAS/DR2/halpha", "CDS/P/IPHAS/DR2/r", "IPHAS"),
    "VPHAS+": ("CDS/P/VPHASplus/DR4/Halpha", "CDS/P/VPHASplus/DR4/r", "VPHAS+"),
    "SHS": ("CDS/P/SHS/Halpha", "CDS/P/SHS/SR", "SuperCOSMOS H-alpha Survey"),
}


# ----------------------------------------------------------------- folders and small helpers
def folder(base, *parts):
    d = Path(base) / "results" / "starfirst"
    for p in parts:
        d = d / p
    d.mkdir(parents=True, exist_ok=True)
    return d


def _f(v):
    if np.ma.is_masked(v):
        return None
    try:
        x = float(v)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _col(table, *names, contains=None):
    for n in names:
        if n in table.colnames:
            return n
    low = {c.lower(): c for c in table.colnames}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    if contains:
        for c in table.colnames:
            if contains.lower() in c.lower():
                return c
    return None


def _save_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def _load_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return default


def _write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys and not isinstance(r[k], (dict, list)):
                keys.append(k)
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys or ["empty"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def copy_to_reports(base, reports_dir):
    """Mirrors results/starfirst into Reports/Star-first, so it can be opened (and read) from Windows."""
    if not reports_dir:
        return None
    import shutil
    dest = Path(reports_dir) / "Star-first"
    try:
        shutil.copytree(folder(base), dest, dirs_exist_ok=True)
        return dest
    except Exception:
        return None


class Net:
    """Everything that goes to the internet, in one place (so tests can replace it)."""

    def catalogue(self, cat):
        from astroquery.vizier import Vizier
        v = Vizier(columns=["**", "_RAJ2000", "_DEJ2000"], row_limit=-1)
        v.TIMEOUT = 600
        return v.get_catalogs(cat)

    def box(self, cat, coord, width_deg, height_deg, filters=None, columns=("**",)):
        from astroquery.vizier import Vizier
        v = Vizier(columns=list(columns) + ["_RAJ2000", "_DEJ2000"], row_limit=-1, column_filters=filters or {})
        v.TIMEOUT = 600
        res = v.query_region(coord, width=width_deg * u.deg, height=height_deg * u.deg, catalog=cat)
        return res[0] if len(res) else None

    def xmatch(self, table, cat, radius_arcsec):
        from astroquery.xmatch import XMatch
        XMatch.TIMEOUT = 600
        return XMatch.query(cat1=table, cat2=f"vizier:{cat}", max_distance=radius_arcsec * u.arcsec,
                            colRA1="ra", colDec1="dec")

    def image(self, hips_id, coord, fov_arcmin, pixels):
        import aletheia_panels as pn
        hdul = pn._fetch(hips_id, coord, fov_arcmin, pixels, "fits")
        d = np.asarray(hdul[0].data, dtype=float)
        return d


def _nearest_per_row(xm, key="row"):
    """CDS XMatch returns every pair: keep the nearest match for each input row."""
    best = {}
    if xm is None or not len(xm):
        return best
    dcol = _col(xm, "angDist")
    for r in xm:
        k = int(r[key])
        d = _f(r[dcol]) if dcol else 0.0
        if k not in best or (d is not None and d < best[k][0]):
            best[k] = (d if d is not None else 0.0, r)
    return {k: v[1] for k, v in best.items()}


def _gaia_fields(r, t):
    """The Gaia DR3 numbers we use, from a VizieR or XMatch row."""
    g = _f(r[_col(t, "Gmag", "phot_g_mean_mag")]) if _col(t, "Gmag", "phot_g_mean_mag") else None
    bp_rp = _f(r[_col(t, "BP-RP", "bp_rp")]) if _col(t, "BP-RP", "bp_rp") else None
    if bp_rp is None and _col(t, "BPmag") and _col(t, "RPmag"):
        b, rr = _f(r[_col(t, "BPmag")]), _f(r[_col(t, "RPmag")])
        bp_rp = b - rr if b is not None and rr is not None else None
    plx = _f(r[_col(t, "Plx", "parallax")]) if _col(t, "Plx", "parallax") else None
    e_plx = _f(r[_col(t, "e_Plx", "parallax_error")]) if _col(t, "e_Plx", "parallax_error") else None
    pmra = _f(r[_col(t, "pmRA", "pmra")]) if _col(t, "pmRA", "pmra") else None
    pmde = _f(r[_col(t, "pmDE", "pmdec")]) if _col(t, "pmDE", "pmdec") else None
    ruwe = _f(r[_col(t, "RUWE", "ruwe")]) if _col(t, "RUWE", "ruwe") else None
    vc = _col(t, "VarFlag", "phot_variable_flag")
    var = str(r[vc]).strip() if vc and not np.ma.is_masked(r[vc]) else ""
    sid = _col(t, "Source", "source_id", "DR3Name")
    return dict(G=g, bp_rp=bp_rp, plx=plx, e_plx=e_plx, pmra=pmra, pmde=pmde, ruwe=ruwe, var=var,
                source=str(r[sid]) if sid else "")


def derived(s):
    """Distance, absolute magnitude, UV colours and motion angle from the raw numbers (in place)."""
    plx, e = s.get("plx"), s.get("e_plx")
    s["dist_pc"] = 1000.0 / plx if plx and e and plx > 3 * e and plx > 0 else None
    s["absG"] = s["G"] + 5 * math.log10(plx / 100.0) if s.get("G") is not None and s["dist_pc"] else None
    fuv, nuv = s.get("fuv"), s.get("nuv")
    s["fuv_nuv"] = fuv - nuv if fuv is not None and nuv is not None else None
    s["nuv_g"] = nuv - s["G"] if nuv is not None and s.get("G") is not None else None
    if s.get("pmra") is not None and s.get("pmde") is not None:
        s["pm"] = math.hypot(s["pmra"], s["pmde"])
        s["pm_pa"] = math.degrees(math.atan2(s["pmra"], s["pmde"])) % 360.0   # east of north
    else:
        s["pm"] = s["pm_pa"] = None
    c = SkyCoord(s["ra"] * u.deg, s["dec"] * u.deg)
    s["l"], s["b"] = float(c.galactic.l.deg), float(c.galactic.b.deg)
    return s


def add_gaia_uv(stars, net, progress=None):
    """Gaia DR3 (1.5") and GALEX GUVcat (3") for a list of stars, two XMatch requests in all."""
    from astropy.table import Table
    if not stars:
        return stars
    t = Table(dict(row=np.arange(len(stars)), ra=[s["ra"] for s in stars], dec=[s["dec"] for s in stars]))
    if any(s.get("G") is None for s in stars):
        (progress or print)(f"Gaia DR3 for {len(stars)} stars...")
        xm = net.xmatch(t, GAIA, 1.5)
        for k, r in _nearest_per_row(xm).items():
            got = _gaia_fields(r, xm)
            for key, v in got.items():
                if stars[k].get(key) in (None, "") and v not in (None, ""):
                    stars[k][key] = v
    (progress or print)(f"GALEX ultraviolet for {len(stars)} stars...")
    try:
        xm = net.xmatch(t, GUV, 3.0)
        fc, nc = _col(xm, "FUVmag", "fuv_mag"), _col(xm, "NUVmag", "nuv_mag")
        for k, r in _nearest_per_row(xm).items():
            stars[k]["fuv"] = _f(r[fc]) if fc else None
            stars[k]["nuv"] = _f(r[nc]) if nc else None
    except Exception as exc:
        (progress or print)(f"GALEX not reached ({type(exc).__name__}); ultraviolet left empty")
    for s in stars:
        derived(s)
    return stars


# ----------------------------------------------------------------- step 1: the profile
def _hash_sizes():
    """(SkyCoord array, size arcmin, name) of PNe with sizes, from your HASH copy (and PN.net)."""
    import aletheia_crossmatch as xm
    rows = [(e["coord"], (e.get("radius_arcmin") or 0) * 2, e["name"]) for e in xm.EXTRA if e.get("radius_arcmin")]
    if not rows:
        return None, [], []
    return SkyCoord([r[0] for r in rows]), [r[1] for r in rows], [r[2] for r in rows]


def build_profile(base, net=None, progress=print):
    """Step 1. Known central stars and their numbers. Returns the profile (also saved)."""
    net = net or Net()
    out = folder(base, "profile")
    progress("Step 1: reading the Chornay & Walton 2021 central-star list...")
    tl = net.catalogue(CW21)
    t = max((tl[k] for k in tl.keys()), key=len)
    nm = _col(t, "PNG", "Name", "PN", contains="name")
    stars = []
    for r in t:
        ra, de = _f(r["_RAJ2000"]), _f(r["_DEJ2000"])
        if ra is None or de is None:
            continue
        s = dict(name=str(r[nm]).strip() if nm else "", ra=ra, dec=de)
        s.update({k: v for k, v in _gaia_fields(r, t).items() if v not in (None, "")})
        rel = _col(t, "Rel", "Reliability", "Flag", contains="rel")
        s["reliability"] = str(r[rel]).strip() if rel else ""
        stars.append(s)
    (out / "columns.txt").write_text("Chornay & Walton 2021 columns: " + ", ".join(t.colnames), encoding="utf-8")
    progress(f"Step 1: {len(stars)} central stars; adding Gaia DR3 and GALEX...")
    add_gaia_uv(stars, net, progress)
    # temperatures from Weidmann 2020
    try:
        progress("Step 1: temperatures from Weidmann et al. 2020...")
        wl = net.catalogue(WEIDMANN)
        w = max((wl[k] for k in wl.keys()), key=len)
        tc = _col(w, "Teff", "logTeff", contains="teff")
        if tc:
            wc = SkyCoord(np.array([_f(x) or np.nan for x in w["_RAJ2000"]]) * u.deg,
                          np.array([_f(x) or np.nan for x in w["_DEJ2000"]]) * u.deg)
            sc = SkyCoord([s["ra"] for s in stars] * u.deg, [s["dec"] for s in stars] * u.deg)
            idx, sep, _ = sc.match_to_catalog_sky(wc)
            for s, i, d in zip(stars, idx, sep.arcsec):
                if d < 5:
                    v = _f(w[tc][i])
                    if v is not None:
                        s["teff"] = 10 ** v if v < 10 else (v * 1000 if v < 1000 else v)
    except Exception as exc:
        progress(f"Weidmann temperatures not reached ({type(exc).__name__})")
    # nebula sizes from your HASH copy (and PN.net)
    hc, hs, hn = _hash_sizes()
    if hc is not None and stars:
        sc = SkyCoord([s["ra"] for s in stars] * u.deg, [s["dec"] for s in stars] * u.deg)
        idx, sep, _ = sc.match_to_catalog_sky(hc)
        for s, i, d in zip(stars, idx, sep.arcmin):
            if d < max(0.5, 0.5 * hs[i]):
                s["pn_size_arcmin"] = hs[i]
                s["pn_name"] = hn[i]
                if s.get("dist_pc"):
                    s["pn_size_pc"] = math.radians(hs[i] / 60.0) * s["dist_pc"]
    _write_csv(out / "central_stars.csv", stars)
    prof = summarise(stars)
    _save_json(out / "profile.json", prof)
    try:
        profile_plots(stars, out / "profile.png")
    except Exception as exc:
        progress(f"plots not made ({type(exc).__name__}: {exc})")
    (out / "profile.txt").write_text("\n".join(profile_lines(prof)), encoding="utf-8")
    progress(f"Step 1 done: {len(stars)} central stars studied. " + profile_lines(prof)[1])
    return prof


def _pct(vals, ps=(5, 16, 50, 84, 95)):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], float)
    if v.size < 5:
        return None
    return {f"p{p}": round(float(np.percentile(v, p)), 3) for p in ps} | {"n": int(v.size)}


def summarise(stars):
    """The numbers that describe a PN central star, as percentiles over the known ones."""
    good = [s for s in stars if s.get("bp_rp") is not None]
    prof = dict(made=dt.datetime.now().isoformat(timespec="seconds"), n_stars=len(stars),
                bp_rp=_pct([s["bp_rp"] for s in good]),
                absG=_pct([s.get("absG") for s in stars]),
                dist_pc=_pct([s.get("dist_pc") for s in stars]),
                fuv_nuv=_pct([s.get("fuv_nuv") for s in stars]),
                nuv_g=_pct([s.get("nuv_g") for s in stars]),
                teff=_pct([s.get("teff") for s in stars]),
                pn_size_arcmin=_pct([s.get("pn_size_arcmin") for s in stars]),
                pn_size_pc=_pct([s.get("pn_size_pc") for s in stars]),
                abs_b=_pct([abs(s["b"]) for s in stars]),
                pm=_pct([s.get("pm") for s in stars]))
    uv = [s["fuv_nuv"] for s in stars if s.get("fuv_nuv") is not None]
    prof["share_fuv_nuv_below_m03"] = round(float(np.mean(np.array(uv) < -0.3)), 3) if uv else None
    bb = [abs(s["b"]) for s in stars]
    prof["share_within_b20"] = round(float(np.mean(np.array(bb) <= 20)), 3) if bb else None
    prof["share_within_b2_20"] = round(float(np.mean((np.array(bb) >= 2) & (np.array(bb) <= 20))), 3) if bb else None
    big = [s for s in stars if (s.get("pn_size_arcmin") or 0) >= 5]
    prof["large_pne"] = dict(n=len(big), bp_rp=_pct([s.get("bp_rp") for s in big]),
                             absG=_pct([s.get("absG") for s in big]),
                             fuv_nuv=_pct([s.get("fuv_nuv") for s in big]),
                             size_pc=_pct([s.get("pn_size_pc") for s in big]),
                             dist_pc=_pct([s.get("dist_pc") for s in big]))
    return prof


def profile_lines(p):
    def rng(k, unit="", src=None):
        v = (src or p).get(k)
        return f"{v['p16']}{unit} to {v['p84']}{unit} (middle {v['p50']}{unit}, {v['n']} stars)" if v else "not enough data"
    L = ["PN central star profile (Aletheia step 1)",
         f"{p['n_stars']} known central stars studied; Gaia BP-RP {rng('bp_rp')}",
         f"Absolute G magnitude: {rng('absG')}",
         f"Distance: {rng('dist_pc', ' pc')}",
         f"GALEX FUV-NUV: {rng('fuv_nuv')}; share bluer than -0.3: {p.get('share_fuv_nuv_below_m03')}",
         f"Temperature: {rng('teff', ' K')}",
         f"Nebula size: {rng('pn_size_arcmin', chr(39))}; physical size {rng('pn_size_pc', ' pc')}",
         f"Galactic latitude |b|: {rng('abs_b', ' deg')}; share within |b| 2 to 20 deg: {p.get('share_within_b2_20')}",
         f"Large PNe (5' and more): {p['large_pne']['n']} stars, BP-RP "
         f"{rng('bp_rp', '', p['large_pne'])}, absolute G {rng('absG', '', p['large_pne'])}, "
         f"physical size {rng('size_pc', ' pc', p['large_pne'])}"]
    return L


def profile_plots(stars, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(11, 9))
    a = ax[0, 0]
    pts = [(s["bp_rp"], s["absG"], s.get("pn_size_arcmin")) for s in stars if s.get("absG") is not None
           and s.get("bp_rp") is not None]
    if pts:
        x, y, z = zip(*pts)
        big = [bool(v and v >= 5) for v in z]
        a.scatter([xi for xi, b in zip(x, big) if not b], [yi for yi, b in zip(y, big) if not b], s=6, c="#8a8f98",
                  label="central stars")
        a.scatter([xi for xi, b in zip(x, big) if b], [yi for yi, b in zip(y, big) if b], s=14, c="#e2a23b",
                  label="nebula 5' or larger")
        a.invert_yaxis()
        a.set_xlabel("Gaia BP-RP")
        a.set_ylabel("absolute G")
        a.legend(fontsize=8)
    a.set_title("Colour and brightness")
    a = ax[0, 1]
    v = [s["fuv_nuv"] for s in stars if s.get("fuv_nuv") is not None]
    if v:
        a.hist(v, bins=30, color="#5b8fd1")
        a.axvline(-0.3, color="#e2a23b", ls="--")
    a.set_xlabel("GALEX FUV-NUV (bluer is hotter)")
    a.set_title("Ultraviolet colour")
    a = ax[1, 0]
    pts = [(s["dist_pc"], s["pn_size_arcmin"]) for s in stars if s.get("dist_pc") and s.get("pn_size_arcmin")]
    if pts:
        d, sz = zip(*pts)
        a.scatter(d, sz, s=8, c="#5bb38f")
        a.set_xscale("log")
        a.set_yscale("log")
        for pc in (0.5, 1, 2, 4):
            dd = np.logspace(1.5, 4.3, 50)
            a.plot(dd, np.degrees(pc / dd) * 60, lw=0.8, ls=":", c="#999")
            a.text(dd[8], np.degrees(pc / dd[8]) * 60, f"{pc} pc", fontsize=7, color="#777")
    a.set_xlabel("distance (pc)")
    a.set_ylabel("nebula size (arcmin)")
    a.set_title("Size against distance")
    a = ax[1, 1]
    b = [s["b"] for s in stars]
    if b:
        a.hist(b, bins=np.arange(-90, 91, 5), color="#b56bd1")
        for x in (-20, -2, 2, 20):
            a.axvline(x, color="#e2a23b", ls="--", lw=0.8)
    a.set_xlabel("galactic latitude b (deg)")
    a.set_title("Where they are")
    fig.suptitle("Aletheia step 1: what known PN central stars look like", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def load_profile(base):
    return _load_json(folder(base, "profile") / "profile.json", None)


# ----------------------------------------------------------------- step 2: hot stars that fit
def tiles_band(l_from=0.0, l_to=360.0, b_range=BAND_B, size=TILE_DEG):
    """Tile centres (l, b) covering l_from..l_to and both sides of the plane between |b| b_range.
    Session 42b: longitude steps widen with latitude (equal-area tiles), and tiles nearest the plane come first."""
    out = []
    span = (l_to - l_from) % 360.0 or 360.0
    lo, hi = b_range
    for sign in (1, -1):
        b = lo + size / 2
        while b - size / 2 < hi - 1e-9:
            if sign < 0 and lo == 0 and b - size / 2 < 0:   # the plane row only once
                pass
            step = size / max(0.1, math.cos(math.radians(min(abs(b), 87.5))))
            n = max(1, int(math.ceil(span / step)))
            for i in range(n):
                l = (l_from + (i + 0.5) * span / n) % 360.0
                out.append((round(l, 3), round(sign * min(b, 90 - size / 2), 3)))
            b += size
    out = list(dict.fromkeys(out))
    out.sort(key=lambda t: abs(t[1]))
    return out


def tiles_sky(size=TILE_DEG):
    """The whole sky, north and south, nearest the galactic plane first."""
    return tiles_band(0.0, 360.0, (0.0, 90.0), size)


def tiles_area(coord, radius_deg, size=TILE_DEG):
    """Tile centres (l, b) covering a circle around coord."""
    g = coord.galactic
    n = max(1, int(math.ceil(2 * radius_deg / size)))
    out = []
    for i in range(n):
        for j in range(n):
            dl = (i - (n - 1) / 2) * size / max(0.2, math.cos(math.radians(g.b.deg)))
            db = (j - (n - 1) / 2) * size
            b = g.b.deg + db
            if abs(b) <= 90:
                c = SkyCoord(l=(g.l.deg + dl) * u.deg, b=b * u.deg, frame="galactic")
                if c.separation(g).deg <= radius_deg + size * 0.75:
                    out.append((round((g.l.deg + dl) % 360, 3), round(b, 3)))
    return out


def predicted_size(dist_pc, prof):
    """How big an old shell (the physical size of known large PNe) would look at this distance (arcmin)."""
    if not dist_pc:
        return None, None, None
    ps = (prof or {}).get("large_pne", {}).get("size_pc") or (prof or {}).get("pn_size_pc") or \
        {"p16": 0.5, "p50": 1.2, "p84": 2.5}
    f = lambda pc: math.degrees(pc / dist_pc) * 60.0
    return f(ps["p16"]), f(ps["p50"]), f(ps["p84"])


def star_score(s, prof):
    """0 to 1: how much this star looks like a known PN central star (colour, ultraviolet, brightness)."""
    p = prof or {}
    parts, why = [], []
    br = p.get("bp_rp") or {"p5": -0.6, "p50": -0.35, "p95": 0.4}
    if s.get("bp_rp") is not None:
        x = s["bp_rp"]
        parts.append(1.0 if x <= br["p50"] else max(0.0, 1 - (x - br["p50"]) / max(0.05, br["p95"] - br["p50"])))
        if x < -0.2:
            why.append(f"very blue (BP-RP {x:+.2f})")
    fn = s.get("fuv_nuv")
    if fn is not None:
        parts.append(float(np.clip((0.3 - fn) / 0.8, 0, 1)) * 1.5)
        if fn < -0.3:
            why.append(f"hot in GALEX (FUV-NUV {fn:+.2f})")
    elif s.get("nuv_g") is not None:
        parts.append(float(np.clip((0.5 - s["nuv_g"]) / 2.0, 0, 1)))
    ag = p.get("absG") or {"p5": 0.0, "p95": 9.0}
    if s.get("absG") is not None:
        inside = ag["p5"] - 0.5 <= s["absG"] <= ag["p95"] + 0.5
        parts.append(1.0 if inside else 0.2)
        if not inside:
            why.append(f"absolute G {s['absG']:.1f} outside the usual range")
    if (s.get("pwd") or 0) > 0.75:
        why.append(f"white dwarf probability {s['pwd']:.2f}")
    sc = float(np.clip(sum(parts) / max(1.0, len(parts) + 0.5 * (fn is not None)), 0, 1)) if parts else 0.0
    return round(sc, 3), why


def _known_near(coord, radius_arcmin):
    """Known PNe and candidates within radius (your HASH copy, PN.net, the local sky library)."""
    import aletheia_crossmatch as xm
    hits = []
    for e in xm.EXTRA:
        sep = coord.separation(e["coord"]).arcmin
        if sep <= radius_arcmin + (e.get("radius_arcmin") or 0):
            hits.append(f"{e['name']} ({e['source'].split(' ')[0]}, {sep:.1f}')")
    try:
        import aletheia_library as lib
        if lib.has("known"):
            for row in lib.cone(["known", "simbad_pn"], coord, radius_arcmin):
                hits.append(f"{row.get('name')} ({row.get('label', 'catalogue')})")
    except Exception:
        pass
    return hits


def teff_estimate(s):
    """(K, where from): the catalogue fit when there is one, else a lower limit from GALEX or Gaia colour."""
    if s.get("teff"):
        return s["teff"], s.get("teff_from", "catalogue")
    fn = s.get("fuv_nuv")
    if fn is not None and fn < -0.1:
        return (60000.0 if fn < -0.4 else 35000.0 if fn < -0.25 else 25000.0), "GALEX FUV-NUV (rough, lower limit)"
    try:
        import aletheia_starcard as stc
        t, _ = stc.teff_from_colour(s.get("bp_rp"))
        return t, "Gaia colour (lower limit; dust makes stars look cooler)"
    except Exception:
        return None, ""


def _known_cspn(base):
    """Positions of every known central star (step 1 list), so they are never offered as new."""
    p = folder(base, "profile") / "central_stars.csv"
    if not p.exists():
        return None
    with p.open(encoding="utf-8") as fh:
        rows = [(float(r["ra"]), float(r["dec"])) for r in csv.DictReader(fh) if r.get("ra")]
    return SkyCoord([r[0] for r in rows] * u.deg, [r[1] for r in rows] * u.deg) if rows else None


def _known_nebula(coord, radius_arcmin):
    """Any catalogued nebula of any kind around the star (H II, SNR, reflection, bubbles, emission objects),
    from the local sky library, offline. The star must not belong to a known nebula."""
    hits = []
    try:
        import aletheia_library as lib
        groups = [g for g in ("imposters", "simbad_field") if lib.has(g)]
        if groups:
            for row in lib.cone(groups, coord, radius_arcmin):
                rad = row.get("radius_arcmin") or 0
                if (row.get("sep_arcmin") or 0) <= radius_arcmin + rad:
                    hits.append(f"{row.get('name')} ({row.get('label') or row.get('otype')})")
    except Exception:
        pass
    return hits


def find_stars_tile(l, b, net, prof, size=TILE_DEG, progress=print, teff_min=TEFF_MIN, cspn=None):
    """Hot-star candidates in one tile: Gentile Fusillo white dwarfs plus very blue Gaia stars, with GALEX."""
    c = SkyCoord(l=l * u.deg, b=b * u.deg, frame="galactic").icrs
    w = size / max(0.15, math.cos(math.radians(c.dec.deg)))
    stars, seen = [], []
    try:
        t = net.box(GF21, c, min(w, 30), size, filters={"Pwd": ">0.5"})
        if t is not None:
            pw = _col(t, "Pwd", "PWD")
            th = _col(t, "TeffH", "Teff_H", contains="teffh")
            for r in t:
                s = dict(ra=_f(r["_RAJ2000"]), dec=_f(r["_DEJ2000"]), origin="white dwarf list (GF21)")
                if s["ra"] is None:
                    continue
                s.update({k: v for k, v in _gaia_fields(r, t).items() if v not in (None, "")})
                s["pwd"] = _f(r[pw]) if pw else None
                if th and _f(r[th]):
                    s["teff"], s["teff_from"] = _f(r[th]), "GF21 fit (hydrogen atmosphere)"
                stars.append(s)
    except Exception as exc:
        progress(f"tile l={l} b={b}: white dwarf list not reached ({type(exc).__name__})")
    try:
        t = net.box(GAIA, c, min(w, 30), size, filters={"BP-RP": "<0.05", "Plx": ">0.3", "Gmag": "<20"},
                    columns=("Source", "Gmag", "BP-RP", "Plx", "e_Plx", "pmRA", "pmDE", "RUWE", "VarFlag"))
        if t is not None:
            for r in t:
                s = dict(ra=_f(r["_RAJ2000"]), dec=_f(r["_DEJ2000"]), origin="very blue Gaia star")
                if s["ra"] is None:
                    continue
                s.update({k: v for k, v in _gaia_fields(r, t).items() if v not in (None, "")})
                stars.append(s)
    except Exception as exc:
        progress(f"tile l={l} b={b}: Gaia not reached ({type(exc).__name__})")
    # one entry per star
    out = []
    for s in stars:
        sc = (s["ra"], s["dec"])
        if any(abs(sc[0] - o[0]) * math.cos(math.radians(sc[1])) < 1.5 / 3600 and abs(sc[1] - o[1]) < 1.5 / 3600
               for o in seen):
            continue
        seen.append(sc)
        out.append(s)
    if out:
        add_gaia_uv(out, net, progress=lambda m: None)
    keep = []
    lp = (prof or {}).get("large_pne", {}).get("dist_pc") or (prof or {}).get("dist_pc") or {"p5": 150, "p95": 3000}
    d_lo, d_hi = 0.5 * lp.get("p5", 150), 1.5 * lp.get("p95", 3000)
    for s in out:
        derived(s)
        # Session 42b: hot enough, at a PN-like distance, and not already a known central star
        t, src = teff_estimate(s)
        s["teff_est"], s["teff_from"] = (round(t) if t else None), src
        if t is None or t < teff_min:
            continue
        if not s.get("dist_pc") or not (d_lo <= s["dist_pc"] <= d_hi):
            continue
        if cspn is not None:
            sep = SkyCoord(s["ra"] * u.deg, s["dec"] * u.deg).separation(cspn).arcsec
            if np.nanmin(sep) < 5:
                continue
        lo, mid, hi = predicted_size(s.get("dist_pc"), prof)
        s["pred_size_arcmin"] = round(mid, 2) if mid else None
        s["pred_range_arcmin"] = (round(lo, 1), round(hi, 1)) if mid else None
        if mid is None or not (PRED_SIZE_ARCMIN[0] <= mid <= PRED_SIZE_ARCMIN[1] * 1.5):
            continue
        sc, why = star_score(s, prof)
        if sc < 0.35:
            continue
        coord = SkyCoord(s["ra"] * u.deg, s["dec"] * u.deg)
        known = _known_near(coord, max(2.0, 0.6 * mid))
        if known:
            continue                                   # already tied to a known PN: not a new star
        neb = _known_nebula(coord, max(2.0, 0.6 * mid))
        if neb:
            continue                                   # inside or next to another catalogued nebula
        why.insert(0, f"Teff {s['teff_est']:,} K ({s['teff_from']})")
        s.update(star_score=sc, why=why, known_nearby=[])
        if s.get("ruwe") and s["ruwe"] > 1.4:
            s["why"].append(f"RUWE {s['ruwe']:.1f} (possible binary)")
        if s.get("var") and s["var"].upper().startswith("VAR"):
            s["why"].append("Gaia variable")
        keep.append(s)
    return keep


def find_stars(base, tiles, net=None, prof=None, progress=print, stop=None, teff_min=TEFF_MIN):
    """Step 2 over many tiles, resumable (tiles done are remembered)."""
    net = net or Net()
    prof = prof or load_profile(base)
    out = folder(base, "stars")
    state = _load_json(out / "state.json", {"done": {}})
    allc = _load_json(out / "candidates.json", [])
    known_ids = {(round(s["ra"], 5), round(s["dec"], 5)) for s in allc}
    todo = [t for t in tiles if f"{t[0]},{t[1]}" not in state["done"]]
    cspn = _known_cspn(base)
    progress(f"Step 2: {len(todo)} tiles to search ({len(tiles) - len(todo)} done before)")
    t0 = time.time()
    for i, (l, b) in enumerate(todo, 1):
        if stop and stop():
            progress("Step 2 stopped (the tiles done so far are kept)")
            break
        got = find_stars_tile(l, b, net, prof, progress=progress, teff_min=teff_min, cspn=cspn)
        new = [s for s in got if (round(s["ra"], 5), round(s["dec"], 5)) not in known_ids]
        for s in new:
            known_ids.add((round(s["ra"], 5), round(s["dec"], 5)))
        allc += new
        state["done"][f"{l},{b}"] = len(got)
        _save_json(out / "candidates.json", allc)
        _save_json(out / "state.json", state)
        el = time.time() - t0
        progress(f"Step 2: tile {i} of {len(todo)} (l {l:.0f}, b {b:+.0f}): {len(got)} stars fit; "
                 f"{len(allc)} in all; about {el / i * (len(todo) - i) / 60:.0f} min left")
    allc.sort(key=lambda s: (bool(s.get("known_nearby")), -s.get("star_score", 0)))
    _write_csv(out / "candidates.csv", allc)
    return allc


# ----------------------------------------------------------------- step 3: the shell around a star
def _robust_sigma(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if a.size < 10:
        return float("nan")
    return float(1.4826 * np.median(np.abs(a - np.median(a))))


def _difference(g, r):
    """g minus k*r, with k fitted on stars (continuum matched), stars then masked. Returns (diff, mask)."""
    from scipy import ndimage
    g = np.asarray(g, float) - np.nanmedian(g)
    r = np.asarray(r, float) - np.nanmedian(r)
    sr = _robust_sigma(r)
    stars = np.isfinite(g) & np.isfinite(r) & (r > 8 * sr)
    if stars.sum() < 10:
        k = float(np.nansum(g * r) / max(1e-9, np.nansum(r * r)))
    else:
        k = float(np.nanmedian(g[stars] / r[stars]))
    d = g - k * r
    mask = ndimage.binary_dilation(r > 4 * sr, iterations=2) | ~np.isfinite(d)
    return d, mask, k


def shell_profile(diff, mask, fov_arcmin, pred_arcmin, pm_pa=None):
    """Rings around the centre: excess brightness in sigma units at each radius, the best ring, and the
    8-sector pattern at that ring (which side is bright, compared with the star's motion)."""
    from scipy import ndimage
    n = diff.shape[0]
    scale = fov_arcmin / n                                  # arcmin per pixel
    d = np.where(mask, np.nan, diff)
    fill = np.nanmedian(d)
    sm_px = max(1.5, 0.06 * pred_arcmin / scale)
    num = ndimage.gaussian_filter(np.nan_to_num(d - fill, nan=0.0), sm_px)
    den = ndimage.gaussian_filter((~np.isnan(d)).astype(float), sm_px)
    sm = np.where(den > 0.3, num / np.maximum(den, 1e-6), np.nan)
    yy, xx = np.mgrid[:n, :n]
    rr = np.hypot(xx - (n - 1) / 2, yy - (n - 1) / 2) * scale
    pa = (np.degrees(np.arctan2(-(xx - (n - 1) / 2), (yy - (n - 1) / 2))) + 360) % 360   # east of north (N up, E left)
    rmax = 0.5 * fov_arcmin
    outer = (rr > 0.82 * rmax) & (rr <= rmax) & np.isfinite(sm)
    bg = float(np.nanmedian(sm[outer])) if outer.any() else 0.0
    sig = _robust_sigma(sm[outer]) if outer.sum() > 20 else _robust_sigma(sm)
    if not np.isfinite(sig) or sig == 0:
        return dict(ok=False, why="no usable background")
    radii = np.linspace(0.08 * rmax, 0.78 * rmax, 18)
    width = max(radii[1] - radii[0], 2 * scale)
    prof = []
    for rc in radii:
        ring = (np.abs(rr - rc) <= width / 2) & np.isfinite(sm)
        prof.append(float((np.nanmean(sm[ring]) - bg) / sig) if ring.sum() > 8 else np.nan)
    prof = np.array(prof)
    disc = (rr <= 0.15 * rmax) & np.isfinite(sm)
    centre = float((np.nanmean(sm[disc]) - bg) / sig) if disc.any() else np.nan
    if not np.isfinite(prof).any():
        return dict(ok=False, why="too few clean pixels")
    i = int(np.nanargmax(prof))
    rb = float(radii[i])
    ring = (np.abs(rr - rb) <= width / 2) & np.isfinite(sm)
    sectors = []
    for k in range(8):
        sel = ring & (((pa - k * 45 + 22.5) % 360) < 45)
        sectors.append(float((np.nanmean(sm[sel]) - bg) / sig) if sel.sum() > 3 else np.nan)
    sec = np.array(sectors)
    bright_pa = float(np.nanargmax(sec) * 45) if np.isfinite(sec).any() else None
    filled = float(np.mean(sec > 1.5)) if np.isfinite(sec).any() else 0.0
    aligned = None
    if pm_pa is not None and bright_pa is not None:
        dpa = abs((bright_pa - pm_pa + 180) % 360 - 180)
        aligned = dpa <= 67.5
    return dict(ok=True, best_sigma=round(float(prof[i]), 2), best_radius_arcmin=round(rb, 2),
                centre_sigma=round(centre, 2) if np.isfinite(centre) else None,
                profile=[round(float(x), 2) if np.isfinite(x) else None for x in prof],
                radii=[round(float(x), 2) for x in radii], sectors=[round(float(x), 2) if np.isfinite(x) else None
                                                                    for x in sec],
                bright_side_pa=bright_pa, ring_filled=round(filled, 2), pm_aligned=aligned,
                smoothed=sm)


def shell_search(s, net=None, pixels=360, folder_out=None, progress=None):
    """Step 3 for one star. Adds 'shell' (best result and per survey) to s, and a picture if folder_out."""
    net = net or Net()
    c = SkyCoord(s["ra"] * u.deg, s["dec"] * u.deg)
    pred = s.get("pred_size_arcmin") or s.get("pn_size_arcmin") or 8.0
    fov = float(np.clip(2.6 * pred, 6.0, 90.0))
    res, pics = {}, {}
    for group, table in (("oiii", SHELL_SURVEYS), ("ha", HA_SURVEYS)):
        for name, (gid, rid, credit) in table.items():
            if name == "Pan-STARRS" and s["dec"] < -29.5:
                continue
            if name == "DECaPS" and (s["dec"] > 5 or abs(s.get("b", 0)) > 12):
                continue
            if name == "IPHAS" and (abs(s.get("b", 0)) > 6 or s["dec"] < -10):
                continue
            if name in ("VPHAS+", "SHS") and (s["dec"] > 5 or abs(s.get("b", 0)) > 12):
                continue
            try:
                g = net.image(gid, c, fov, pixels)
                r = net.image(rid, c, fov, pixels)
                if g is None or r is None or np.nanstd(g) == 0 or np.nanstd(r) == 0:
                    continue
                diff, mask, k = _difference(g, r)
                pr = shell_profile(diff, mask, fov, pred, s.get("pm_pa"))
                if not pr.get("ok"):
                    continue
                pics[name] = (g, r, pr.pop("smoothed"))
                pr.update(group=group, credit=credit, fov_arcmin=fov, k=round(k, 3))
                res[name] = pr
            except Exception as exc:
                res[name] = dict(ok=False, group=group, why=f"{type(exc).__name__}")
    best_o = max((v for v in res.values() if v.get("ok") and v["group"] == "oiii"), key=lambda v: v["best_sigma"],
                 default=None)
    best_h = max((v for v in res.values() if v.get("ok") and v["group"] == "ha"), key=lambda v: v["best_sigma"],
                 default=None)
    n_o = sum(1 for v in res.values() if v.get("ok") and v["group"] == "oiii" and v["best_sigma"] >= 3)
    s["shell"] = dict(fov_arcmin=fov, surveys={k: {kk: vv for kk, vv in v.items()} for k, v in res.items()},
                      oiii_sigma=best_o["best_sigma"] if best_o else None,
                      oiii_radius_arcmin=best_o["best_radius_arcmin"] if best_o else None,
                      ha_sigma=best_h["best_sigma"] if best_h else None,
                      oiii_surveys_agreeing=n_o,
                      bright_side_pa=(best_o or best_h or {}).get("bright_side_pa"),
                      pm_aligned=(best_o or best_h or {}).get("pm_aligned"))
    if folder_out and pics:
        try:
            shell_png(s, pics, Path(folder_out) / f"{star_key(s)}.png")
            s["picture"] = f"{star_key(s)}.png"
        except Exception:
            pass
    return s


def star_key(s):
    c = SkyCoord(s["ra"] * u.deg, s["dec"] * u.deg)
    return f"SF_{c.galactic.l.deg:07.3f}{c.galactic.b.deg:+07.3f}".replace(".", "p")


def shell_png(s, pics, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    names = list(pics)[:4]
    fig, axs = plt.subplots(len(names), 3, figsize=(10.5, 3.5 * len(names)))
    axs = np.atleast_2d(axs)
    fov = s["shell"]["fov_arcmin"]
    for row, name in zip(axs, names):
        g, r, sm = pics[name]
        sv = s["shell"]["surveys"][name]
        for a, img, title in ((row[0], g, f"{name} {'g/blue' if sv['group'] == 'oiii' else 'H-alpha'}"),
                              (row[1], r, f"{name} r/red"),
                              (row[2], sm, f"{'g minus r ([O III] stand-in)' if sv['group'] == 'oiii' else 'H-alpha minus r'}"
                                           f": {sv['best_sigma']:+.1f} sigma")):
            v = np.asarray(img, float)
            pcts = [2, 99.5] if a is row[2] else [5, 97]      # raw views stretched for faint glow, not stars
            lo, hi = np.nanpercentile(v, pcts) if np.isfinite(v).any() else (0, 1)
            a.imshow(v, origin="lower", cmap="gray" if a is not row[2] else "magma", vmin=lo, vmax=hi,
                     extent=[fov / 2, -fov / 2, -fov / 2, fov / 2])
            a.set_title(title, fontsize=9)
            a.set_xticks([])
            a.set_yticks([])
        rb = sv.get("best_radius_arcmin")
        if rb:
            row[2].add_patch(Circle((0, 0), rb, fill=False, ec="#5bd1a8", lw=1, ls="--"))
        if s.get("pm_pa") is not None:
            t = math.radians(s["pm_pa"])
            row[2].annotate("", xy=(0.3 * fov * math.sin(t), 0.3 * fov * math.cos(t)), xytext=(0, 0),
                            arrowprops=dict(arrowstyle="->", color="#e2a23b"))
    fig.suptitle(f"{star_key(s)}  RA {s['ra']:.4f} Dec {s['dec']:+.4f}  (candidate shell search, "
                 f"predicted size {s.get('pred_size_arcmin') or '?'}')", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


# ----------------------------------------------------------------- step 4: test on known PNe
def benchmark(base, n_known=40, n_control=40, net=None, progress=print, stop=None, seed=7):
    """Known central stars of PNe 3' to 40' across (their shell should be found) against control positions
    1.5 deg away in longitude (no shell expected). Returns the hit and false rates per threshold."""
    net = net or Net()
    out = folder(base, "test")
    rows = []
    path = folder(base, "profile") / "central_stars.csv"
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    cand = []
    for r in rows:
        try:
            sz = float(r.get("pn_size_arcmin") or 0)
        except ValueError:
            sz = 0
        if 3 <= sz <= 40:
            s = {k: (_f(v) if k not in ("name", "pn_name", "source", "var", "reliability") else v) for k, v in r.items()}
            s["pred_size_arcmin"] = sz
            cand.append(s)
    rng = np.random.default_rng(seed)
    rng.shuffle(cand)
    known = cand[:n_known]
    if not known:
        return dict(ok=False, why="no known central stars with sizes: run step 1 with your HASH copy added")
    controls = []
    for s in known[:n_control]:
        c = SkyCoord(l=(s["l"] + 1.5) * u.deg, b=s["b"] * u.deg, frame="galactic").icrs
        controls.append(dict(ra=float(c.ra.deg), dec=float(c.dec.deg), b=s["b"], l=s["l"] + 1.5,
                             pred_size_arcmin=s["pred_size_arcmin"], control=True))
    state = _load_json(out / "results.json", {"known": [], "control": []})
    done = {(round(x["ra"], 4), round(x["dec"], 4)) for x in state["known"] + state["control"]}
    for kind, lst in (("known", known), ("control", controls)):
        for i, s in enumerate(lst, 1):
            if stop and stop():
                break
            if (round(s["ra"], 4), round(s["dec"], 4)) in done:
                continue
            progress(f"Step 4: {kind} {i} of {len(lst)}")
            shell_search(s, net)
            state[kind].append({k: v for k, v in s.items() if k in ("ra", "dec", "name", "pn_name",
                                                                     "pred_size_arcmin", "shell")})
            _save_json(out / "results.json", state)
    rates = {}
    for thr in (2.0, 3.0, 4.0, 5.0, 7.0):
        hit = [x for x in state["known"] if (x["shell"].get("oiii_sigma") or -99) >= thr
               or (x["shell"].get("ha_sigma") or -99) >= thr]
        fa = [x for x in state["control"] if (x["shell"].get("oiii_sigma") or -99) >= thr
              or (x["shell"].get("ha_sigma") or -99) >= thr]
        rates[str(thr)] = dict(found=round(len(hit) / max(1, len(state["known"])), 3),
                               false=round(len(fa) / max(1, len(state["control"])), 3))
    best = max(3.0, next((float(t) for t in rates if rates[t]["false"] <= 0.10), 5.0))   # never below 3 sigma
    summ = dict(ok=True, n_known=len(state["known"]), n_control=len(state["control"]), rates=rates,
                threshold=best, made=dt.datetime.now().isoformat(timespec="seconds"))
    _save_json(out / "summary.json", summ)
    (out / "summary.txt").write_text("\n".join(benchmark_lines(summ)), encoding="utf-8")
    return summ


def benchmark_lines(b):
    if not b.get("ok"):
        return [f"Test not run: {b.get('why')}"]
    L = [f"Step 4 test: {b['n_known']} known PN central stars, {b['n_control']} control positions"]
    for t, r in b["rates"].items():
        L.append(f"  threshold {t} sigma: real shell found {r['found'] * 100:.0f}%, false shell {r['false'] * 100:.0f}%")
    L.append(f"Chosen threshold: {b['threshold']} sigma (false shells 10% or fewer)")
    return L


# ----------------------------------------------------------------- step 5: the queue
def visibility(ra_deg, dec_deg, lat=LUCKNOW_LAT):
    """Highest altitude from Lucknow and the month the object is highest at midnight."""
    alt = 90.0 - abs(dec_deg - lat)
    day = int(80 + ((ra_deg / 15.0 - 12.0) % 24) / 24.0 * 365) % 365
    month = (dt.date(2027, 1, 1) + dt.timedelta(days=day)).strftime("%B")
    return round(alt, 1), month


def queue(base, top=40, net=None, progress=print, stop=None, reports_dir=None):
    """Step 5: shell search on the best star candidates, then the ranked list (HTML and CSV)."""
    net = net or Net()
    stars = _load_json(folder(base, "stars") / "candidates.json", [])
    if not stars:
        return "No star candidates yet: run step 2 first."
    bench = _load_json(folder(base, "test") / "summary.json", {})
    thr = float(bench.get("threshold", 4.0)) if bench.get("ok") else 4.0
    pics = folder(base, "queue", "pictures")
    done = {star_key(s): s for s in _load_json(folder(base, "queue") / "checked.json", [])}
    pool = [s for s in stars if not s.get("known_nearby")]
    pool.sort(key=lambda s: -s.get("star_score", 0))
    for i, s in enumerate(pool[:top], 1):
        if stop and stop():
            break
        if star_key(s) in done:
            continue
        progress(f"Step 5: shell search {i} of {min(top, len(pool))} ({star_key(s)})")
        shell_search(s, net, folder_out=pics)
        alt, month = visibility(s["ra"], s["dec"])
        s.update(max_alt=alt, best_month=month)
        try:
            import aletheia_imposters as im
            r = im.check_imposters(SkyCoord(s["ra"] * u.deg, s["dec"] * u.deg), s.get("pred_size_arcmin") or 5,
                                   offline=True)
            s["lookalikes"] = r.get("verdict", "")
        except Exception:
            s["lookalikes"] = ""
        done[star_key(s)] = s
        _save_json(folder(base, "queue") / "checked.json", list(done.values()))
    ranked = rank(list(done.values()), thr)
    _write_csv(folder(base, "queue") / "queue.csv", ranked)
    (folder(base, "queue") / "index.html").write_text(queue_html(ranked, thr, bench), encoding="utf-8")
    copy_to_reports(base, reports_dir)
    n_flag = sum(1 for s in ranked if s.get("flag"))
    return (f"Step 5: {len(ranked)} stars checked, {n_flag} with a shell above {thr} sigma. "
            "List: Reports/Star-first/queue/index.html")


def rank(stars, thr):
    for s in stars:
        sh = s.get("shell") or {}
        o, h = sh.get("oiii_sigma") or 0, sh.get("ha_sigma") or 0
        shell = max(o, h)
        s["combined"] = round(0.35 * s.get("star_score", 0) + 0.65 * float(np.clip(shell / 10.0, 0, 1)), 3)
        s["flag"] = shell >= thr and (s.get("max_alt") or 0) > 20
        exp = "10 h" if shell >= 8 else ("20 h" if shell >= 5 else "30 h or more")
        s["suggested"] = f"[O III] {exp}" + (" plus H-alpha" if h >= thr else "")
        notes = list(s.get("why") or [])
        if sh.get("oiii_surveys_agreeing", 0) >= 2:
            notes.append("seen in two g minus r surveys")
        if sh.get("pm_aligned"):
            notes.append("brighter side faces the star's motion")
        if s.get("lookalikes") and "none" not in s["lookalikes"].lower():
            notes.append(f"look-alikes: {s['lookalikes'][:80]}")
        s["notes"] = "; ".join(notes)
    return sorted(stars, key=lambda s: (-int(bool(s.get("flag"))), -s["combined"]))


def queue_html(stars, thr, bench):
    import html as _h
    rows = []
    for n, s in enumerate(stars, 1):
        sh = s.get("shell") or {}
        img = f"<img src='pictures/{_h.escape(s['picture'])}' width='360'>" if s.get("picture") else ""
        d = f"{s['dist_pc']:.0f} pc" if s.get("dist_pc") else "?"
        uv = f"{s['fuv_nuv']:+.2f}" if s.get("fuv_nuv") is not None else "n/a"
        rows.append(
            f"<tr class='{'flag' if s.get('flag') else ''}'><td>{n}</td><td><b>{star_key(s)}</b><br>"
            f"RA {s['ra']:.5f} Dec {s['dec']:+.5f}<br>l {s['l']:.2f} b {s['b']:+.2f}<br>"
            f"Gaia {_h.escape(str(s.get('source', '')))}<br>{_h.escape(s.get('origin', ''))}</td>"
            f"<td>G {s.get('G') or 0:.2f}, BP-RP {s.get('bp_rp') or 0:+.2f}<br>FUV-NUV {uv}<br>distance {d}<br>"
            f"predicted shell {s.get('pred_size_arcmin') or '?'}'<br>star score {s.get('star_score', 0):.2f}</td>"
            f"<td>[O III] stand-in {sh.get('oiii_sigma')} sigma at {sh.get('oiii_radius_arcmin')}'<br>"
            f"H-alpha {sh.get('ha_sigma')} sigma<br>bright side PA {sh.get('bright_side_pa')}, motion PA "
            f"{round(s['pm_pa']) if s.get('pm_pa') is not None else '?'}</td>"
            f"<td>highest {s.get('max_alt')} deg from Lucknow<br>best month {s.get('best_month')}<br>"
            f"{_h.escape(s.get('suggested', ''))}</td><td>{_h.escape(s.get('notes', ''))}</td><td>{img}</td></tr>")
    blines = "<br>".join(_h.escape(x) for x in benchmark_lines(bench)) if bench else "Step 4 test not run yet."
    return ("<!doctype html><meta charset='utf-8'><title>Aletheia star-first queue</title><style>"
            "body{font:13px 'Segoe UI',sans-serif;background:#1a1b1d;color:#e6e6e6;margin:20px}"
            "td{vertical-align:top;padding:8px;border-bottom:1px solid #333}tr.flag td{background:#2a2414}"
            "h2{font-weight:600}</style><h2>Star-first search: ranked queue</h2>"
            f"<p>Gold rows: a shell at {thr} sigma or more in survey data, and the field rises above 20 deg from "
            "Lucknow. These are candidates for deep imaging only, never discoveries. Check every one by eye."
            f"</p><p style='color:#aaa'>{blines}</p><table><tr><th>#</th><th>Star</th><th>Star numbers</th>"
            "<th>Shell</th><th>Imaging</th><th>Notes</th><th>Surveys</th></tr>" + "".join(rows) + "</table>")
