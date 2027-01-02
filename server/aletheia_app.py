import re
"""
aletheia_app: one command + first working interface (Session 8)

analyse(position_text, size_arcmin=None, own=None, zone_override=None) -> dict
    Everything Aletheia knows so far for one position: coordinates, PN G name,
    known-object verdict (Session 4), imposter flags (Session 5).
AletheiaApp(base).show()
    Interactive screen: position, object size, cutout size, automatic search radius
    (editable), survey checkboxes with info buttons, Show all, stretch, smoothing,
    star muting (experimental), faint-object hints, download of annotated cutouts.
"""
import aletheia_threadout  # noqa: F401  (Session 43b: output areas work from worker threads)
import math
import os
import shutil
from pathlib import Path

import numpy as np

import aletheia_coords as ac
import aletheia_cspn as cs
import aletheia_starcard as stc
import aletheia_crossmatch as xm
import aletheia_imposters as im
import aletheia_panels as pn
import aletheia_scorecard as sc
import aletheia_compact as cp
import aletheia_report as rp
import aletheia_dossier as ds
import aletheia_upload as up
import aletheia_health as hl

# --------------------------------------------------------------------------- survey info
SURVEY_INFO = {
    "dss2_red": ("Photographic red plates of the whole sky (1980s and 90s).",
                 "Its band includes H-alpha and [N II], so many nebulae show. Being a second epoch, it helps spot "
                 "plate flaws, moving objects and changes. Check any feature against a CCD survey."),
    "ps_r": ("Deep modern CCD survey of the sky north of Dec -30.",
             "The r band contains H-alpha, so emission nebulae show, mixed with starlight. Sharp stars make it good "
             "for judging whether a smudge is a galaxy, a star group or diffuse gas."),
    "decaps_r": ("Deep CCD survey of the southern Galactic plane.",
                 "Built for crowded Milky Way fields; very sharp stars help separate faint nebulosity from blended "
                 "starlight in the south."),
    "legacy_r": ("Very deep CCD imaging, mostly away from the Galactic plane.",
                 "Excellent for faint high-latitude PNe and for recognising background galaxies, which are a common "
                 "imposter."),
    "dss2_col": ("Colour composite of the DSS plates.",
                 "Colour separates red emission (H-alpha), blue reflection nebulae and yellowish galaxies at a glance."),
    "ps_col": ("Pan-STARRS colour composite (z, z+g, g).",
               "[O III] 5007 falls in g, so high-excitation PNe tend to look blue-green; H II regions and dust look "
               "redder."),
    "decaps_col": ("DECaPS colour composite.", "Colour helps separate emission, reflection and starlight in the south."),
    "legacy_col": ("Legacy Surveys colour composite.",
                   "Background galaxies stand out by shape and colour; useful to rule out a galaxy imposter."),
    "iphas_col": ("IPHAS colour composite.", "Not available at CDS at present."),
    "vphas_col": ("VPHAS+ colour composite (southern plane).",
                  "Combines broad bands with H-alpha, so emission regions show a distinct tint."),
    "iphas_ha": ("Narrow-band H-alpha survey of the northern Galactic plane (|b| < 5 deg).",
                 "The key survey for faint PNe in the north. Always compare with IPHAS r: what is brighter in H-alpha "
                 "than in r is emission, not starlight."),
    "iphas_r": ("Broad r band from IPHAS: the starlight reference.",
                "Used to subtract starlight from H-alpha (H-alpha minus r), which leaves only the emission."),
    "vphas_ha": ("Narrow-band H-alpha survey of the southern Galactic plane.",
                 "The southern counterpart of IPHAS; compare with VPHAS+ r in the same way."),
    "vphas_r": ("Broad r band from VPHAS+: the starlight reference.", "Used for H-alpha minus r in the south."),
    "shs_ha": ("AAO/UKST SuperCOSMOS H-alpha Survey of the southern plane.",
               "About 1 arcsec resolution; the survey behind the MASH PN catalogues. Faint emission shows well; "
               "check plate flaws against VPHAS+."),
    "shs_sr": ("SHS short-red continuum band.", "Not available at CDS at present."),
    "shassa": ("Wide-angle southern H-alpha survey, coarse (about 48 arcsec pixels).",
               "Too coarse for small PNe, but shows very large faint nebulae and the surrounding H II environment."),
    "vtss": ("Wide-angle northern H-alpha survey, coarse (about 1.6 arcmin pixels).",
             "Best for very large nebulae and for seeing whether a field sits inside a big H II complex."),
    "unwise_w1": ("Infrared 3.4 microns: mostly starlight.",
                  "Marks stellar crowding and red stars. A PN shell is rarely visible here; a bright compact source "
                  "can be a dusty star or YSO."),
    "allwise_w3": ("Infrared 12 microns: warm dust and PAH emission.",
                   "H II regions are very bright at 12 microns; many PNe glow too. Strong 12 micron emission with "
                   "little H-alpha points to dust or a young stellar object."),
    "allwise_w4": ("Infrared 22 microns: warm dust.",
                   "Compact PNe are often bright here. Together with W3 it helps separate PNe from H II regions."),
    "allwise_col": ("Mid-infrared colour composite.",
                    "Red means warm dust, blue-green means starlight: dusty nebulae and H II regions show in red."),
    "galex_nuv": ("Near-ultraviolet.", "Hot central stars and some PN shells show; most cool stars are faint here."),
    "galex_fuv": ("Far-ultraviolet.", "The strongest hint of a very hot star: a PN central star is often bright in FUV."),
    "galex_col": ("GALEX colour composite.", "Blue sources are the hottest: candidates for a central star."),
    "nvss": ("Radio continuum at 1.4 GHz (45 arcsec beam).",
             "Ionised gas emits free-free radio waves: compact PNe and H II regions can show, as do background radio "
             "galaxies. Supernova remnants show non-thermal emission."),
    "diff": ("H-alpha minus r: starlight cancels, emission remains.",
             "The single best view for faint emission nebulae. Residual star shapes and tile steps are artefacts."),
}
MUTING_INFO = ("Star muting is an experimental viewing aid, never used for measurements. Measured by "
               "injection-recovery tests: Gentle keeps 88 to 99 percent of nebulosity and removes about 65 percent "
               "of stars. Strong removes 99 to 100 percent of stars and keeps 93 to 97 percent of faint nebulosity, "
               "but can shave narrow bright arcs under stars, so it switches off in crowded fields. Proper star "
               "subtraction comes in a later session.")


# --------------------------------------------------------------------------- engine
def warm_imports():
    """Session 18c: astroquery reads its settings when first imported. When several threads do that first import at
    the same moment it can fail ("Cannot automatically determine get_config module"), so it is done once here, on
    the main thread, before any search starts."""
    import importlib
    for m in ("astroquery.simbad", "astroquery.vizier", "astroquery.hips2fits", "pyvo"):
        try:
            importlib.import_module(m)
        except Exception as exc:
            hl.log_problem(f"start-up import of {m}", exc)


warm_imports()
FIND_LIMIT_S = 600     # Session 53: the search for round glows never runs longer than this
CHECK_BUDGET_S = 120   # Session 16: the screen never waits longer than this for the catalogue checks


def analyse(position_text, size_arcmin=None, own=None, zone_override=None):
    """The one command: everything known so far for one position (catalogue checks run in parallel)."""
    from concurrent.futures import ThreadPoolExecutor
    coord = ac.parse_position(position_text)
    desc = ac.describe(coord)
    zone, search = xm.zones(size_arcmin)
    if zone_override:
        zone = float(zone_override)
        search = min(xm.MAX_SEARCH_ARCMIN, max(xm.MIN_SEARCH_ARCMIN, 1.5 * zone))
    from concurrent.futures import wait
    pool = ThreadPoolExecutor(max_workers=5)
    jobs = dict(around=pool.submit(xm.around, coord), compact=pool.submit(cp.compact_evidence, coord, size_arcmin),
                known=pool.submit(xm.check_known, coord, size_arcmin, own, None, zone_override),
                imposters=pool.submit(im.check_imposters, coord, size_arcmin, zone_override),
                cspn=pool.submit(cs.find_central_stars, coord, size_arcmin))
    done, _ = wait(jobs.values(), timeout=CHECK_BUDGET_S)
    pool.shutdown(wait=False, cancel_futures=True)   # never wait for a service that does not answer

    def get(key, fallback):
        f = jobs[key]
        if f not in done:
            hl.log_problem(f"analyse: {key}", note=f"no answer within {CHECK_BUDGET_S} s at {position_text}")
            return fallback(f"no answer within {CHECK_BUDGET_S} s; press Analyse again to retry")
        try:
            return f.result()
        except Exception as exc:
            hl.log_problem(f"analyse: {key}", exc, note=f"position {position_text}")
            return fallback(" ".join(str(exc).split())[:80])
    def known_offline(why):   # Session 29: the local sky library answers when the services do not
        try:
            k = xm.check_known(coord, size_arcmin, own, None, zone_override, offline=True)
            k["offline_reason"] = why.split(";")[0]
            return k
        except Exception:
            k = xm.check_lists(coord, size_arcmin, own)      # Session 48: your own lists answer even then
            if k["verdict"] == "NO MATCH":
                k["verdict"] = f"NOT CHECKED ({why})"
            k["offline_reason"] = why.split(";")[0]
            return k

    def imposters_offline(why):
        try:
            r = im.check_imposters(coord, size_arcmin, zone_override, offline=True)
            r["offline_reason"] = why.split(";")[0]
            return r
        except Exception:
            return dict(primary=f"not checked ({why})", flags=[], variables=[], zone_arcmin=zone, not_checked=True)
    known = get("known", known_offline)
    if jobs["known"] in done and jobs["known"].exception() is not None:   # failed quickly: one more try (Session 18c)
        try:
            known = xm.check_known(coord, size_arcmin, own, None, zone_override)
        except Exception as exc:
            hl.log_problem("analyse: known (second try)", exc, note=f"position {position_text}")
    def around_offline(why):   # Session 49
        try:
            return xm.around(coord, offline=True)
        except Exception:
            return None
    known["around"], known["cloud"] = get("around", around_offline), xm.host_cloud(coord)
    imp = get("imposters", imposters_offline)
    cspn = get("cspn", lambda why: dict(stars=[], radius=cs.search_radius_arcsec(size_arcmin), error=why))
    compact = get("compact", lambda why: dict(applies=False, note=f"compact-object tests not done: {why}"))
    return dict(compact=compact, coord=coord, desc=desc, size=size_arcmin, zone=zone, search=search, known=known, imposters=imp,
                official=official_name(known), cspn=cspn)


RANK_ACCURACY = None   # set at start-up from config/ranking_accuracy.json (Session 12)


def cspn_html(result, top=3):
    """Readable summary: the top candidates in plain words, the best one highlighted with its reason."""
    c = result.get("cspn") or {}
    if c.get("error"):
        return f"<span style='color:#EC8442'>Central star search failed: {c['error'][:100]}</span>"
    stars = c.get("stars", [])
    head = (f"<div style='margin-top:12px'><b>White dwarf / central star</b> "
            f"<span style='color:#A3A8AE'>· {len(stars)} Gaia DR3 stars within {c.get('radius', 0):.0f}\" · "
            f"numbers match the orange markers</span></div>")
    if RANK_ACCURACY:
        a = RANK_ACCURACY
        head += (f"<div style='color:#A3A8AE;font-size:12px'>Best guess plus a top-3 shortlist. Tested on {a['n']} "
                 f"confirmed central stars: the right star was #1 in {a['top1']:.0%} (likely range "
                 f"{a['lo']:.0%}-{a['hi']:.0%}) and in the top 3 in {a['top3']:.0%}.</div>")
    if not stars:
        return head + "<div style='color:#A3A8AE'>No Gaia DR3 star in the search area.</div>"
    lines = []
    for i, st in enumerate(stars[:top]):
        line, why = cs.plain_summary(st, len(stars))
        extra = "".join(f"<div style='color:#A3A8AE;margin-left:18px'>· {p}</div>" for p in st.get("plausibility", []))
        if i == 0:
            lines.append(f"<div style='border-left:2px solid #EC8442;padding:2px 8px;margin:4px 0'>"
                         f"<span style='color:#EC8442'>{line}</span>"
                         f"{'<br><span style=color:#A3A8AE>why: ' + why + '</span>' if why else ''}{extra}</div>")
        else:
            lines.append(f"<div style='padding:2px 10px'>{line}{extra}</div>")
    note = ("<div style='color:#6E6E73;font-size:11px;margin-top:4px'>Catalogue values: Gaia DR3; distances "
            "Bailer-Jones et al. 2021; white dwarf probability, temperature, gravity and mass Gentile Fusillo et al. "
            "2021; central-star catalogues Chornay &amp; Walton 2021, Gonzalez-Santamaria et al. 2021. Nebula radius "
            "and absolute magnitude are computed estimates without extinction correction.</div>")
    if c.get("source"):       # Session 32: which Gaia was read
        note = (f"<div style='color:#6E6E73;font-size:11px;margin-top:4px'>Stars read offline from {c['source']}; "
                "parallax errors are quality tiers (no RUWE, no Gaia source ids). Open the Central star window for "
                "temperature, distance and the HR diagram.</div>") + note
    for n in c.get("notes", []):
        note += f"<div style='color:#EC8442;font-size:11px'>{n}</div>"
    return head + "".join(lines) + note


def cspn_table_html(result):
    """Full table, shown on request. Columns with no values at all are hidden."""
    stars = (result.get("cspn") or {}).get("stars", [])
    if not stars:
        return ""
    cols = [("#", lambda s: str(s["rank"])), ("Gaia DR3", lambda s: s["source"]),
            ("offset", lambda s: f"{s['sep']:.1f}\""), ("G", lambda s: _fmt(s.get("G"), ".2f")),
            ("BP-RP", lambda s: _fmt(s.get("bp_rp"), "+.2f")),
            ("distance pc", lambda s: (f"{s['dist']:.0f} ({s['dist_lo']:.0f}-{s['dist_hi']:.0f})"
                                       if s.get("dist") and s.get("dist_lo") and s.get("dist_hi") else
                                       _fmt(s.get("dist"), ".0f"))),
            ("abs G", lambda s: _fmt(s.get("abs_G"), ".1f")), ("RUWE", lambda s: _fmt(s.get("ruwe"), ".2f")),
            ("P_WD", lambda s: _fmt(s.get("p_wd"), ".2f")), ("Teff K", lambda s: _fmt(s.get("teff"), ",.0f")),
            ("log g", lambda s: _fmt(s.get("logg"), ".2f")), ("mass", lambda s: _fmt(s.get("mass"), ".2f")),
            ("nebula radius pc", lambda s: _fmt(s.get("radius_pc"), ".2f")),
            ("catalogued", lambda s: ", ".join(x.split(" ")[0] for x in s["cspn"])),
            ("score", lambda s: f"{s['score']:.2f}")]
    keep = [(h, f) for h, f in cols if any(f(s) for s in stars)]
    head = "".join(f"<td style='padding:0 8px'>{h}</td>" for h, _ in keep)
    body = "".join("<tr>" + "".join(f"<td style='padding:0 8px'>{f(s)}</td>" for _, f in keep) + "</tr>"
                   for s in stars[:25])
    return (f"<table style='font-family:monospace;font-size:11px'><tr style='color:#A3A8AE'>{head}</tr>{body}</table>")


def _fmt(v, spec):
    return "" if v is None else format(v, spec)


def cspn_marks(result, fov, pixels=400, top=5):
    """Marker positions (fraction from left, fraction from top) for the top candidates."""
    stars = (result.get("cspn") or {}).get("stars", [])[:top]
    if not stars:
        return []
    w = pn.grid_wcs(result["coord"], fov, pixels)
    out = []
    for st in stars:
        x, y = w.world_to_pixel(st["coord"])
        out.append((float(x + 0.5) / pixels, 1.0 - float(y + 0.5) / pixels, str(st["rank"])))
    return out


def official_name(known):
    """The catalogued PN G name, when a known PN sits in the zone (names are frozen identifiers)."""
    for f in known.get("inside", []):
        if f["category"] == "KNOWN PN" and "Acker" in f["source"]:
            return "PN G" + str(f["name"]).replace("PN G", "").strip()
    for f in known.get("inside", []):
        if f["category"] == "KNOWN PN" and "Kohoutek" in f["source"]:
            return "PN G" + str(f["name"]).replace("PN G", "").strip()
    return None


def pn_g_coord(text):
    """'PN G206.2+05.4', 'PNG206.2+05.4', 'PN-G 206.2-05.4' (also inside a file name) -> SkyCoord, else None.
    Good to about 0.1 deg: enough as a rough position."""
    import re as _re
    m = _re.search(r"PN[\s_\-]*G[\s_\-]*(\d{3}\.\d)\s*([+-]\d{2}\.\d)", str(text), _re.I) or \
        _re.search(r"(?:^|[^A-Za-z0-9])G[\s_\-]?(\d{1,3}\.\d{1,2})\s*([+-]\d{1,2}\.\d{1,2})(?![0-9])", str(text))
    # Session 41: also plain galactic names such as SNR G304.4-3.1
    if not m:
        return None
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    return SkyCoord(l=(float(m.group(1)) + 0.05) * u.deg,
                    b=(float(m.group(2)) + (0.05 if m.group(2)[0] == "+" else -0.05)) * u.deg,
                    frame="galactic").icrs


def summary_lines(result):
    k, i = result["known"], result["imposters"]
    inside, nearby = xm.summarise(k)
    lines = xm.identify(k, result.get("official"))[1]
    lines += [f"Known object check: {k['verdict']}" + (f" ({inside})" if inside else "")]
    if k["verdict"] == "NO MATCH":           # Session 49
        o = k.get("is_object")
        lines += [f"This is {o['name']}, a known {o['kind']}"] if o else [f"Caution: {b}" for _a, b in xm.concerns(k, k.get("size_arcmin"))]
    if k.get("offline") or k.get("local"):   # Session 29: say plainly where the answer came from
        import aletheia_library as lib
        lines += ["Answered from the local sky library (copied " + lib.copied_on("known") + ")"
                  + (f" because the online check failed: {k['offline_reason']}" if k.get("offline_reason") else
                     " for catalogues that did not answer online")]
    if nearby:
        lines.append(f"Nearby, outside the zone: {nearby}")
    if k.get("own") and k["verdict"] != "NO MATCH" and min(h["sep_arcmin"] for h in k["own"]) < 0.1:
        lines.append("Note: your own catalogue has an object at this position, so the known entry above may be "
                     "your own object, already listed elsewhere")
    if k.get("own"):
        lines.append("Your catalogue: " + "; ".join(f"{h['name']} ({h['sep_arcmin']:.2f}')" for h in k["own"]))
    lines.append(f"Imposter flags: {i['primary']}" + (f" ({im.summarise(i)})" if i["flags"] else ""))
    if i.get("variables"):
        lines.append("Variable stars within 30 arcsec: " + "; ".join(i["variables"][:3]))
    return lines


# --------------------------------------------------------------------------- image processing for display
MUTABLE_GROUPS = ("Optical", "H-alpha")  # star muting is meaningless for infrared, UV and radio


def bin_image(d, factor):
    if factor <= 1:
        return d
    import warnings
    n = (d.shape[0] // factor) * factor
    m = (d.shape[1] // factor) * factor
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # blank survey edges are expected
        return np.nanmean(d[:n, :m].reshape(n // factor, factor, m // factor, factor), axis=(1, 3))


def prepare(item, smoothing="none", muting="off", gaia=None, wcs=None, protect_px=0.0):
    """Muting and smoothing (slow steps, cached by the app). Returns (float image, note)."""
    from scipy import ndimage
    d = item["data"]
    if d.ndim == 3:
        return d, ""
    work, note = np.array(d, dtype=float), ""
    can_mute = item.get("group") in MUTABLE_GROUPS and not item.get("is_diff")
    if muting != "off" and not can_mute:
        note = "star muting not used for this wavelength"
    elif muting == "gentle":
        work = pn.mute_stars(work)
    elif muting == "strong":
        if gaia is None or wcs is None:
            work, note = pn.mute_stars(work), "Gaia stars unavailable: Gentle used"
        else:
            muted, radii = pn.mute_stars_gaia(work, wcs, *gaia, protect_px=protect_px, return_radii=True)
            cover = float(np.nansum(np.pi * np.asarray(radii) ** 2) / work.size)
            if cover > 0.30:
                work, note = pn.mute_stars(work), "crowded field: Strong switched to Gentle"
            else:
                work = muted
    if smoothing == "bin2":
        work = bin_image(work, 2)
    elif smoothing == "bin4":
        work = bin_image(work, 4)
    elif smoothing == "gauss":
        f = np.isfinite(work)
        work = ndimage.gaussian_filter(np.where(f, work, np.nanmedian(work[f]) if f.any() else 0), 1.5)
    return work, note


def levels(work, black_sigma=2.0, white_sigma=10.0, symmetric=False):
    """Fast levels stretch (black and white point in units of sky noise). Returns 0..1 image."""
    if work.ndim == 3:
        return work
    return pn.nebula_stretch(work, symmetric=symmetric, low_sigma=black_sigma, high_sigma=white_sigma)


def to_png(img01, ring_frac=None, size=300, highlight=False, marks=None):
    """Image (0..1 grey, or RGB uint8, FITS orientation) -> PNG bytes, North up, with object ring."""
    import io
    from PIL import Image, ImageDraw
    if img01.ndim == 3:
        arr = np.asarray(img01[..., :3], dtype=np.uint8)
    else:
        arr = (np.clip(np.nan_to_num(img01), 0, 1) * 255).astype(np.uint8)
    pic = Image.fromarray(np.flipud(arr)).convert("RGB").resize((size, size), Image.NEAREST)
    draw = ImageDraw.Draw(pic)
    if ring_frac:
        r = ring_frac * size / 2
        c = size / 2
        for a in range(0, 360, 8):  # dashed teal ring
            draw.arc([c - r, c - r, c + r, c + r], a, a + 4, fill=(95, 212, 196), width=1)
    for fx, fy, label in marks or []:
        x, y, r = fx * size, fy * size, max(4, size / 60)
        draw.ellipse([x - r, y - r, x + r, y + r], outline=(242, 166, 90), width=1)
        draw.text((x + r + 1, y - r - 1), label, fill=(242, 166, 90))
    if highlight:
        draw.rectangle([0, 0, size - 1, size - 1], outline=(95, 212, 196), width=3)
    buf = io.BytesIO()
    pic.save(buf, format="PNG")
    return buf.getvalue()


def histogram_png(work, black_sigma, white_sigma, width=300, height=70):
    """Small histogram of sky-noise units with the black and white points marked (levels view)."""
    import io
    from PIL import Image, ImageDraw
    pic = Image.new("RGB", (width, height), (10, 10, 10))
    draw = ImageDraw.Draw(pic)
    if work.ndim == 2:
        f = np.isfinite(work)
        if f.any():
            med = np.median(work[f])
            s = pn._robust_sigma(work[f] - med) or 1.0
            z = (work[f] - med) / s
            lo, hi = -5.0, max(40.0, white_sigma + 5)
            h, _ = np.histogram(np.clip(z, lo, hi), bins=width, range=(lo, hi))
            h = np.log1p(h)
            h = h / h.max() * (height - 6) if h.max() > 0 else h
            for x, v in enumerate(h):
                draw.line([x, height - 1, x, height - 1 - v], fill=(150, 150, 150))
            for val, col in ((-black_sigma, (95, 212, 196)), (white_sigma, (242, 166, 90))):
                x = int((val - lo) / (hi - lo) * (width - 1))
                draw.line([x, 0, x, height], fill=col, width=2)
    buf = io.BytesIO()
    pic.save(buf, format="PNG")
    return buf.getvalue()


def faint_hint(item, size_arcmin, fov):
    """True when the object zone shows little excess over its surroundings (hint only)."""
    from scipy import ndimage
    d = item["data"]
    if d is None or d.ndim == 3:
        return False
    f = np.isfinite(d)
    if not f.any():
        return False
    sm = ndimage.gaussian_filter(np.where(f, d, np.nanmedian(d[f])), 3.0)
    n = d.shape[0]
    rz = max(4.0, 0.5 * (size_arcmin or 1.0) / (fov / n))
    yy, xx = np.mgrid[:n, :n]
    rr = np.hypot(xx - (n - 1) / 2, yy - (n - 1) / 2)
    zone, ann = rr <= rz, (rr > 1.3 * rz) & (rr < min(2.5 * rz, n / 2 - 1))
    if ann.sum() < 100:
        return False
    s = pn._robust_sigma(sm[ann])
    return bool(s > 0 and (np.mean(sm[zone]) - np.median(sm[ann])) / s < 3.0)


def gaia_for_field(coord, fov_arcmin):
    try:   # Session 32: Gaia from the PixInsight files on this computer, when installed (offline)
        import aletheia_xpsd as xp
        half = fov_arcmin / 60.0 / 2
        d = xp.gaia_cone(coord.ra.deg, coord.dec.deg, half * 1.4143, g_max=19)
        if d is not None:
            if not d:
                return np.array([]), np.array([]), np.array([])
            dra = (d["ra"] - coord.ra.deg + 180) % 360 - 180
            keep = (np.abs(dra * np.cos(np.radians(coord.dec.deg))) <= half) & (np.abs(d["dec"] - coord.dec.deg) <= half)
            return d["ra"][keep], d["dec"][keep], d["g"][keep]
    except Exception:
        pass
    from astroquery.vizier import Vizier
    import astropy.units as u
    v = Vizier(columns=["RA_ICRS", "DE_ICRS", "Gmag"], column_filters={"Gmag": "<19"}, row_limit=80000)
    v.TIMEOUT = 180
    t = v.query_region(coord, width=fov_arcmin * u.arcmin, height=fov_arcmin * u.arcmin, catalog="I/355/gaiadr3")
    if not t:
        return np.array([]), np.array([]), np.array([])
    t = t[0]
    return np.array(t["RA_ICRS"], float), np.array(t["DE_ICRS"], float), np.array(t["Gmag"], float)


# --------------------------------------------------------------------------- fast levels (Session 8c)
Z_LO, Z_HI, HIST_W, HIST_H = -6.0, 60.0, 260, 64


def normalise(work):
    """Once per image: convert to units of sky noise (z = (value - sky) / sigma)."""
    if work.ndim == 3:
        return None
    f = np.isfinite(work)
    if not f.any():
        return np.zeros_like(work, dtype=np.float32)
    med = float(np.median(work[f]))
    s = float(pn._robust_sigma(work[f] - med)) or 1.0
    z = ((work - med) / s).astype(np.float32)
    z[~f] = Z_LO
    return z


def levels_z(z, black, white, symmetric=False):
    """Per slider move: pure arithmetic on the cached z image (fast)."""
    if symmetric:
        return np.clip(z / max(white, 1e-3), -1, 1) * 0.5 + 0.5
    x = np.clip((z + black) / max(white + black, 1e-3), 0, 1)
    return np.arcsinh(6 * x) / np.arcsinh(6)


def histogram_base(z):
    """Once per image: the histogram picture without markers."""
    from PIL import Image, ImageDraw
    pic = Image.new("RGB", (HIST_W, HIST_H), (10, 10, 10))
    if z is None:
        return pic
    h, _ = np.histogram(np.clip(z, Z_LO, Z_HI), bins=HIST_W, range=(Z_LO, Z_HI))
    h = np.log1p(h)
    h = h / h.max() * (HIST_H - 4) if h.max() > 0 else h
    d = ImageDraw.Draw(pic)
    for x, v in enumerate(h):
        d.line([x, HIST_H - 1, x, HIST_H - 1 - v], fill=(140, 140, 140))
    return pic


def histogram_png_fast(base, black, white):
    import io
    from PIL import ImageDraw
    pic = base.copy()
    d = ImageDraw.Draw(pic)
    for val, col in ((-black, (95, 212, 196)), (white, (242, 166, 90))):
        x = int((min(max(val, Z_LO), Z_HI) - Z_LO) / (Z_HI - Z_LO) * (HIST_W - 1))
        d.line([x, 0, x, HIST_H], fill=col, width=2)
    buf = io.BytesIO()
    pic.save(buf, format="PNG")
    return buf.getvalue()


# --------------------------------------------------------------------------- high resolution (Session 9b)
# approximate native pixel scales, arcsec/pixel
NATIVE_ARCSEC = {"dss2_red": 1.0, "dss2_col": 1.0, "ps_r": 0.25, "ps_col": 0.25, "decaps_r": 0.26,
                 "decaps_col": 0.26, "legacy_r": 0.262, "legacy_col": 0.262, "iphas_ha": 0.333, "iphas_r": 0.333,
                 "vphas_ha": 0.21, "vphas_r": 0.21, "vphas_col": 0.21, "shs_ha": 0.67, "shs_sr": 0.67,
                 "shassa": 47.6, "vtss": 96.0, "unwise_w1": 2.75, "allwise_w3": 1.375, "allwise_w4": 1.375,
                 "allwise_col": 1.375, "galex_nuv": 1.5, "galex_fuv": 1.5, "galex_col": 1.5, "nvss": 15.0}
MAX_HIRES_PX = 2400


def hires_pixels(key, fov_arcmin):
    """Pixels needed to reach the survey's native scale, between 400 and MAX_HIRES_PX."""
    scale = NATIVE_ARCSEC.get(key, 1.0)
    return int(min(MAX_HIRES_PX, max(400, math.ceil(fov_arcmin * 60.0 / scale))))


def zoom_viewer_html(jpeg_bytes, wcs, uid, title, width=760):
    """Self-contained pan/zoom viewer: mouse wheel zooms at the cursor, drag pans, double-click resets,
    and the RA/Dec under the cursor is shown (gnomonic projection, checked against astropy)."""
    import base64
    b64 = base64.b64encode(jpeg_bytes).decode()
    (cr1, cr2), (cp1, cp2), (cd1, cd2) = wcs.wcs.crval, wcs.wcs.crpix, wcs.wcs.cdelt
    n = int(round(2 * cp2 - 1))
    return f"""
<div style="font-family:monospace;color:#E6E2D8;margin:6px 0">{title}
 <span style="color:#A3A8AE">· wheel = zoom · drag = pan · double-click = reset</span></div>
<div id="v{uid}" style="position:relative;width:{width}px;height:{width}px;overflow:hidden;background:#000;
 cursor:crosshair;border:1px solid #333">
 <img id="i{uid}" src="data:image/jpeg;base64,{b64}" draggable="false"
  style="position:absolute;left:0;top:0;width:{width}px;height:{width}px;transform-origin:0 0;image-rendering:auto">
</div>
<div id="c{uid}" style="font-family:monospace;color:#EC8442;margin-top:4px">RA --  Dec --</div>
<script>
(function(){{
 const box=document.getElementById("v{uid}"), img=document.getElementById("i{uid}"),
       out=document.getElementById("c{uid}"), W={width}, N={n};
 let s=1, tx=0, ty=0, drag=null;
 const R=Math.PI/180, ra0={cr1}*R, de0={cr2}*R;
 function apply(){{ img.style.transform=`translate(${{tx}}px,${{ty}}px) scale(${{s}})`; }}
 function sky(px,py){{ // px, py: FITS 1-based pixel
  const xi={cd1}*(px-{cp1})*R, eta={cd2}*(py-{cp2})*R, rho=Math.hypot(xi,eta), c=Math.atan(rho);
  if(rho===0) return [{cr1},{cr2}];
  const de=Math.asin(Math.cos(c)*Math.sin(de0)+eta*Math.sin(c)*Math.cos(de0)/rho);
  const ra=ra0+Math.atan2(xi*Math.sin(c), rho*Math.cos(de0)*Math.cos(c)-eta*Math.sin(de0)*Math.sin(c));
  return [((ra/R)%360+360)%360, de/R];
 }}
 function hms(d){{ let h=d/15, H=Math.floor(h), m=(h-H)*60, M=Math.floor(m), S=(m-M)*60;
   if(S>=59.995){{S=0;M+=1;}} if(M>=60){{M=0;H=(H+1)%24;}}
   return String(H).padStart(2,"0")+":"+String(M).padStart(2,"0")+":"+S.toFixed(2).padStart(5,"0"); }}
 function dms(d){{ const g=d<0?"-":"+"; d=Math.abs(d); let D=Math.floor(d), m=(d-D)*60, M=Math.floor(m), S=(m-M)*60;
   if(S>=59.95){{S=0;M+=1;}} if(M>=60){{M=0;D+=1;}}
   return g+String(D).padStart(2,"0")+":"+String(M).padStart(2,"0")+":"+S.toFixed(1).padStart(4,"0"); }}
 box.addEventListener("wheel", e=>{{ e.preventDefault(); const r=box.getBoundingClientRect(),
   mx=e.clientX-r.left, my=e.clientY-r.top, f=e.deltaY<0?1.2:1/1.2, ns=Math.min(40,Math.max(1,s*f));
   tx=mx-(mx-tx)*ns/s; ty=my-(my-ty)*ns/s; s=ns; if(s===1){{tx=0;ty=0;}} apply(); }}, {{passive:false}});
 box.addEventListener("mousedown", e=>{{ drag=[e.clientX-tx, e.clientY-ty]; }});
 window.addEventListener("mouseup", ()=>{{ drag=null; }});
 box.addEventListener("dblclick", ()=>{{ s=1; tx=0; ty=0; apply(); }});
 box.addEventListener("mousemove", e=>{{
   if(drag){{ tx=e.clientX-drag[0]; ty=e.clientY-drag[1]; apply(); }}
   const r=box.getBoundingClientRect(), ix=((e.clientX-r.left)-tx)/s*N/W, iy=((e.clientY-r.top)-ty)/s*N/W;
   if(ix<0||iy<0||ix>N||iy>N){{ out.textContent="RA --  Dec --"; return; }}
   const p=sky(ix+0.5, N-iy+0.5);  // image rows run North (top) to South: FITS y = N - row
   out.textContent="RA "+hms(p[0])+"   Dec "+dms(p[1])+"   ("+p[0].toFixed(5)+", "+p[1].toFixed(5)+")   zoom x"+s.toFixed(1);
 }});
}})();
</script>"""


def to_jpeg(img01, ring_frac=None, marks=None, quality=93):
    """Full-resolution rendering for the zoom viewer (no resizing)."""
    import io
    from PIL import Image, ImageDraw
    if img01.ndim == 3:
        arr = np.asarray(img01[..., :3], dtype=np.uint8)
    else:
        arr = (np.clip(np.nan_to_num(img01), 0, 1) * 255).astype(np.uint8)
    pic = Image.fromarray(np.flipud(arr)).convert("RGB")
    size = pic.size[0]
    draw = ImageDraw.Draw(pic)
    lw = max(1, size // 600)
    if ring_frac:
        r, c = ring_frac * size / 2, size / 2
        for a in range(0, 360, 6):
            draw.arc([c - r, c - r, c + r, c + r], a, a + 3, fill=(95, 212, 196), width=lw)
    for fx, fy, label in marks or []:
        x, y, r = fx * size, fy * size, max(6, size / 80)
        draw.ellipse([x - r, y - r, x + r, y + r], outline=(242, 166, 90), width=lw)
        draw.text((x + r + 2, y - r - 2), label, fill=(242, 166, 90))
    buf = io.BytesIO()
    pic.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def placeholder_png(width, text="", height=None):
    import io
    from PIL import Image, ImageDraw
    pic = Image.new("RGB", (width, height or width), (12, 12, 12))
    if text:
        ImageDraw.Draw(pic).text((20, (height or width) // 2 - 6), text, fill=(120, 120, 120))
    buf = io.BytesIO()
    pic.save(buf, format="PNG")
    return buf.getvalue()


# --------------------------------------------------------------------------- interface
# --------------------------------------------------------------------------- look (Session 19)
APP_CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans+Condensed:wght@400;500;600;700&family=IBM+Plex+Sans:wght@400;500&display=swap');
/* Session 28: Observatory Ops. Graphite, square corners, thin lines, one amber accent. */
.aletheia { --ground:#0A0B0C; --panel:#0F1113; --raised:#15181B; --line:#23272C; --line2:#33383F;
  --text:#E6E2D8; --text2:#A3A8AE; --muted:#7C8288; --amber:#EC8442; --amber2:#F7AE80; --amberbg:#1B1508;
  --amberline:#5A4318; --green:#8CC084; --rust:#E5484D; --rustline:#5E2A20;
  --ui:'IBM Plex Sans Condensed', 'Arial Narrow', sans-serif; --mono:'IBM Plex Mono', ui-monospace, monospace;
  --body:'IBM Plex Sans', system-ui, sans-serif;
  background:var(--ground); color:var(--text); padding:0 0 18px; border:1px solid var(--line);
  font-variant-numeric:tabular-nums; -webkit-font-smoothing:antialiased; color-scheme:dark; }
.aletheia, .aletheia *:not(canvas) { font-family:var(--ui) !important; letter-spacing:0; }
.aletheia .al-mono, .aletheia .al-mono *, .aletheia code, .aletheia pre, .aletheia input, .aletheia select,
.aletheia textarea { font-family:var(--mono) !important; }
.aletheia .widget-label, .aletheia label, .aletheia .widget-label-basic, .aletheia .widget-label-basic span {
  color:var(--text2) !important; font-size:12px !important; letter-spacing:.06em; }
.aletheia input[type=text], .aletheia input[type=password], .aletheia select, .aletheia textarea {
  background:var(--ground) !important; color:var(--text) !important; border:1px solid var(--line) !important;
  border-radius:0 !important; height:34px !important; padding:0 10px !important; font-size:13px !important;
  box-shadow:none !important; outline:none !important; }
.aletheia input::placeholder, .aletheia textarea::placeholder { color:#5F656B !important; }
.aletheia input[type=text]:focus, .aletheia textarea:focus, .aletheia input[type=password]:focus,
.aletheia select:focus { border-color:var(--amber) !important; }
.aletheia textarea { height:64px !important; padding:8px 10px !important; resize:vertical; line-height:1.4; }
.aletheia input[type=checkbox] { accent-color:var(--amber); width:15px; height:15px; border-radius:0; }
.aletheia input[type=range] { accent-color:var(--amber); }
.aletheia button { background:var(--raised) !important; color:var(--text) !important;
  border:1px solid var(--line2) !important; border-radius:0 !important; height:34px !important;
  padding:0 14px !important; font-size:12px !important; font-weight:600 !important; letter-spacing:.1em !important;
  text-transform:uppercase; box-shadow:none !important; transition:background .12s ease, border-color .12s ease;
  width:auto !important; min-width:34px !important; flex:0 0 auto !important; white-space:nowrap !important;
  overflow:visible !important; outline:none !important; }
.aletheia button:focus { outline:none !important; }
.aletheia button:hover { background:#1C2024 !important; border-color:#4A5058 !important; }
.aletheia button:focus-visible { outline:1px solid var(--amber) !important; outline-offset:1px; }
.aletheia button.mod-info { background:var(--amber) !important; border-color:var(--amber) !important; color:#1A1205 !important;
  font-weight:700 !important; }
.aletheia button.mod-info:hover { background:var(--amber2) !important; border-color:var(--amber2) !important; }
.aletheia button.mod-danger { background:transparent !important; color:var(--rust) !important;
  border-color:var(--rustline) !important; font-family:var(--mono) !important; letter-spacing:.04em !important; }
.aletheia button.mod-danger:hover { background:#1E0F0B !important; }
.aletheia button:disabled { opacity:.4; cursor:not-allowed; }
.aletheia button.mod-danger:disabled { opacity:1; color:#EC8442 !important; border-color:#5A4318 !important; cursor:default; }
.aletheia button.al-circle-on { background:var(--rust) !important; border-color:var(--rust) !important; color:#1A0805 !important; }
/* segmented mode switch and view tabs */
.aletheia .al-seg { border:1px solid var(--line); gap:0; width:fit-content; }
.aletheia .al-seg button { background:transparent !important; border:none !important; border-right:1px solid var(--line) !important;
  height:32px !important; color:var(--text2) !important; font-weight:500 !important; }
.aletheia .al-seg button:last-child { border-right:none !important; }
.aletheia .al-seg button.al-active { background:var(--amberbg) !important; color:var(--amber) !important; font-weight:700 !important; }
.aletheia .al-tabs { border-bottom:1px solid var(--line); gap:0; margin:8px 0 0; }
.aletheia .al-tabs button, .aletheia .al-tabs button.mod-info { background:transparent !important; border:none !important;
  color:var(--text2) !important; height:38px !important; font-weight:500 !important; }
.aletheia .al-tabs button.mod-info { color:var(--text) !important; box-shadow:inset 0 -2px 0 var(--amber) !important;
  font-weight:700 !important; }
/* header, progress strip, panels, section labels */
.aletheia .al-header { background:var(--panel); border-bottom:1px solid var(--line); padding:8px 16px; gap:18px;
  align-items:center; flex-wrap:wrap; }
.aletheia .al-body { padding:0 16px; }
.aletheia .al-panel { background:var(--panel); border:1px solid var(--line); border-radius:0; padding:14px 16px; margin:12px 0; }
.al-sec { font-family:'IBM Plex Mono', monospace; font-size:10px; letter-spacing:.22em; color:#7C8288; margin:2px 0 8px;
  text-transform:uppercase; }
.al-help { font-family:'IBM Plex Sans', sans-serif; font-size:12px; line-height:1.5; color:#A3A8AE; padding:6px 10px; }
.al-brand { display:flex; align-items:center; gap:12px; }
.al-brand img { display:block; }
.al-word { font-family:'IBM Plex Sans Condensed', sans-serif; font-weight:700; font-size:17px; letter-spacing:.36em; color:#EDE9E0; }
.al-tag { font-family:'IBM Plex Mono', monospace; font-size:9px; letter-spacing:.22em; color:#7C8288; margin-top:2px; }
.al-svc { display:flex; gap:14px; flex-wrap:wrap; font-family:'IBM Plex Mono', monospace; font-size:11px; color:#A3A8AE; }
.al-pipe { display:flex; flex-wrap:wrap; background:#0C0E10; border-bottom:1px solid #23272C; }
.al-pipe .s { display:flex; align-items:center; gap:10px; padding:0 16px; min-height:44px; border-right:1px solid #1B1E22; }
.al-pipe .s.on { background:#15120A; box-shadow:inset 0 -2px 0 #EC8442; }
.al-pipe .m { font-family:'IBM Plex Mono', monospace; font-size:11px; }
.al-pipe .n { font-family:'IBM Plex Sans Condensed', sans-serif; font-weight:600; font-size:12px; letter-spacing:.12em; }
.al-pipe .t { font-family:'IBM Plex Mono', monospace; font-size:10px; color:#7C8288; }
.al-pipe .s.on .m { animation:alPulse 1.2s ease-in-out infinite; }
@keyframes alPulse { 0%, 100% { opacity:1; } 50% { opacity:.3; } }
.aletheia .widget-html-content { color:var(--text); font-size:13px; }
/* result cards */
.al-cards { display:grid; grid-template-columns:repeat(auto-fit, minmax(340px, 1fr)); gap:10px; margin:12px 0; }
.al-card { background:#0F1113; border:1px solid #23272C; padding:14px 16px; font-family:'IBM Plex Sans', sans-serif; font-size:13px; line-height:1.55;
  color:#E6E2D8; animation:alIn .3s ease both; }
.al-card.wide { grid-column:1 / -1; }
.al-card h4 { margin:0 0 8px; font-family:'IBM Plex Mono', monospace; font-size:10px; letter-spacing:.22em; color:#7C8288;
  font-weight:500; text-transform:uppercase; }
.al-title { font-family:'IBM Plex Sans Condensed', sans-serif; font-size:22px; font-weight:600; letter-spacing:.02em;
  color:#F2EEE5; margin-bottom:8px; }
.al-badge { display:inline-block; padding:3px 9px; font-family:'IBM Plex Mono', monospace; font-size:11px;
  letter-spacing:.08em; margin:0 8px 8px 0; border-radius:0 !important; }
.al-muted { color:#A3A8AE; }
.aletheia select option, .aletheia select optgroup { background:#15181B !important; color:#E6E2D8 !important; }
.aletheia table, .aletheia thead, .aletheia tbody, .aletheia tr, .aletheia th, .aletheia td {
  background:transparent !important; border-color:#23272C !important; }
.aletheia tr:nth-child(odd), .aletheia tr:hover { background:transparent !important; }
.aletheia .aladin-input-text, .aletheia .aladin-location input { background:#0F1113 !important; color:#E6E2D8 !important;
  border:1px solid #33383F !important; height:auto !important; padding:4px 8px !important; font-size:12px !important;
  border-radius:0 !important; }
.aletheia .aladin-location-copy, .aletheia .aladin-btn { background:#0F1113 !important; color:#E6E2D8 !important;
  border-color:#33383F !important; height:auto !important; border-radius:0 !important; }
.aletheia ::-webkit-scrollbar { width:8px; height:8px; }
.aletheia ::-webkit-scrollbar-track { background:#0A0B0C; }
.aletheia ::-webkit-scrollbar-thumb { background:#33383F; }
.aletheia canvas:not(.metal-fx-canvas) { border-radius:0; }
.aletheia img { border-radius:0 !important; }
.aletheia .al-status .widget-html-content { display:inline-block; background:#0F1113; border:1px solid #23272C;
  border-left:2px solid #7C8288; padding:7px 12px; color:#CFCAC0; font-family:'IBM Plex Mono', monospace !important;
  font-size:12px; }
.aletheia .al-status .widget-html-content:empty { display:none; }
/* progress: 24 amber segments */
.al-prog { display:flex; align-items:center; gap:12px; margin-left:12px; }
.al-segs { display:grid; grid-template-columns:repeat(24, 9px); gap:3px; }
.al-segs i { height:6px; background:#1B1E22; display:block; }
.al-segs i.f { background:#EC8442; }
.al-segs i.f.last { animation:alPulse 1s ease-in-out infinite; }
.al-pct { font-family:'IBM Plex Mono', monospace; font-size:12px; color:#EC8442; min-width:40px; }
.al-loader { position:relative; width:34px; height:34px; flex:none; perspective:300px; }
.al-loader img { width:34px; height:33px; animation:alTilt 3s ease-in-out infinite; }
@keyframes alTilt { 0%, 100% { transform:rotateY(-22deg); opacity:.55; } 50% { transform:rotateY(22deg); opacity:1; } }
@keyframes alIn { from { opacity:0; transform:translateY(4px); } to { opacity:1; transform:none; } }
@media (prefers-reduced-motion: reduce) { .aletheia * { animation:none !important; transition:none !important; } }
</style>"""

VERDICT_BADGE = {   # known-object verdict -> (plain words, colour)
    "KNOWN PN": ("Already known: planetary nebula", "#EC8442"),
    "KNOWN CANDIDATE": ("Already listed as a candidate", "#EC8442"),
    "PREVIOUSLY REJECTED": ("Listed, but not as a PN", "#A3A8AE"),
    "EXTRAGALACTIC PN": ("PN in another galaxy", "#A3A8AE"),
    "INSIDE EXTERNAL GALAXY": ("Inside another galaxy", "#A3A8AE"),
    "NO MATCH": ("Possible new candidate: not in any catalogue checked", "#8CC084"),
}


def known_level(k):
    """(level, words, line) of the known-object check. known = red, maybe = yellow, new = green, none = grey.
    Session 49: green has to be earned. Any concern (nothing visible in your picture, a known remnant or H II region close
    by, the Magellanic Clouds, a service that did not answer) makes it yellow or grey."""
    v = str(k.get("verdict", ""))
    best = xm.identify(k)[0]
    off = " (from the lists on this computer)" if k.get("offline") else ""
    if v.startswith("NOT CHECKED"):
        return "none", "Not checked", "The catalogues did not answer. Press Analyse to try again"
    if v in ("KNOWN PN", "EXTRAGALACTIC PN"):
        return "known", "Known nebula", (best or "Already catalogued") + off
    if v in ("KNOWN CANDIDATE", "PREVIOUSLY REJECTED"):
        return "maybe", "Listed candidate" if v == "KNOWN CANDIDATE" else "Listed, not a PN", (best or "Already listed") + off
    same = k.get("is_object")                          # Session 49: the catalogued remnant or H II region itself
    if same:
        return "known", "Known " + {"supernova remnant": "remnant"}.get(same["kind"], "nebula"), f"{same['name']}, {same['kind']}" + off
    if v == "INSIDE EXTERNAL GALAXY":
        return "maybe", "Inside a galaxy", "The position lies in another galaxy" + off
    near = xm.nearest_known(k)
    if near:
        return "maybe", f"Near {near['name']}", near["text"] + off
    if v != "NO MATCH":
        return "none", v.title(), ""
    why = xm.concerns(k, k.get("size_arcmin"))
    if why:
        return "none" if k.get("seen") == "not seen" else "maybe", why[0][0], why[0][1]
    return "new", "Not catalogued", "In none of the catalogues checked: a possible new candidate"


def _esc(t):
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _emblem_uri(base, rgb=(243, 243, 243), name="emblem.png"):
    """Session 28: your emblem (config/brand) tinted one colour (white in the header, bone on the loading
    screen), as a data URI. None when the brand files are not there."""
    import base64
    import io
    f = Path(base) / "config" / "brand" / name
    if not f.exists():
        return None
    try:
        from PIL import Image
        im = Image.open(f).convert("RGBA")
        out = Image.new("RGBA", im.size, tuple(rgb) + (255,))
        out.putalpha(im.split()[3])
        buf = io.BytesIO()
        out.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return "data:image/png;base64," + base64.b64encode(f.read_bytes()).decode()


def logo_html(base):
    """Session 28 header lockup: white emblem, ALETHEIA in wide capitals, and the line beneath."""
    uri = _emblem_uri(base)
    mark = (f"<img src='{uri}' alt='Aletheia emblem' style='width:34px;height:auto'>" if uri else
            "<svg width='30' height='30' viewBox='0 0 30 30' aria-hidden='true'><circle cx='15' cy='15' r='11' "
            "fill='none' stroke='#EC8442' stroke-width='2'/><circle cx='15' cy='15' r='2' fill='#EC8442'/></svg>")
    return (f"<div class='al-brand'>{mark}<div><div class='al-word'>ALETHEIA</div>"
            "<div class='al-tag'>NEBULA DISCOVERY SOFTWARE</div></div></div>")


def progress_html(a, b, step=""):
    """Session 28: 24 amber segments filling to b per cent (the last filled one pulses), and the percentage."""
    b = max(0.0, min(100.0, b))
    n = int(round(b / 100.0 * 24))
    segs = "".join("<i class='f last'></i>" if k == n - 1 and b < 100 else ("<i class='f'></i>" if k < n else "<i></i>")
                   for k in range(24))
    return f"<div class='al-prog'><div class='al-segs'>{segs}</div><span class='al-pct'>{b:.0f}%</span></div>"


def loader_html(base):
    """Session 28: your emblem turning slowly in 3D while Aletheia works."""
    uri = _emblem_uri(base)
    if not uri:
        return ""
    return f"<div class='al-loader'><img src='{uri}' alt=''></div>"


SPLASH_CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+Condensed:wght@600;700&display=swap');
.al-splash { position:relative; background:#0A0B0C; color:#E6E2D8; min-height:420px; display:flex; flex-direction:column;
  align-items:center; justify-content:center; gap:30px; overflow:hidden; padding:44px 16px 10px; border:1px solid #23272C;
  border-bottom:none; }
.al-splashbox, .al-splashbox > .widget-html, .al-splashbox .widget-html-content { margin:0 !important; padding:0 !important;
  gap:0 !important; line-height:normal !important; }
.al-bootwrap { background:#0A0B0C; border:1px solid #23272C; border-top:none; padding:6px 16px 34px; display:flex;
  justify-content:center; position:relative; }
.al-splash .stars { position:absolute; inset:-40px; animation:alDrift 40s linear infinite alternate; }
.al-splash .stars i { position:absolute; background:#E6E2D8; border-radius:50%; display:block; }
.al-splash .corner { position:absolute; font-family:'IBM Plex Mono', monospace; font-size:10px; letter-spacing:.2em; color:#5A6066; }
.al-splash .stage { perspective:900px; display:flex; flex-direction:column; align-items:center; animation:alSIn 1.6s ease-out both; }
.al-splash .logo { position:relative; width:260px; height:260px; transform-style:preserve-3d; animation:alSTilt 9s ease-in-out infinite; }
.al-splash .logo img { position:absolute; inset:0; width:260px; height:260px; }
.al-splash .logo img.front { transform:translateZ(28px); }
.al-splash .logo img.back { opacity:.22; filter:blur(1px); }
.al-splash .floor { width:200px; height:16px; margin-top:4px; border-radius:50%;
  background:radial-gradient(ellipse at center, rgba(236,132,66,0.22), rgba(236,132,66,0) 70%); animation:alSFloor 9s ease-in-out infinite; }
@keyframes alSIn { from { opacity:0; filter:blur(8px); } to { opacity:1; filter:none; } }
@keyframes alSTilt { 0%, 100% { transform:rotateY(-16deg) rotateX(6deg); } 50% { transform:rotateY(16deg) rotateX(-3deg); } }
@keyframes alSFloor { 0%, 100% { transform:scaleX(.82); opacity:.55; } 50% { transform:scaleX(1); opacity:.8; } }
@keyframes alDrift { from { transform:translate3d(0,0,0); } to { transform:translate3d(-80px,0,0); } }
@keyframes alSBlink { 0%, 49% { opacity:1; } 50%, 100% { opacity:0; } }
@keyframes alSLine { from { opacity:0; transform:translateY(4px); } to { opacity:1; transform:none; } }
@keyframes alSPulse { 0%, 100% { opacity:1; } 50% { opacity:.3; } }
.al-boot { width:min(520px, 100%); display:flex; flex-direction:column; gap:14px; font-family:'IBM Plex Mono', monospace; }
.al-boot .segs { display:grid; grid-template-columns:repeat(24, minmax(0, 1fr)); gap:3px; }
.al-boot .segs i { height:6px; background:#1B1E22; display:block; }
.al-boot .segs i.f { background:#EC8442; }
.al-boot ol { list-style:none; margin:0; padding:0; font-size:12px; line-height:2; color:#A3A8AE; }
.al-boot li { display:flex; justify-content:space-between; gap:16px; animation:alSLine .4s ease-out both; }
.al-boot li .run { color:#EC8442; animation:alSPulse 1.2s ease-in-out infinite; }
.al-boot .cur { font-size:12px; color:#EC8442; letter-spacing:.12em; }
.al-boot .cur span { animation:alSBlink 1s steps(1) infinite; }
@media (prefers-reduced-motion: reduce) { .al-splash *, .al-boot * { animation:none !important; } }
</style>"""


def splash_logo_html(base, version=""):
    """Session 28 loading screen, top part (drawn once, so its animation is not restarted by the updates):
    your full logo tilting slowly in 3D over a drifting star field."""
    import random
    rnd = random.Random(7)
    stars = "".join(
        f"<i style='left:{rnd.uniform(0, 100):.2f}%;top:{rnd.uniform(0, 100):.2f}%;width:{s}px;height:{s}px;"
        f"opacity:{rnd.uniform(0.12, 0.5 if s > 1 else 0.4):.2f}'></i>"
        for s in (2 if rnd.random() > 0.88 else 1 for _ in range(70)))
    front, back = _emblem_uri(base, (237, 233, 224), "full.png"), _emblem_uri(base, (140, 146, 156), "full.png")
    logo = (f"<div class='logo'><img class='back' src='{back}' alt=''><img class='front' src='{front}' "
            "alt='Aletheia, nebula discovery software'></div>" if front else
            "<div class='al-word' style='font-size:34px'>ALETHEIA</div>")
    import datetime as _dt
    return (SPLASH_CSS + f"<div class='al-splash' role='status'><div class='stars' aria-hidden='true'>{stars}</div>"
            f"<div class='corner' style='left:20px;top:16px'>ALETHEIA {version} · {_dt.datetime.utcnow():%H:%M:%S} UTC</div>"
            "<div class='corner' style='right:20px;top:16px'>FREE AND OPEN SOURCE</div>"
            f"<div class='stage'>{logo}<div class='floor' aria-hidden='true'></div></div></div>")


def splash_lines_html(lines, frac, detail="", seconds=None):
    """Session 28 loading screen, lower part: the real start-up steps as they happen, and the segment bar.
    lines: (text, state) with state 'run', 'ok', 'skip' or a short note. Session 28b: under the running step,
    what it is doing right now and how long it has been running, so a slow step never looks frozen."""
    n = int(round(max(0.0, min(1.0, frac)) * 24))
    segs = "".join("<i class='f'></i>" if k < n else "<i></i>" for k in range(24))
    rows = []
    for text, state in lines:
        if state == "run":
            right = f"<span class='run'>{'' if seconds is None else f'{seconds:.0f} s '}…</span>"
        elif state == "ok":
            right = "<span style='color:#8CC084'>OK</span>"
        elif state == "skip":
            right = "<span style='color:#7C8288'>SKIPPED</span>"
        else:
            right = f"<span style='color:#EC8442'>{_esc(state)}</span>"
        rows.append(f"<li><span>{_esc(text)}</span>{right}</li>")
        if state == "run" and detail:
            rows.append("<li style='animation:none;color:#7C8288;font-size:11px;line-height:1.5;padding:0 0 4px 14px'>"
                        f"<span>{_esc(' '.join(str(detail).split())[:110])}</span></li>")
    done = frac >= 1.0
    return (SPLASH_CSS + "<div class='al-bootwrap'><div class='al-boot'>"
            f"<div class='segs' aria-hidden='true'>{segs}</div><ol>{''.join(rows)}</ol>"
            f"<div class='cur'>{'WORKSPACE READY' if done else 'PREPARING WORKSPACE'}<span>_</span></div></div>"
            "<div style='position:absolute;right:20px;bottom:12px;font-family:IBM Plex Mono,monospace;font-size:10px;"
            "letter-spacing:.2em;color:#5A6066'>ALL FINDINGS ARE CANDIDATES UNTIL CONFIRMED</div></div>")


def services_html(base, key_ok, engine_ok, drive_ok, library_ok=False):
    """Session 28 header: what Aletheia can use right now (Session 29: and whether the sky library is there)."""
    def dot(ok, label, off="#E5484D"):
        return f"<span><span style='color:{'#8CC084' if ok else off}'>●</span> {label}</span>"
    return ("<div class='al-svc'>" + dot(engine_ok, "ENGINE") + dot(key_ok, "NOVA KEY") + dot(drive_ok, "DRIVE")
            + dot(library_ok, "LIBRARY", "#5A6066") + "</div>")


PIPE_STEPS = ("SOLVE", "KNOWN CHECK", "SURVEYS", "MEASURE", "COMPARE", "STARS + EMISSION", "PACK")


def pipeline_html(states):
    """Session 28 progress strip. states: {step: (state, note)} with state 'done', 'on', 'todo' or 'fail'.
    Inline styles, so it looks the same wherever it is drawn."""
    out = []
    for k, name in enumerate(PIPE_STEPS, 1):
        st, note = states.get(name, ("todo", ""))
        mark = {"done": "✓", "on": "●", "fail": "✕"}.get(st, f"{k:02d}")
        mc = {"done": "#8CC084", "on": "#EC8442", "fail": "#E5484D"}.get(st, "#5A6066")
        fg = "#7C8288" if st == "todo" else ("#E5484D" if st == "fail" else "#E6E2D8")
        on = st == "on"
        out.append(
            f"<div style='display:flex;flex-direction:row;align-items:baseline;gap:10px;padding:8px 16px 6px;min-height:32px;"
            f"border-right:1px solid #1B1E22;{'background:#15120A;box-shadow:inset 0 -2px 0 #EC8442;' if on else ''}'>"
            f"<span style=\"font-family:'IBM Plex Mono',monospace;font-size:11px;color:{mc};"
            f"{'animation:alPulse 1.2s ease-in-out infinite;' if on else ''}\">{mark}</span>"
            "<span style='display:flex;flex-direction:column;line-height:1.25'>"
            f"<span style=\"font-family:'IBM Plex Sans Condensed',sans-serif;font-weight:600;font-size:12px;"
            f"letter-spacing:.12em;color:{fg}\">{name}</span>"
            f"<span style=\"font-family:'IBM Plex Mono',monospace;font-size:10px;color:#7C8288\">{_esc(note) or '&nbsp;'}</span>"
            "</span></div>")
    return ("<div style='display:flex;flex-direction:row;flex-wrap:wrap;background:#0C0E10;border-bottom:1px solid #23272C'>"
            + "".join(out) + "</div>")


def _plain_error(text):
    """Session 33: a raw network error becomes a line that names the problem and the recovery."""
    t = str(text)
    low = t.lower()
    if any(k in low for k in ("httpsconnectionpool", "max retries", "capabilities endpoint", "unable to access",
                              "connection refused", "timed out", "name or service not known")):
        head = t.split(":")[0] if ":" in t else "Check"
        return f"{head}: catalogues not reachable (CDS down or no internet). Press Analyse to try again."
    return t


def result_cards_html(r, fov, auto, note, card_html, cspn_part):
    """The verdict panel. Session 48: one glass card with a neon edge says known (red), listed or close to something
    known (yellow), not catalogued (green) or not checked (grey); then short, separate cards for the rest."""
    d, k = r["desc"], r["known"]
    title = xm.identify(k, r["official"])[0]
    level, word, line = known_level(k)
    lines = summary_lines(r)
    alike = [x for x in lines if x.startswith(("Imposter flags", "Variable stars"))]
    ident = [_plain_error(x) for x in lines if x not in alike]
    near = None if title else xm.nearest_known(k)
    if near and level == "maybe":                      # Session 19b: outside, but close to a known nebula
        ident = [f"Nearest known object: {near['text']}"] + ([xm.quote_entry(near["entry"])] if near["entry"] else []) + ident
    same, why = k.get("is_object") if not title else None, xm.concerns(k, k.get("size_arcmin")) if level in ("maybe", "none") and not title else []
    head = (title or (same or {}).get("name") or word) if level == "known" else title or word if level == "maybe" and (title or near) else d["pn_g"]
    sub = (f"Known {same['kind']}" if same else {"known": "Already known", "maybe": why[0][0] if why and not near else word if near else "Already listed",
           "new": "Not in any catalogue", "none": why[0][0] if why else "Not checked yet"}[level])
    say = line if level == "none" or (level == "maybe" and (near or why)) else ("Possible new candidate. Check the evidence below." if level == "new" else "")
    ident = [x for x in ident if not (say and x == f"Caution: {say}")]

    def pairs(items):
        rows = []
        for x in items:
            a, sep, b = str(x).partition(": ")
            rows.append(f"<div class='vr'><span>{_esc(a)}</span><b>{_esc(b)}</b></div>" if sep and len(a) < 34 else
                        f"<div class='vr one'><b>{_esc(x)}</b></div>")
        return "".join(rows)
    ident = [str(x).replace("Known object check: NO MATCH", "Planetary nebula lists: no match", 1) for x in ident]
    short, more = ident[:3], ident[3:]
    cards = [
        f"<div class='al-card nvw'><div class='nv nv-{level}'><i></i><div><span class='nv-k'>{_esc(sub)}</span><b>{_esc(head)}</b></div></div>"
        + (f"<div class='nv-s'>{_esc(say)}</div>" if say else "") + "</div>",
        "<div class='al-card gc'><h4>Catalogues</h4>" + pairs(short)
        + (f"<details><summary>Show all details</summary>{pairs(more)}</details>" if more else "") + "</div>",
        f"<div class='al-card gc'><h4>Position</h4><div class='vr'><span>PN G</span><b>{d['pn_g']}</b></div>"
        f"<div class='vr'><span>RA, Dec</span><b class='n'>{d['ra_hms']} &nbsp;{d['dec_dms']}</b></div>"
        f"<div class='vr'><span>Galactic l, b</span><b class='n'>{d['l_deg']:.3f} &nbsp;{d['b_deg']:+.3f}</b></div>"
        f"<div class='vr'><span>Constellation</span><b>{d['constellation']}</b></div>"
        f"<details><summary>Search settings</summary><div class='al-muted'>cutout {fov:.1f}' · match zone {r['zone']:.1f}' · "
        f"search radius {r['search']:.1f}'{auto}</div></details></div>",
        "<div class='al-card gc'><h4>Evidence scorecard</h4>"
        + card_html.replace("<div style='margin-top:12px'><b>Evidence scorecard</b><br>", "<div>") + "</div>",
        "<div class='al-card gc'><h4>Central star</h4>"
        + cspn_part.replace("<div style='margin-top:12px'><b>White dwarf / central star</b> ", "<div class='al-muted'>")
        + "</div>",
        "<div class='al-card gc'><h4>Look-alikes</h4>" + (pairs(alike) or "<span class='al-muted'>not checked</span>")
        + (f"<details><summary>Surveys here</summary><div class='al-muted'>{_esc(note)}</div></details>" if note else "") + "</div>",
    ]
    return "<div class='al-cards'>" + "".join(cards) + "</div>"


def load_ranking(base):
    """Use the frozen ranking model and its tested accuracy if earlier sessions saved them."""
    import json
    global RANK_ACCURACY
    cfg = Path(base) / "config"
    try:
        f = cfg / "rank_model.json"
        cs.RANK_MODEL = json.loads(f.read_text()) if f.exists() else None
        f = cfg / "ranking_accuracy.json"
        RANK_ACCURACY = json.loads(f.read_text()) if f.exists() else None
    except Exception:
        cs.RANK_MODEL, RANK_ACCURACY = None, None
    sc.load_benchmark(base)   # Session 30


DEFAULT_ON = ("dss2_red", "dss2_col", "ps_col", "iphas_ha", "vphas_ha", "shs_ha", "diff", "allwise_w3", "galex_nuv")


try:   # Session 29b: astropy's harmless "WCS has more axes than the image" notes no longer fill the screen
    import logging as _logging
    import warnings as _warnings
    from astropy.wcs import FITSFixedWarning as _FFW
    _warnings.filterwarnings("ignore", category=_FFW)
    _logging.getLogger("astroquery").setLevel(_logging.ERROR)
    from astropy import log as _alog
    _alog.setLevel("ERROR")
except Exception:
    pass

_IN_POLL = {"on": False}   # Session 27e: True while the screen listens for Stop during a solve


def html_escape(t):
    import html
    return html.escape(str(t))


class AletheiaApp:
    """First working interface (Colab), Session 8c. Two views:
    Grid    - every ticked survey side by side (Adjust jumps to Inspect); switched by two buttons
    Inspect - one large image with its own levels, smoothing and muting right beside it,
              a thumbnail strip underneath, and previous/next buttons. No scrolling back and forth."""

    BIG, THUMB = 520, 120

    def __init__(self, base, own=None, registry=None, fetcher=None, gaia_getter=None, workers=8,
                 coverage_lister=None):
        import ipywidgets as W
        self.W, self.base, self.own, self.workers = W, Path(base), own or [], workers
        self.registry = registry or pn.resolve_surveys()
        self.fetcher, self.gaia_getter = fetcher, gaia_getter or gaia_for_field
        self.result = self.panel = self.diffs = self.gaia = self.covered = self.card = None
        self.coverage_lister = coverage_lister
        self.fov, self.items, self.settings, self.cache, self.active = 6.0, {}, {}, {}, None
        self.grid_imgs, self.thumbs, self._last = {}, {}, None
        self._busy = self._batch = False
        self._step_now, self.mine_cmp_n = None, None   # Session 28: progress strip
        try:   # Session 29: the local sky library, if it was copied to this computer at start-up
            import aletheia_library as _lib
            _lib.use(self._lib_dirs()[0] / _lib.DB_NAME)
        except Exception:
            pass
        import threading
        self._job_lock, self._job_running = threading.Lock(), False
        load_ranking(self.base)
        hl.set_base(self.base)   # Session 18: every problem is written to results/problems.log
        xm.load_extra(self.base / "data" / "planetarynebulae_net.csv")
        try:   # Session 34: your private HASH copy, if you added one
            xm.load_hash(self.base / "data" / "hash_pn.csv")
        except Exception as exc:
            hl.log_problem("reading data/hash_pn.csv", exc)
        lay = W.Layout
        # --- search row
        self.pos = W.Text(placeholder="Position, any format: 01 16 44.66 +60 00 52.7", layout=lay(width="420px"))
        self.size = W.Text(placeholder="object size, arcmin (optional)", layout=lay(width="230px"))
        self.cut = W.Text(placeholder="cutout size, arcmin (blank = auto)", layout=lay(width="230px"))
        self.zone = W.Text(placeholder="match zone override, arcmin", layout=lay(width="230px"))
        self.go = W.Button(description="Analyse field", button_style="info", layout=lay(width="140px"))
        self.bar = W.HTML()                       # Session 21b: smooth bar with percentage (progress_html)
        self.loader = W.HTML()                    # Session 21b: your emblem while Aletheia works
        self._pct, self._loader_html = 0.0, loader_html(self.base)
        self.status = W.HTML()
        self.status.add_class("al-status")
        self.summary = W.HTML()
        # --- your own image (Session 17)
        self.health_btn = W.Button(description="Health check", layout=lay(width="120px"),
                                   tooltip="Test every part of Aletheia on known objects (about 1 minute)")
        self.mine_btn = W.Button(description="Your image", layout=lay(width="140px"),
                                 tooltip="Plate solve your own image, read RA/Dec under the mouse, click to analyse")
        self.mine_files = W.Dropdown(options=[], description="Image", layout=lay(width="420px"))
        self.mine_refresh = W.Button(description="Refresh list", layout=lay(width="110px"))
        self.mine_paths = {}
        self.mine_uploader = W.Output()
        self.mine_auto = W.Checkbox(value=True, indent=False, layout=lay(width="620px"),
                                    description="Search the catalogues and surveys automatically where I click the image")
        self.mine_solve = W.Button(description="Plate solve", layout=lay(width="130px"))
        # Session 27c: Stop, shown while a plate solve or Run everything is working
        self.mine_stop = W.Button(description="Stop", button_style="danger", layout=lay(width="80px", display="none"),
                                  tooltip="Stop the plate solve now")
        self._stop_req, self._poll_ctx, self._in_job, self._in_poll = False, None, False, False
        import threading as _th      # Session 47: one job at a time, and the one that waits for it
        self._next_lock, self._next, self._worker_on, self._worker_files = _th.Lock(), None, False, []
        self._worker_name, self._job_live, self._job_id, self._job_word = "", False, 0, "Running"
        self._poll_off, self._kept_threads = False, []
        self.mine_hint = W.Text(placeholder="Optional: rough position (object name or RA Dec) makes solving faster",
                                layout=lay(width="420px"),
                                tooltip="With a rough position the image is solved in seconds, here in Colab")
        self.mine_width = W.Text(placeholder="Optional: image width, e.g. 1.2 deg or 45'", layout=lay(width="260px"),
                                 tooltip="The width of the whole picture. With it, a picture with no position "
                                         "solves offline (ASTAP) in one try instead of eight")
        self.mine_points, self.mine_known, self.mine_sol, self.mine_circle = [], [], None, None
        # Session 24: measure the nebula at your click (or inside your circle)
        self.mine_measure_btn = W.Button(description="Measure the nebula", layout=lay(width="170px"),
                                         tooltip="Centre, size and angle of the nebula you clicked or circled")
        self.mine_meas, self.mine_meas_out = None, W.Output()
        # Session 25: your image against the surveys (blink, fade, difference)
        self.mine_cmp_btn = W.Button(description="Compare with surveys", layout=lay(width="180px"),
                                     tooltip="Blink, fade and difference your image against the survey images")
        self.mine_cmp_out = W.Output()
        # Session 29c: compare your whole image (default) or only the analysed spot / your circle
        self.mine_cmp_up = W.Dropdown(options=[("Blink upscale: off", 1), ("Blink upscale x2 (nebula-safe)", 2),
                                               ("Blink upscale x3 (nebula-safe)", 3), ("Blink upscale x4 (nebula-safe)", 4)],
                                      value=1, layout=lay(width="230px"),
                                      tooltip="Enlarges Blink from your full-resolution pixels with clamped cubic "
                                              "interpolation: smoother, but no new detail, no sharpening, no AI")
        self.mine_cmp_mode = W.Dropdown(options=[("Compare: whole image", "field"), ("Compare: around the target", "target"),
                                                 ("Compare: the circle I drew", "area")],
                                        value="field", layout=lay(width="230px"))
        self._field_panel = None
        # Session 26: star removal and emission maps of your image (viewing aids only)
        self.mine_neb_btn = W.Button(description="Stars and emission", layout=lay(width="170px"),
                                     tooltip="Your image with stars removed, and red (H-alpha) and blue-green "
                                             "([O III]) emission maps. Viewing aids only")
        self.mine_neb_out, self.mine_neb = W.Output(), None
        # Session 29e: the whole picture (default) or only around the target; star removal kept per image
        self.mine_neb_mode = W.Dropdown(options=[("Stars and emission: whole image", "field"),
                                                 ("Stars and emission: around the target", "target")],
                                        value="field", layout=lay(width="270px"))
        self._neb_job = None
        # Session 27: everything in one go, ending with one summary card
        self.mine_all_btn = W.Button(description="Run everything", button_style="info", layout=lay(width="150px"),
                                     tooltip="Plate solve, measure, analyse, compare with surveys, stars and emission, "
                                             "candidate report and submission pack, then one summary")
        self.mine_all_out, self.last_pack = W.Output(), None
        self.mine_find_say = W.Output()      # results that arrive later: writing them into mine_find_out would redraw the whole view
        self.mine_find_out, self.mine_finds, self._find_proc, self._find_id, self._find_sol = W.Output(), None, None, 0, None
        self.mine_rec_out, self._rec_run, self._rec_all, self._find_page = W.Output(), None, False, None      # Session 53
        self.web = False   # Session 22: True in the web edition (no Drive, no Colab; files offered as downloads)
        self.mine_status = W.HTML()
        self.mine_out = W.Output()
        # Session 28: numbered sections, plain help lines, one amber action (Run everything)
        self.mine = W.VBox([W.HTML("<div class='al-sec'>01 · Source</div><div class='al-help' style='padding:0 0 8px'>"
                                   "Add an image from your computer (any size; saved in My Drive &gt; Aletheia &gt; "
                                   "uploads), or put it in that folder and press Refresh list. FITS, TIFF, JPG, PNG."
                                   "</div>"),
                            self.mine_uploader,
                            W.HBox([self.mine_files, self.mine_refresh], layout=lay(flex_flow="row wrap", gap="8px")),
                            W.HBox([self.mine_hint, self.mine_width, self.mine_solve, self.mine_stop],
                                   layout=lay(flex_flow="row wrap", gap="8px", margin="6px 0 0")),
                            self.mine_auto,
                            W.HTML("<div class='al-sec' style='margin-top:14px'>02 · On the target</div>"),
                            W.HBox([self.mine_all_btn, self.mine_measure_btn, self.mine_cmp_btn, self.mine_cmp_mode,
                                    self.mine_neb_btn, self.mine_neb_mode],
                                   layout=lay(flex_flow="row wrap", gap="8px")),
                            W.HTML("<div class='al-help'>Click the nebula on your image (or draw a circle round it), "
                                   "then Run everything, or one tool at a time. A past discovery named in the file "
                                   "name needs no click.</div>"),
                            self.mine_status, self.mine_all_out, self.mine_meas_out, self.mine_cmp_out,
                            self.mine_neb_out, self.mine_out])
        self.mine.layout.display = "none"
        # --- inspect view
        self.pick = W.Dropdown(options=[], description="Image", layout=lay(width="330px"))
        self.prev = W.Button(description="◀", layout=lay(width="40px"))
        self.next = W.Button(description="▶", layout=lay(width="40px"))
        self.big = W.Image(value=placeholder_png(self.BIG, "Analyse a field to see images here"), format="png",
                           layout=lay(width=f"{self.BIG}px", height=f"{self.BIG}px"))
        self.big_note = W.HTML()
        self.black = W.FloatSlider(value=2, min=0, max=8, step=0.25, description="Black point",
                                   continuous_update=True, style={"description_width": "80px"}, layout=lay(width="300px"))
        self.white = W.FloatSlider(value=10, min=2, max=60, step=0.5, description="White point",
                                   continuous_update=True, style={"description_width": "80px"}, layout=lay(width="300px"))
        self.smooth = W.Dropdown(options=[("No smoothing", "none"), ("Bin 2x2", "bin2"), ("Bin 4x4", "bin4"),
                                          ("Gaussian 1.5 px", "gauss")], value="none", description="Smoothing",
                                 style={"description_width": "80px"}, layout=lay(width="300px"))
        self.muting = W.Dropdown(options=[("Stars: original", "off"), ("Stars: Gentle mute", "gentle"),
                                          ("Stars: Strong mute", "strong")], value="off", description="Stars",
                                 style={"description_width": "80px"}, layout=lay(width="260px"))
        self.mute_info = W.Button(description="i", tooltip="About star muting", layout=lay(width="32px"))
        self.hist = W.Image(value=placeholder_png(HIST_W, "", HIST_H), format="png",
                            layout=lay(width=f"{HIST_W}px", height=f"{HIST_H}px"))
        self.apply_all = W.Button(description="Apply to all images", layout=lay(width="170px"))
        self.reset = W.Button(description="Reset image", layout=lay(width="120px"))
        self.about = W.HTML(layout=lay(width="300px"))
        self.hires_btn = W.Button(description="High resolution (zoom)", button_style="info",
                                  layout=lay(width="200px"))
        self.hires_out = W.Output()
        controls = W.VBox([self.black, self.white, self.hist, self.smooth, W.HBox([self.muting, self.mute_info]),
                           W.HBox([self.apply_all, self.reset]), self.hires_btn, self.about],
                          layout=lay(padding="0 0 0 12px"))
        self.strip = W.HBox(layout=lay(overflow_x="auto", width="900px", padding="6px 0"))
        self.inspect = W.VBox([W.HBox([self.pick, self.prev, self.next]),
                               W.HBox([W.VBox([self.big, self.big_note]), controls]), self.strip, self.hires_out])
        # --- grid view
        self.grid = W.GridBox(children=[W.HTML("<div class='al-empty'><b>Survey grid</b><br>Every survey you chose, side by side at the "
                                               "same scale and centre. Analyse a field (or solve your image and click "
                                               "the nebula) to fill it.</div>")],
                              layout=lay(grid_template_columns="repeat(auto-fill, minmax(230px, 1fr))", grid_gap="12px 12px"))
        self.grid.add_class("al-grid")
        # view switch: two plain buttons (Colab does not always draw Tab widgets)
        self.live_btn = W.Button(description="Live sky", button_style="info", layout=lay(width="110px"),
                                 tooltip="Full-resolution surveys streamed from CDS, adjusted live in the browser")
        self.grid_btn = W.Button(description="Grid view", layout=lay(width="110px"))
        self.insp_btn = W.Button(description="Processing", layout=lay(width="110px"),
                                 tooltip="Star muting, binning, H-alpha minus r, high-resolution download")
        self.live_out = W.Output()
        self.live = W.VBox([self.live_out])
        self.inspect.layout.display = "none"
        self.grid.layout.display = "none"
        # --- sidebar
        self.boxes, rows = {}, []
        entries = [(r["key"], r["label"], r["group"]) for r in self.registry] + [("diff", "H-alpha minus r", "H-alpha")]
        for g in pn.GROUPS:
            group_items = [e for e in entries if e[2] == g]
            if not group_items:
                continue
            rows.append(W.HTML(f"<div style='margin-top:8px;color:#A3A8AE;font-family:monospace;font-size:11px;"
                               f"letter-spacing:.12em'>{g.upper()}</div>"))
            for key, label, _ in group_items:
                cb = W.Checkbox(value=key in DEFAULT_ON, description=label, indent=False, layout=lay(width="215px"))
                ib = W.Button(description="i", tooltip=f"About {label}", layout=lay(width="30px", min_width="30px"))
                ib.on_click(self._safe(lambda _b, k=key, lab=label: self._show_info(k, lab)))
                cb.observe(self._safe(lambda _c: self._rebuild()), names="value")
                self.boxes[key] = cb
                rows.append(W.HBox([cb, ib], layout=lay(flex_flow="row nowrap", align_items="center")))
        self.show_all = W.Button(description="Show all", layout=lay(width="90px"))
        self.clear = W.Button(description="Clear", layout=lay(width="70px"))
        self.download = W.Button(description="Download cutouts (zip)", layout=lay(width="190px"))
        self.report_btn = W.Button(description="Candidate report (PDF)", layout=lay(width="190px"),
                                   tooltip="Summary, finding chart, survey overview and credits in one PDF")
        self.show_marks = W.Checkbox(value=True, description="Mark central-star candidates", indent=False,
                                     layout=lay(width="230px"))
        self.table_btn = W.Button(description="Show full star table", layout=lay(width="170px"))
        self.star_btn = W.Button(description="Central star window", layout=lay(width="180px"),
                                 tooltip="Temperature, distance, HR diagram and spectrum of the central-star candidates")
        self.sc_pick = W.Dropdown(options=[], layout=lay(width="520px"))
        self.sc_close = W.Button(description="Close", layout=lay(width="90px"))
        self.sc_body = W.HTML()
        self.sc_title = W.HTML()
        self.sc_pick.layout.flex = "0 0 auto"
        self.sc_body.layout.flex = "0 0 auto"
        self.sc_box = W.VBox([W.HBox([self.sc_title, W.HTML(layout=lay(flex="1 1 auto")), self.sc_close],
                                     layout=lay(align_items="center", flex="0 0 auto", min_height="44px")),
                              self.sc_pick, self.sc_body], layout=lay(display="none"))
        self.sc_box.add_class("al-sc-modal")
        self._sc_result, self._sc_busy = None, False
        # Session 23: discovery dossier and submission pack
        self.pack_btn = W.Button(description="Submission pack", layout=lay(width="160px"),
                                 tooltip="Dossier, draft emails, report and survey images in one zip (nothing is sent)")
        _st = ds.load_settings(base)
        self.pack_fields = {
            "discoverers": W.Text(value=_st["discoverers"], placeholder="Discoverers, e.g. U. Mishra, S. Mohan",
                                  layout=lay(width="330px")),
            "name": W.Text(value=_st["name"], placeholder="Proposed name (optional), e.g. MoMi 3",
                           layout=lay(width="330px")),
            "email": W.Text(value=_st["email"], placeholder="Your email (for the signature, optional)",
                            layout=lay(width="330px")),
            "telescope": W.Text(value=_st["telescope"], placeholder="Discovery image: telescope, camera, hours, filters",
                                layout=lay(width="330px")),
            "notes": W.Textarea(value=_st["notes"], placeholder="Notes for the dossier (optional)",
                                layout=lay(width="672px", height="60px")),
        }
        self.pack_make = W.Button(description="Make the pack", button_style="info", layout=lay(width="140px"))
        f = self.pack_fields
        self.pack_box = W.VBox([W.HTML("<div class='al-muted' style='font-size:12px;margin:6px 0'>The pack holds a "
                                       "dossier, draft emails for Pascal (planetarynebulae.net) and the HASH team, the "
                                       "report and the survey images. Nothing is sent. These details are remembered."
                                       "</div>"),
                                W.HBox([f["discoverers"], f["name"]], layout=lay(flex_flow="row wrap")),
                                W.HBox([f["email"], f["telescope"]], layout=lay(flex_flow="row wrap")),
                                f["notes"], self.pack_make],
                               layout=lay(display="none"))
        self.table = W.HTML(layout=lay(display="none"))
        self.info = W.HTML()
        self.sidebar = W.VBox([W.HBox([self.show_all, self.clear])] + rows,
                              layout=lay(width="270px", min_width="270px", padding="0 12px 0 0"))
        # --- wiring (every handler is wrapped so an error shows instead of freezing)
        self.go.on_click(self._safe(lambda _b: self._background(self.run, self.go, "Analysing...")))
        self.black.observe(self._safe(lambda _c: self._levels_changed()), names="value")
        self.white.observe(self._safe(lambda _c: self._levels_changed()), names="value")
        self.smooth.observe(self._safe(lambda _c: self._processing_changed()), names="value")
        self.muting.observe(self._safe(lambda _c: self._processing_changed()), names="value")
        self.pick.observe(self._safe(lambda _c: self._picked()), names="value")
        self.prev.on_click(self._safe(lambda _b: self._step(-1)))
        self.next.on_click(self._safe(lambda _b: self._step(1)))
        self.apply_all.on_click(self._safe(lambda _b: self._apply_all()))
        self.reset.on_click(self._safe(lambda _b: self._reset()))
        self.show_all.on_click(self._safe(lambda _b: self._set_all(True)))
        self.clear.on_click(self._safe(lambda _b: self._set_all(False)))
        self.mute_info.on_click(self._safe(lambda _b: self._set_info("Star muting", MUTING_INFO)))
        self.download.on_click(self._safe(lambda _b: self._download()))
        self.report_btn.on_click(self._safe(lambda _b: self._report()))
        self.pack_btn.on_click(self._safe(lambda _b: self._toggle_pack()))
        self.pack_make.on_click(self._safe(lambda _b: self._pack()))
        self.hires_btn.on_click(self._safe(lambda _b: self._background(self._hires, self.hires_btn,
                                                                         "Downloading...")))
        self.live_btn.on_click(self._safe(lambda _b: self._view("live")))
        self.grid_btn.on_click(self._safe(lambda _b: self._view("grid")))
        self.insp_btn.on_click(self._safe(lambda _b: self._view("inspect")))
        # --- Session 19 layout: header, two modes (Search a position | Your image), one status line, results
        header = W.HTML(logo_html(self.base))
        self.mode_search = W.Button(description="Search a position", layout=lay(width="170px"),
                                    tooltip="Type RA/Dec in any format")
        self.mode_search.add_class("al-active")
        self.mine_btn.description, self.mine_btn.layout.width = "Your image", "170px"
        self.more_btn = W.Button(description="More options", layout=lay(width="130px"),
                                 tooltip="Cutout size and match zone (normally automatic)")
        self.options = W.HBox([self.cut, self.zone])
        self.options.layout.display = "none"
        self.mode_bar = W.HBox([self.mode_search, self.mine_btn])
        self.mode_bar.add_class("al-seg")
        # Session 32: the central-star window, from a typed position (quick, Gaia only) or from the results
        self.gaia_btn = W.Button(description="Central star (Gaia)", layout=lay(width="170px"),
                                 tooltip="Look for the central star at this position with Gaia only (fast; uses "
                                         "your PixInsight Gaia files when installed) and open the star window")
        self.search_panel = W.VBox([W.HBox([self.pos, self.size, self.go]), W.HBox([self.more_btn, self.gaia_btn]),
                                    self.options])
        self.search_panel.add_class("al-panel")
        self.mine.add_class("al-panel")
        # Session 28 header: logo, mode switch, what Aletheia can use, health check; the progress strip below
        self.services = W.HTML(self._services())
        # Session 29: the local sky library (build or update it; one step per catalogue, kept in your Drive)
        self.lib_btn = W.Button(description="Sky library", tooltip="Copy the catalogues Aletheia checks into your "
                                "Drive once, so checks still work in seconds when CDS is slow or down")
        self.lib_btn.on_click(self._safe(lambda _b: self._background(self._build_library, self.lib_btn,
                                                                     "Building...")))
        head_row = W.HBox([header, self.mode_bar, W.HTML(layout=lay(flex="1 1 auto")), self.services,
                           self.lib_btn, self.health_btn])
        head_row.add_class("al-header")
        self.pipe = W.HTML(pipeline_html({}))
        self.top_body = W.VBox([self.search_panel, self.mine,
                                W.HBox([self.loader, self.status, self.bar],
                                       layout=lay(align_items="center", min_height="50px", gap="10px"))])
        self.top_body.add_class("al-body")
        top = W.VBox([head_row, self.pipe, self.top_body])
        self.mode_search.on_click(self._safe(lambda _b: self._mode("search")))
        self.mine_btn.on_click(self._safe(lambda _b: self._mode("image")))
        self.more_btn.on_click(self._safe(lambda _b: self._toggle_options()))
        self.health_btn.on_click(self._safe(lambda _b: self._background(self._health, self.health_btn, "Checking...")))
        self.mine_refresh.on_click(self._safe(lambda _b: self._mine_list()))
        # Session 43: the long jobs run in a worker thread, so every other click (views, tabs, Stop, Night,
        # Blink) is answered at once while they work
        self.mine_solve.on_click(self._threaded(self._mine_run, "Plate solve"))
        self.mine_stop.on_click(lambda _b: self._request_stop())
        self.mine_measure_btn.on_click(self._threaded(self._mine_measure, "Measure"))
        self.mine_cmp_btn.on_click(self._threaded(self._mine_compare, "Compare"))
        self.mine_neb_btn.on_click(self._threaded(self._mine_starless, "Stars and emission"))
        self.mine_all_btn.on_click(self._threaded(self._full_run, "Run everything"))
        # Session 44b: changing the Blink upscale redraws Blink at once when one is on screen
        self.mine_cmp_up.observe(lambda ch: self._threaded(self._mine_compare, "Compare")()
                                 if getattr(self, "mine_cmp_n", 0) else None, names="value")
        def in_thread(fn, name):   # Session 43: a click on the image starts its analysis without blocking the page
            import threading

            def go(*a, **k):
                threading.Thread(target=lambda: fn(*a, **k), daemon=True, name=f"aletheia-{name}").start()
            return go
        def queued(fn, name):   # Session 44: a click on the image waits its turn like every other job
            def go(*a, **k):
                self._threaded(lambda: fn(*a, **k), name)()
            return go
        self.mine_files.observe(self._picture_state, names="value")      # Session 47
        self.callbacks = {"aletheia.pick": queued(self._logged(self._mine_picked, "your image: click"), "Analyse click"),
                          "aletheia.chunk": self._logged(self._mine_chunk, "your image: upload"),
                          "aletheia.circle": in_thread(self._logged(self._mine_circle, "your image: circle"), "circle"),
                          "aletheia.find": queued(self._logged(self._find_open, "your image: find"), "Analyse find"),
                          "aletheia.palette": self._logged(self._find_start, "your image: palette"),
                          "aletheia.record": in_thread(self._logged(self._record_call, "discovery record"), "record")}
        try:   # a click on your solved image sends its position back here (Colab; the web edition uses a bridge)
            from google.colab import output as _colab_output
            _colab_output.register_callback("aletheia.pick", self._logged(self._mine_picked, "your image: click"))
            _colab_output.register_callback("aletheia.chunk", self._logged(self._mine_chunk, "your image: upload"))
            _colab_output.register_callback("aletheia.circle", self._logged(self._mine_circle, "your image: circle"))
        except Exception:
            pass
        self.show_marks.observe(self._safe(lambda _c: self._rebuild()), names="value")
        self.table_btn.on_click(self._safe(lambda _b: self._toggle_table()))
        self.star_btn.on_click(self._safe(lambda _b: self._background(lambda: self._open_starcard(self.result),
                                                                      self.star_btn, "Opening...")))
        self.gaia_btn.on_click(self._safe(lambda _b: self._background(self._gaia_only, self.gaia_btn, "Searching...")))
        self.sc_close.on_click(self._safe(lambda _b: setattr(self.sc_box.layout, "display", "none")))
        self.sc_pick.observe(self._safe(lambda _c: self._sc_render()), names="value")
        self.surveys_btn = W.Button(description="Surveys", layout=lay(width="130px"),
                                    tooltip="Choose which surveys to show (the usual ones are already ticked)")
        self.surveys_btn.on_click(self._safe(lambda _b: self._toggle_surveys()))
        self.sidebar.layout.display = "none"
        self.sidebar.add_class("al-panel")
        self.view_tabs = W.HBox([self.live_btn, self.grid_btn, self.insp_btn, self.surveys_btn],
                                layout=lay(flex_flow="row wrap"))
        self.view_tabs.add_class("al-tabs")
        self.main = W.VBox([self.summary,
                            self.view_tabs,
                            W.HBox([self.report_btn, self.pack_btn, self.download, self.table_btn, self.star_btn,
                                    self.show_marks],
                                   layout=lay(flex_flow="row wrap", align_items="center")),
                            self.pack_box, self.table, self.info, self.live, self.grid, self.inspect],
                           layout=lay(flex="1 1 auto"))
        body = W.HBox([self.sidebar, self.main])
        body.add_class("al-body")
        self.ui = W.VBox([W.HTML(APP_CSS + stc.STYLE), top, body, self.sc_box])
        self.ui.add_class("aletheia")
        self._surveys_label()
        self.summary.value = ("<div class='al-cards'><div class='al-card wide al-muted'>Type a position above (any format) "
                              "and press Analyse field, or choose Your image to plate solve one of your own pictures. "
                              "Results appear here as cards.</div></div>")

    # ----------------------------------------------------------------- helpers
    def _safe(self, fn):
        def wrapped(*a, **k):
            if self._in_poll:   # Session 27e: pressed while a plate solve runs: ignored, never run inside it
                return None
            try:
                return fn(*a, **k)
            except Exception as exc:  # show the problem instead of silently freezing
                self._batch = False
                hl.log_problem("interface", exc)
                self.status.value = f"<span style='color:#EC8442'>Problem: {type(exc).__name__}: " \
                                    f"{' '.join(str(exc).split())[:140]}</span>"
            finally:          # Session 28: the progress strip shows what is there now
                if not self._busy:
                    self._step_now = None
                self._pipe_refresh()
        return wrapped

    def _set_progress(self, pct, step=""):
        pct = max(self._pct, float(pct))           # never runs backwards
        self.bar.value = progress_html(self._pct, pct, step)
        self._pct = pct

    def _health_step(self, message):
        self.status.value = "&nbsp;" + message
        try:   # "health check 7/20: ..." -> 35%
            i, n = message.split(":")[0].split()[-1].split("/")
            self._set_progress(100 * (int(i) - 1) / int(n), message.split(":", 1)[1].strip(" ."))
        except Exception:
            pass

    def _working(self, on):
        """Show or hide the turning emblem and the progress bar (and refresh the progress strip)."""
        self.loader.value = self._loader_html if on else ""
        if on:
            self._pct = 0.0
        else:
            self.bar.value = ""
        self._pipe_refresh()

    def _services(self):
        import importlib.util
        try:
            key = bool(self._api_key())
        except Exception:
            key = False
        engine = importlib.util.find_spec("astrometry") is not None
        drive = str(self.base.resolve()).startswith("/content/drive")
        import aletheia_library as lib
        return services_html(self.base, key, engine, drive, lib.has("known") and lib.has("simbad_pn"))

    def _now(self, step):
        """Session 28: marks the step that is running on the progress strip."""
        self._step_now = step
        self._pipe_refresh()

    def _pipe_refresh(self):
        """Session 28: the progress strip, read from what is actually there (never from what was planned)."""
        if not hasattr(self, "pipe"):
            return
        try:
            now, st = getattr(self, "_step_now", None), {}
            sol = getattr(self, "mine_sol", None)
            if sol is not None:
                how = ("local" if "this computer" in str(sol.get("method", "")) else
                       "online" if str(sol.get("method", "")).startswith("astrometry.net") else "saved")
                st["SOLVE"] = ("done", f"{sol.get('seconds') or 0:.0f} s · {how}")
            r = getattr(self, "result", None)
            if r is not None:
                level, word, _l = known_level(r["known"])      # Session 48: the same words as the verdict
                st["KNOWN CHECK"] = ("fail", "no answer") if level == "none" else ("done", word)
            panel = getattr(self, "panel", None) or {}
            if panel:
                ok = sum(1 for p_ in panel.values() if p_.get("status") == "ok")
                st["SURVEYS"] = ("done", f"{ok} of {len(panel)}")
            m = getattr(self, "mine_meas", None)
            if m is not None:
                st["MEASURE"] = ("done", f"{m['major10']:.0f}\" × {m['minor10']:.0f}\"")
            if getattr(self, "mine_cmp_n", None):
                st["COMPARE"] = ("done", f"{self.mine_cmp_n} surveys")
            if getattr(self, "mine_neb", None) is not None:
                st["STARS + EMISSION"] = ("done", "views ready")
            if getattr(self, "last_pack", None):
                st["PACK"] = ("done", "zip ready")
            for name in ({"ANALYSE": ("KNOWN CHECK", "SURVEYS")}.get(now, (now,)) if now else ()):
                st[name] = ("on", "running")
            self.pipe.value = pipeline_html(st)
        except Exception as exc:   # the strip must never break a job
            hl.log_problem("progress strip", exc)

    def _mode(self, which):
        """Search a position, or work on your own image: one panel at a time (Session 19)."""
        image = which == "image"
        self.search_panel.layout.display = "none" if image else "flex"
        if image and self.mine.layout.display == "none":
            self._mine_toggle()            # shows the panel, the uploader and the file list
        elif not image:
            self.mine.layout.display = "none"
        for b, on in ((self.mine_btn, image), (self.mode_search, not image)):
            (b.add_class if on else b.remove_class)("al-active")

    def _toggle_options(self):
        show = self.options.layout.display == "none"
        self.options.layout.display = "flex" if show else "none"
        self.more_btn.description = "Fewer options" if show else "More options"

    def _surveys_label(self):
        n = sum(1 for cb in self.boxes.values() if cb.value)
        shown = self.sidebar.layout.display != "none"
        self.surveys_btn.description = f"Hide surveys" if shown else f"Surveys ({n} on)"

    def _toggle_surveys(self):
        self.sidebar.layout.display = "flex" if self.sidebar.layout.display == "none" else "none"
        self._surveys_label()

    @staticmethod
    def _logged(fn, where):
        """For calls coming from the browser: the problem is logged, then passed on to the page."""
        def wrapped(*a, **k):
            if _IN_POLL["on"]:   # Session 27e: a click on the page during a plate solve: ignored
                return None
            try:
                return fn(*a, **k)
            except Exception as exc:
                hl.log_problem(where, exc)
                raise
        return wrapped

    def _health(self):
        """Session 18: the built-in health check, results shown under the buttons and saved."""
        import sys
        if self._busy:
            self.status.value = "&nbsp;Busy with another job: please wait for it to finish"
            return
        self._busy = True
        self._working(True)
        try:
            mods = [m for m in sys.modules if m.startswith("aletheia_")]
            res, summ = hl.run_all(self.base, self.own, modules=mods,
                                   progress=self._health_step)
            path = hl.save(self.base, res, summ)
            self.info.value = hl.report_html(res, summ) + \
                f"<div style='font-family:monospace;font-size:11px;color:#6E6E73'>saved: Aletheia/results/health/{path.name}</div>"
            self.status.value = f"&nbsp;Health check: {summ}"
        finally:
            self._working(False)
            self._busy = False

    def show(self):
        from IPython.display import display
        display(self.ui)

    def _set_info(self, title, text):
        self.info.value = (f"<div style='border-left:2px solid #EC8442;padding:4px 10px;margin:6px 0;"
                           f"font-size:13px'><b>{title}</b><br>{text}</div>")

    def _show_info(self, key, label):
        short, more = SURVEY_INFO.get(key, ("", ""))
        self._set_info(label, f"{short}<br><span style='color:#6E6E73'>{more}</span>")

    @staticmethod
    def _num(text):
        try:
            v = float(str(text).strip())
            return v if v > 0 else None
        except ValueError:
            return None

    def _progress(self, done, total, label):
        self._set_progress(10 + 70 * done / max(1, total), f"{label} ({done}/{total})")
        self.status.value = f"&nbsp;Downloading surveys {done}/{total}: {label}"

    # ----------------------------------------------------------------- analysis
    def run(self):
        import time
        from concurrent.futures import ThreadPoolExecutor
        if self._busy:
            return
        size, cut, zone = self._num(self.size.value), self._num(self.cut.value), self._num(self.zone.value)
        try:
            coord = ac.parse_position(self.pos.value)
        except Exception as exc:
            self.status.value = f"<span style='color:#EC8442'>Could not read that position: {exc}</span>"
            return
        self._busy, t0 = True, time.time()
        self._now("ANALYSE")
        try:
            self.fov = cut or pn.field_of_view(size)
            self._working(True)
            self._set_progress(3, "starting")
            self.status.value = "&nbsp;Checking catalogues and downloading surveys at the same time..."
            self.cache, self.settings, self.active, self.gaia, self._last = {}, {}, None, None, None
            self.status.value = "&nbsp;Asking CDS which surveys cover this position..."
            self.covered = up.waited(lambda: pn.covering_ids(coord, self.fov / 60.0 / 2, self.coverage_lister), 300, "CDS survey list")
            job = self._job_id
            prog = lambda *a: self._progress(*a) if self._job_id == job else None   # a stopped job no longer draws
            self._set_progress(10, "survey footprints checked")
            self.panel = {}
            wanted = self._wanted_keys()
            pool = ThreadPoolExecutor(max_workers=2)
            try:
                fa = pool.submit(analyse, self.pos.value, size, self.own, zone)
                todo = [x for x in self.registry if x["key"] in wanted]
                self.panel.update(up.waited(lambda: pn.fetch_panel_parallel(coord, self.fov, todo, 400, self.fetcher,
                                                                            self.workers, prog), 900, "survey images"))
                # Session 44: a survey that failed to download (a busy server, a slow answer) is tried once more
                # before anything is called "not covered"
                again = [x for x in todo if str(self.panel.get(x["key"], {}).get("status", "")).startswith("error")]
                if again:
                    self.status.value = f"&nbsp;Trying {len(again)} survey download(s) once more..."
                    import aletheia_mirrors as mr
                    mr.other_cutouts()                 # Session 48: from the other machine
                    self.panel.update(up.waited(lambda: pn.fetch_panel_parallel(coord, self.fov, again, 400, self.fetcher,
                                                                                self.workers, prog), 900, "survey images"))
                self.status.value = "&nbsp;Images done; finishing catalogue checks..."
                self._set_progress(84, "catalogue checks")
                self.result = up.waited(fa.result, 900, "catalogue checks")
            finally:
                pool.shutdown(wait=False)
            self._set_progress(92, "evidence scorecard")
            self.diffs = pn.difference_images(self.panel)
            self._context(size)
            try:
                self.card = sc.build_scorecard(self.result, self.panel, self.diffs, self.fov)
                card_html = sc.scorecard_html(self.card)
                card_html = re.sub(r"NOT CHECKED \(Unable to access[^)<]*\)?", "not checked (catalogues not reachable)", card_html)
            except Exception as exc:  # the scorecard must never block the rest of the screen
                hl.log_problem("scorecard", exc)
                self.card, card_html = None, f"<br><span style='color:#EC8442'>Scorecard failed: {exc}</span>"
            note = self._coverage_text()
            self._sync_boxes()
            r = self.result
            auto = " (auto from object size)" if not zone else " (your override)"
            self.summary.value = result_cards_html(r, self.fov, auto, note, card_html, cspn_html(r))
            self.table.value = cspn_table_html(r)
            self._set_progress(100, "done")
            self.status.value = f"&nbsp;Done in {time.time() - t0:.0f} s."
            self._record_check()                       # Session 54
            self._live_ready = False
            self._rebuild()
            self._view("live")
        finally:
            self._working(False)
            self._busy = False

    # ----------------------------------------------------------------- images
    PAIRS = {"diff": ("iphas_ha", "iphas_r", "vphas_ha", "vphas_r", "shs_ha", "shs_sr")}

    def _covered(self, key):
        x = next((r for r in self.registry if r["key"] == key), None)
        if x is None or not x["hips_id"]:
            return False
        return self.covered is None or x["hips_id"] in self.covered

    def _wanted_keys(self):
        keys = set()
        for k, cb in self.boxes.items():
            if not cb.value:
                continue
            keys |= set(self.PAIRS.get(k, (k,)))
        return {k for k in keys if self._covered(k)}

    def _sync_boxes(self):
        """Grey out surveys with no data here; keep ticks only where an image exists or can be fetched."""
        self._batch = True
        for k, cb in self.boxes.items():
            if k == "diff":
                ok = bool(self.diffs) or any(self._covered(x) for x in self.PAIRS["diff"][::2])
            elif k in self.panel and self.panel[k]["status"] == "ok":
                ok = True
            else:   # Session 44: a failed download no longer unticks a survey; only a footprint with no data does
                ok = self._covered(k) and not (k in self.panel and self.panel[k]["status"] == "no coverage"
                                               and self.covered is None)
            cb.disabled = not ok
            if not ok and cb.value:
                cb.value = False
        self._batch = False

    def _coverage_text(self):
        names = {r["key"]: r["label"] for r in self.registry}
        failed = [names[k] for k in names if self._covered(k) and k in self.panel
                  and str(self.panel[k]["status"]).startswith("error")]
        have = [names[k] for k in names if self._covered(k) and names[k] not in failed
                and not (k in self.panel and self.panel[k]["status"] == "no coverage")]
        missing = [names[k] for k in names if names[k] not in have and names[k] not in failed]
        src = "CDS survey footprints" if self.covered is not None else "downloads so far"
        return (f"This field is covered by {len(have) + len(failed)} of {len(names)} surveys ({src}). "
                + (f"Not covered here: {', '.join(missing)}. " if missing else "")
                + (f"Covered, but the download did not arrive this time (the survey server was slow): "
                   f"{', '.join(failed)}; tick it again or analyse again to retry." if failed else ""))

    def _fetch_missing(self):
        """A survey was ticked after the analysis: download just what is now needed."""
        need = [k for k in self._wanted_keys() if k not in self.panel]
        if not need or self.result is None:
            return
        self.status.value = f"&nbsp;Downloading {len(need)} more survey(s)..."
        todo = [x for x in self.registry if x["key"] in need]
        self.panel.update(pn.fetch_panel_parallel(self.result["coord"], self.fov, todo, 400, self.fetcher,
                                                  self.workers, self._progress))
        self.diffs = pn.difference_images(self.panel)
        self.status.value = "&nbsp;Done."

    def _collect(self):
        out = {}
        for k, cb in self.boxes.items():
            if not cb.value or cb.disabled:
                continue
            if k != "diff" and (k not in self.panel or self.panel[k].get("data") is None):
                continue   # Session 44: a ticked survey whose download did not arrive has no picture to show
            if k == "diff":
                for name, dd in self.diffs.items():
                    out[f"diff:{name}"] = dict(dd, label=dd["label"], is_diff=True, group="H-alpha", kind="grey",
                                               info_key="diff")
            else:
                out[k] = dict(self.panel[k], is_diff=False, info_key=k)
        return out

    def _st(self, key):
        return self.settings.setdefault(key, dict(black=2.0, white=10.0, smooth="none", mute="off"))

    def _prepared(self, key):
        """Slow part, cached per (image, smoothing, muting): processed image, z image, histogram base."""
        st, item = self._st(key), self.items[key]
        ck = (key, st["smooth"], st["mute"])
        if ck not in self.cache:
            if st["mute"] == "strong" and self.gaia is None:
                self.status.value = "&nbsp;Fetching Gaia DR3 stars for Strong muting..."
                self.gaia = self.gaia_getter(self.result["coord"], self.fov)
                self.status.value = ""
            wcs = pn.grid_wcs(self.result["coord"], self.fov, 400)
            prot = pn.protect_radius_px(self.result["size"], self.fov, 400)
            work, note = prepare(item, st["smooth"], st["mute"], self.gaia, wcs, prot)
            z = normalise(work)
            self.cache[ck] = dict(work=work, z=z, note=note, hist=histogram_base(z))
        return self.cache[ck]

    def _png(self, key, size, highlight=False):
        st, item = self._st(key), self.items[key]
        c = self._prepared(key)
        img = c["work"] if c["z"] is None else levels_z(c["z"], st["black"], st["white"], item.get("is_diff"))
        ring = (self.result["size"] / self.fov) if self.result["size"] else None
        marks = cspn_marks(self.result, self.fov) if self.show_marks.value else None
        return to_png(img, ring, size=size, highlight=highlight, marks=marks)

    def _rebuild(self):
        """Ticked surveys changed (or a new field): rebuild grid, strip and image menu."""
        if self.panel is None or self._batch:
            return
        self._fetch_missing()
        self._sync_boxes()
        W = self.W
        self.items = self._collect()
        self.grid_imgs, self.thumbs, cells, strip = {}, {}, [], []
        for key, item in self.items.items():
            img = W.Image(value=self._png(key, 240), format="png", layout=W.Layout(width="240px", height="240px"))
            hint = self._prepared(key)["note"] or ("faint here: try Bin 2x2/4x4" if not item.get("is_diff")
                                                   and faint_hint(item, self.result["size"], self.fov) else "")
            adj = W.Button(description="Adjust", layout=W.Layout(width="80px"))
            adj.on_click(self._safe(lambda _b, k=key: self._open(k)))
            cells.append(W.VBox([W.HTML(f"<div style='font-family:monospace;font-size:12px'>{item['label']}</div>"),
                                 img, W.HBox([adj, W.HTML(f"<div style='color:#EC8442;font-family:monospace;"
                                                          f"font-size:10px'>{hint}</div>")])]))
            self.grid_imgs[key] = img
            th = W.Image(value=self._png(key, self.THUMB), format="png",
                         layout=W.Layout(width=f"{self.THUMB}px", height=f"{self.THUMB}px"))
            tb = W.Button(description=item["label"][:16], tooltip=item["label"],
                          layout=W.Layout(width=f"{self.THUMB}px"))
            tb.on_click(self._safe(lambda _b, k=key: self._activate(k)))
            self.thumbs[key] = th
            strip.append(W.VBox([th, tb], layout=W.Layout(min_width=f"{self.THUMB + 6}px")))
        if cells:       # Session 48: as many columns as needed to fit one screen
            cols = max(2, math.ceil(math.sqrt(1.35 * len(cells))))
            self.grid.layout.grid_template_columns = f"repeat({cols}, minmax(0, 1fr))"
        self.grid.children = cells or [W.HTML("<div class='al-empty'>No surveys chosen yet. Open Choose surveys "
                                              "(right) and tick a few, or press Show all.</div>")]
        self._live_ready = False  # ticks changed: Live sky must be redrawn when next shown
        if getattr(self, "current_view", None) == "live" and self.result is not None:
            self._render_live()
        self.strip.children = strip
        self._batch = True
        self.pick.options = [(it["label"], k) for k, it in self.items.items()]
        self._batch = False
        if self.items:
            self._activate(self.active if self.active in self.items else next(iter(self.items)))
        else:
            self.active = None

    NEW_PICTURE_JOBS = ("Plate solve", "Run everything")

    def _threaded(self, fn, name):
        """A click handler that runs fn in a worker thread (one at a time). Session 47: Solve or Run all on another
        picture than the one being worked on stops that job and starts on the new picture by itself. A second job
        on the same picture gets a clear notice at once instead of waiting silently."""
        def handler(_b=None):
            file = str(self.mine_files.value or "")
            with self._next_lock:
                running = self._worker_on
                if running:
                    cur, old = self._worker_name, self._worker_files
                    switch = name in self.NEW_PICTURE_JOBS and file and file not in old
                    if switch:
                        self._next = (fn, name, file)
                else:
                    self._worker_on = True
            if not running:
                self._start_job(fn, name, file)
            elif switch:
                first = old[0] if old else "the earlier picture"
                self._action_log(f"{name} on {file}: stopping {cur} on {first} first")
                self._request_stop()
                self.mine_status.value = f"&nbsp;Stopping {cur} on {html_escape(first)}, then starting on {html_escape(file)}..."
                self._hook("queue")
            else:
                self.mine_status.value = (f"&nbsp;{name} will be ready when {cur} finishes (or press Stop). "
                                          "Views, Blink, Night and the tabs work meanwhile.")
                self._notice(f"{cur} is still running on this picture. Press Stop first, or wait for it to finish.")
        return handler

    def _start_job(self, fn, name, file):
        import threading
        import time as _t
        import aletheia_index as ix
        self._worker_name, self._worker_files = name, [file]
        self._job_id += 1

        def timed():   # Session 44: every job is written with its time to Logs/actions_log.txt
            t0 = _t.time()
            if file in self.mine_paths and self.mine_files.value != file:
                self.mine_files.value = file       # the picture that was chosen when the button was pressed
            self._action_log(f"{name}: start ({file})")
            self._busy_flag(name)
            self._stop_req, self._job_live = False, True
            self._job_t0, self._job_shown, self._job_logged, self._job_word = t0, 0.0, t0, "Running"
            up.TICK = ix.TICK = self._tick
            self.mine_stop.description, self.mine_stop.disabled = "Stop", False
            self.mine_stop.layout.display = "inline-flex"
            stopped = False
            try:
                self._safe(lambda: fn())()
            except (up.StopRequested, KeyboardInterrupt):
                stopped = True
            finally:
                stopped = stopped or self._stop_req
                self._job_live = False
                up.TICK = ix.TICK = None
                self.mine_stop.layout.display = "none"
                with self._next_lock:
                    nxt, self._next = self._next, None
                    if nxt is None:
                        self._worker_on = False
                if stopped and nxt is None:
                    self.mine_status.value = f"&nbsp;{name} stopped. What was already finished stays on screen."
                if nxt is None:
                    self._busy_flag("")
                self._action_log(f"{name}: {'stopped' if stopped else 'end'} after {_t.time() - t0:.1f} s; "
                                 + " ".join(str(self.mine_status.value).replace("&nbsp;", " ").split())[:200])
                try:
                    self._picture_state()
                except Exception as exc:
                    hl.log_problem("your image: picture state", exc)
                if nxt is not None:
                    if self.mine_sol is not None and Path(self.mine_sol["path"]).name == Path(nxt[2]).name:
                        self._hook("failed")      # already solved: nothing to show a loading ring for
                    self._start_job(*nxt)
        self._worker = threading.Thread(target=timed, daemon=True, name=f"aletheia-{name}")
        self._worker.start()

    def _notice(self, text):
        """Session 47: a short message near the buttons, where it is seen."""
        fn = getattr(self, "_solve_hook", None)
        if fn is not None:
            try:
                fn("notice", text)
            except Exception as exc:
                hl.log_problem("notice", exc)

    def _picture_state(self, _c=None):
        """Session 47: the picture chosen in the list is the picture on screen. When it is not the solved one, it is
        shown as it is (not solved yet); the solved picture and its results are kept and come back when chosen again."""
        import threading
        fn = getattr(self, "_next_view", None)
        if fn is None or (_c is not None and threading.current_thread() is getattr(self, "_worker", None)):
            return
        name = str(self.mine_files.value or "")
        solved = Path(self.mine_sol["path"]).name if self.mine_sol is not None else None
        fn(name, None if (not name or solved == Path(name).name) else self.mine_paths.get(name), solved)

    def _background(self, job, button, busy_label):
        """Run a slow job while the cell is active (Colab only shows updates made this way).
        The button is greyed out at the moment of the click, so repeated clicks cannot pile up."""
        with self._job_lock:
            if self._job_running or self._busy:
                self.status.value = "&nbsp;Still working on the previous request..."
                return None
            self._job_running = True
        label = button.description
        button.disabled, button.description = True, busy_label

        def work():   # Session 43: in a worker thread, so the page keeps answering meanwhile
            try:
                self._safe(job)()
            finally:
                button.disabled, button.description = False, label
                self._job_running = False
        import threading
        threading.Thread(target=work, daemon=True, name=f"aletheia-{label}").start()
        return True

    # ----------------------------------------------------------------- Session 32: central-star window
    def _gaia_only(self):
        """Central-star search at the typed position without the full analysis (Gaia, plus the online
        catalogues when they answer), then the window."""
        text = (self.pos.value or "").strip()
        if not text and self.mine_sol is not None:   # Session 44d: your click, circle or named object
            tgt = self._full_target()
            if tgt is not None:
                d = ac.describe(ac.parse_position(f"{tgt[0]:.6f} {tgt[1]:+.6f}"))
                text = self.pos.value = self._pos_auto = f"{d['ra_hms']} {d['dec_dms']}"
                if tgt[2] and not (self.size.value or "").strip():
                    self.size.value = f"{2 * tgt[2]:.2f}"
        if not text:
            self.status.value = ("<span style='color:#EC8442'>&nbsp;Central star: click the nebula on your picture "
                                 "first, or type a position in Go to</span>")
            return
        try:
            coord = ac.parse_position(text)
        except Exception as exc:
            self.status.value = f"&nbsp;Could not read the position in Go to ({text[:40]}): {exc}"
            return
        size = self._num(self.size.value)
        self.status.value = "&nbsp;Looking for central-star candidates with Gaia..."
        cspn = cs.find_central_stars(coord, size)
        self._open_starcard(dict(coord=coord, size=size, cspn=cspn))

    def _open_starcard(self, result):
        if not result:
            self.status.value = "&nbsp;Analyse a field first, or use Central star (Gaia) next to More options."
            return
        stars = (result.get("cspn") or {}).get("stars", [])[:5]
        self._sc_result = result
        c = result["coord"]
        self.sc_title.value = (f"<span class='al-sc-h'>Central star · RA {c.ra.deg:.5f} Dec {c.dec.deg:+.5f}"
                               + (f" · nebula {result['size']:g}'" if result.get("size") else "") + "</span>")
        opts = []
        for st in stars:
            bits = [f"#{st['rank']}", f"{st['sep']:.1f}\" from centre"]
            if st.get("G") is not None:
                bits.append(f"G {st['G']:.2f}")
            if st.get("bp_rp") is not None:
                bits.append(f"BP-RP {st['bp_rp']:+.2f}")
            if st.get("cspn"):
                bits.append("catalogued CSPN")
            opts.append((" · ".join(bits), len(opts)))
        self._sc_busy = True
        try:
            self.sc_pick.options = opts or [("no candidates", 0)]
            self.sc_pick.value = 0
        finally:
            self._sc_busy = False
        self.sc_box.layout.display = "flex"
        self._sc_render()

    def _sc_render(self):
        if self._sc_busy or self._sc_result is None:
            return
        self.status.value = "&nbsp;Drawing the central-star window..."
        chosen = int(self.sc_pick.value or 0)
        # Session 32c: the window opens at once from Gaia on disk; the survey close-ups (internet) follow
        html, facts = stc.build(self._sc_result, chosen=chosen, closeups=False)
        self._sc_token = token = object()
        self.sc_body.value = html
        self.status.value = "&nbsp;Central-star window ready (close-up images loading)."
        if not facts:
            return
        import threading

        def load():
            b64, note = stc.closeup_for(facts[chosen], chosen=chosen)
            if getattr(self, "_sc_token", None) is token:
                self.sc_body.value = stc.with_closeup(self.sc_body.value, stc.closeup_block(b64, note))
                self.status.value = "&nbsp;Central-star window ready."
        threading.Thread(target=load, daemon=True).start()

    def _toggle_table(self):
        show = self.table.layout.display == "none"
        self.table.layout.display = "block" if show else "none"
        self.table_btn.description = "Hide full star table" if show else "Show full star table"

    def _view(self, which):
        self.current_view = which
        self.live.layout.display = "flex" if which == "live" else "none"
        self.grid.layout.display = "grid" if which == "grid" else "none"
        self.inspect.layout.display = "flex" if which == "inspect" else "none"
        for b, w in ((self.live_btn, "live"), (self.grid_btn, "grid"), (self.insp_btn, "inspect")):
            b.button_style = "info" if which == w else ""
        if which == "live" and self.result is not None and not getattr(self, "_live_ready", False):
            self._render_live()

    def _live_layers(self):
        layers = []
        for k, cb in self.boxes.items():
            if k == "diff" or not cb.value or cb.disabled:
                continue
            reg = next((r for r in self.registry if r["key"] == k), None)
            if not reg or not reg["hips_id"]:
                continue
            p = self.panel.get(k) or {}
            stats = survey_stats(p) if p.get("data") is not None and reg["kind"] == "grey" else None
            layers.append(dict(key=k, id=reg["hips_id"], label=reg["label"], fits=reg["kind"] == "grey",
                               colour=reg["kind"] == "colour", stats=stats))
        return layers

    def _render_live(self, start_key=None):
        """Streamed full-resolution view of the ticked surveys; all adjustments run in the browser."""
        import time
        from IPython.display import HTML, display
        layers = self._live_layers()
        self.live_out.clear_output(wait=True)
        with self.live_out:
            if not layers:
                display(HTML("<div class='al-empty'>Tick at least one survey under Choose surveys (right) (H-alpha "
                             "minus r is in the Processing view).</div>"))
                return
            start = next((i for i, L in enumerate(layers) if L["key"] == start_key), 0)
            stars = (self.result.get("cspn") or {}).get("stars", [])[:5] if self.show_marks.value else []
            marks = [dict(ra=float(s["coord"].ra.deg), dec=float(s["coord"].dec.deg), n=str(s["rank"])) for s in stars]
            uid = abs(hash((self.result["desc"]["pn_g"], time.time()))) % 10 ** 8
            display(HTML(live_viewer_html(uid, self.result["coord"], self.fov,
                                          [{k: v for k, v in L.items() if k != "key"} for L in layers], start,
                                          self.result["size"], marks)))
        self._live_ready = True

    def _open(self, key):
        """Adjust under a grid image: streamed surveys open in Live sky; H-alpha minus r in Processing."""
        if not key.startswith("diff:") and any(L["key"] == key for L in self._live_layers()):
            self._render_live(key)
            self._view("live")
        else:
            self._activate(key)
            self._view("inspect")

    def _activate(self, key):
        prev, self.active = self.active, key
        st = self._st(key)
        self._batch = True
        self.pick.value = key
        self.black.value, self.white.value = st["black"], st["white"]
        self.smooth.value, self.muting.value = st["smooth"], st["mute"]
        self._batch = False
        self._last = None
        self._draw_active(full=True)
        if prev in self.thumbs and prev != key:
            self.thumbs[prev].value = self._png(prev, self.THUMB)
        short, _ = SURVEY_INFO.get(self.items[key].get("info_key"), ("", ""))
        self.about.value = f"<div style='color:#A3A8AE;font-size:12px'>{short}</div>"

    def _draw_active(self, full=False):
        key = self.active
        if key not in self.items:
            return
        st = self._st(key)
        state = (key, st["black"], st["white"], st["smooth"], st["mute"])
        if state == self._last and not full:
            return  # queued slider events with the same value: skip the work
        self._last = state
        self.big.value = self._png(key, self.BIG, highlight=False)
        c = self._prepared(key)
        self.hist.value = histogram_png_fast(c["hist"], st["black"], st["white"])
        self.big_note.value = f"<div style='color:#EC8442;font-family:monospace;font-size:11px'>{c['note']}</div>"
        if full:
            self.thumbs[key].value = self._png(key, self.THUMB, highlight=True)
            self.grid_imgs[key].value = self._png(key, 240)

    def _levels_changed(self):
        if self._batch or self.active is None:
            return
        st = self._st(self.active)
        st["black"], st["white"] = self.black.value, self.white.value
        self._draw_active()

    def _processing_changed(self):
        if self._batch or self.active is None:
            return
        st = self._st(self.active)
        st["smooth"], st["mute"] = self.smooth.value, self.muting.value
        self._draw_active(full=True)

    def _picked(self):
        if not self._batch and self.pick.value and self.pick.value != self.active:
            self._activate(self.pick.value)

    def _step(self, d):
        keys = list(self.items)
        if keys and self.active in keys:
            self._activate(keys[(keys.index(self.active) + d) % len(keys)])

    def _hires(self):
        """Fetch the selected image near its native resolution, apply its settings, open the zoom viewer."""
        import time
        from astropy.io import fits
        key = self.active
        if key is None or self._busy:
            return
        self._busy = True
        try:
            self._hires_inner(key)
        finally:
            self._busy = False

    def _hires_inner(self, key):
        import time
        from astropy.io import fits
        item, st, r = self.items[key], self._st(key), self.result
        t0 = time.time()
        if key.startswith("diff:"):
            name = key.split(":", 1)[1]
            ha_key, r_key = {"IPHAS": ("iphas_ha", "iphas_r"), "VPHAS+": ("vphas_ha", "vphas_r"),
                             "SHS": ("shs_ha", "shs_sr")}[name]
            npx = hires_pixels(ha_key, self.fov)
        else:
            ha_key = r_key = None
            npx = hires_pixels(key, self.fov)
        self.status.value = f"&nbsp;Downloading {item['label']} at {npx} x {npx} pixels " \
                            f"({self.fov * 60 / npx:.2f}\"/px)..."
        wanted = [x for x in self.registry if x["key"] in ({ha_key, r_key} if ha_key else {key})]
        hp = pn.fetch_panel_parallel(r["coord"], self.fov, wanted, npx, self.fetcher, workers=2)
        if ha_key:
            dd = pn.difference_images(hp).get(name)
            if dd is None:
                self.status.value = "&nbsp;High-resolution H-alpha minus r not available here."
                return
            hi = dict(dd, label=dd["label"], is_diff=True, group="H-alpha", kind="grey")
        else:
            hi = dict(hp[key], is_diff=False)
            if hi["status"] != "ok":
                self.status.value = f"&nbsp;High-resolution {item['label']}: {hi['status']}"
                return
        wcs = pn.grid_wcs(r["coord"], self.fov, npx)
        if st["mute"] == "strong" and self.gaia is None:
            self.gaia = self.gaia_getter(r["coord"], self.fov)
        work, note = prepare(hi, st["smooth"], st["mute"], self.gaia, wcs,
                             pn.protect_radius_px(r["size"], self.fov, npx))
        z = normalise(work)
        img = work if z is None else levels_z(z, st["black"], st["white"], hi.get("is_diff"))
        ring = (r["size"] / self.fov) if r["size"] else None
        marks = cspn_marks(r, self.fov) if self.show_marks.value else None
        jpg = to_jpeg(img, ring, marks)
        folder = self.base / "results" / "highres"
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"{r['desc']['pn_g'].replace(' ', '')}_{item['label'].replace(' ', '_').replace('+', 'p')}_{npx}px"
        (folder / f"{stem}.jpg").write_bytes(jpg)
        if hi["data"].ndim == 2:
            hdu = fits.PrimaryHDU(np.asarray(hi["data"], dtype=np.float32), header=wcs.to_header())
            hdu.header["ALETHOBJ"] = (r["desc"]["pn_g"], "Aletheia field")
            hdu.header["SURVEY"] = (item["label"][:68], "Survey")
            hdu.writeto(folder / f"{stem}.fits", overwrite=True)
        from IPython.display import HTML, display
        uid = abs(hash((stem, time.time()))) % 10 ** 8
        self.hires_out.clear_output(wait=True)
        with self.hires_out:
            display(HTML(zoom_viewer_html(jpg, wcs, uid, f"{item['label']} · {npx} x {npx} px · "
                                                        f"{self.fov * 60 / npx:.2f}\"/pixel" +
                                          (f" · {note}" if note else ""))))
        ext = "fits and .jpg" if hi["data"].ndim == 2 else "jpg (colour surveys have no FITS)"
        self.status.value = f"&nbsp;High resolution ready in {time.time() - t0:.0f} s; saved to " \
                            f"Aletheia/results/highres/{stem}.{ext}"

    def _apply_all(self):
        if self.active is None:
            return
        src = dict(self._st(self.active))
        for k in self.items:
            self.settings[k] = dict(src)
            self.grid_imgs[k].value = self._png(k, 240)
            self.thumbs[k].value = self._png(k, self.THUMB, highlight=(k == self.active))

    def _reset(self):
        if self.active is None:
            return
        self.settings.pop(self.active, None)
        self._activate(self.active)

    def _set_all(self, value):
        self._batch = True
        for cb in self.boxes.values():
            if not cb.disabled:
                cb.value = value
        self._batch = False
        self._rebuild()

    # ----------------------------------------------------------------- download
    def _download(self):
        if self.panel is None:
            return
        r = self.result
        name = r["desc"]["pn_g"].replace(" ", "")
        folder = self.base / "results" / "cutouts" / f"{name}_{self.fov:.0f}arcmin"
        self._write_cutouts(folder)
        z = shutil.make_archive(str(folder), "zip", folder)
        where = self._export(z, "Cutouts")
        self.status.value = f"&nbsp;Saved {Path(z).name} in " + (where or "Aletheia/results/cutouts")
        if self.web:
            self._offer(z, "application/zip")
            return
        try:
            from google.colab import files
            files.download(z)
        except Exception:
            pass

    def _write_cutouts(self, folder):
        """Annotated PNG (and FITS) of every survey shown, plus a text summary. Returns the survey labels."""
        r = self.result
        name = r["desc"]["pn_g"].replace(" ", "")
        folder.mkdir(parents=True, exist_ok=True)
        done = []
        wcs = pn.grid_wcs(r["coord"], self.fov, 400)
        title = f"{r['desc']['pn_g']} · {self.fov:.1f}' field"
        self.status.value = "&nbsp;Writing annotated cutouts..."
        for p in self.panel.values():
            if p["status"] != "ok":
                continue
            stem = p["label"].replace(" ", "_").replace("+", "p")
            pn.make_annotated_png(p, wcs, folder / f"{stem}.png", f"{p['label']} · {title}", r["size"])
            done.append(p["label"])
            if p["kind"] == "grey":
                pn.save_grey_fits(p, wcs, folder / f"{stem}.fits", name)
        for k, d in self.diffs.items():
            pn.make_annotated_png(dict(d, fov=self.fov), wcs, folder / f"{k}_Halpha_minus_r.png",
                                  f"{d['label']} · {title}", r["size"], is_diff=True)
        cands = [cs.describe_star(st) for st in (r.get("cspn") or {}).get("stars", [])[:10]]
        (folder / "00_summary.txt").write_text("\n".join(summary_lines(r) + sc.scorecard_text(self.card) + ["", "Central star candidates:"] + cands)
                                               + "\n", encoding="utf-8")
        return done


    # ----------------------------------------------------------------- your own image (Session 17)
    def _uploads(self):
        d = self.base / "uploads"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _mine_toggle(self):
        show = self.mine.layout.display == "none"
        self.mine.layout.display = "flex" if show else "none"
        if show:
            if not getattr(self, "_uploader_shown", False):
                self._uploader_shown = True
                with self.mine_uploader:
                    from IPython.display import HTML, display
                    display(HTML(up.uploader_html(where=getattr(self, "upload_where", "a private folder on this server, deleted after a day"))
                                 if self.web else up.uploader_html()))
            self._mine_list()

    def _mine_list(self):
        """Images in Aletheia/uploads, and also loose ones in the Aletheia folder or at the top of My Drive."""
        places = [("uploads", self._uploads())] + ([] if self.web else [("Aletheia", self.base), ("My Drive", self.base.parent)])
        self.mine_paths = {}
        for label, folder in places:
            try:
                for p in sorted(folder.iterdir()):
                    if p.is_file() and p.suffix.lower() in up.IMAGE_TYPES:
                        self.mine_paths.setdefault(p.name if label == "uploads" else f"{label}/{p.name}", p)
            except OSError:
                continue
        self.mine_files.options = list(self.mine_paths)
        if self.mine_paths and self.mine_files.value not in self.mine_paths:
            self.mine_files.value = next(iter(self.mine_paths))   # never leave a list shown but nothing chosen
        self.mine_status.value = (f"&nbsp;{len(self.mine_paths)} image(s) found" if self.mine_paths else
                                  ("&nbsp;No images yet: drop one on the box above." if self.web else
                                   f"&nbsp;No images found in {self._uploads()} (or in Aletheia / My Drive). Drive can "
                                   "take a minute to show new files: press Refresh list again."))

    def _mine_chunk(self, name, i, n, b64):
        """Receives one piece of a file sent by the uploader (pieces arrive in order) and saves it to uploads."""
        import base64
        name = Path(str(name)).name
        if Path(name).suffix.lower() not in up.IMAGE_TYPES:
            self.mine_status.value = f"<span style='color:#EC8442'>&nbsp;{name}: not an image type Aletheia reads</span>"
            return "refused"
        part = self._uploads() / (name + ".part")
        with open(part, "wb" if int(i) == 0 else "ab") as fh:
            fh.write(base64.b64decode(b64))
        if int(i) == int(n) - 1:
            name = self._upload_name(part, name)
            part.replace(self._uploads() / name)
            self._mine_list()
            self.mine_files.value = name
            self.mine_status.value = f"&nbsp;Saved {name} in Aletheia/uploads: type a rough position, then press Plate solve"
        return "ok"

    def _upload_name(self, part, name):
        """Session 47: another picture with a name that is already used (download.png) gets its own name, so it is
        never mistaken for the earlier one; the same picture again keeps its name."""
        import filecmp
        old, k = self._uploads() / name, 1
        while old.exists() and not filecmp.cmp(part, old, shallow=False):
            k += 1
            old = self._uploads() / f"{Path(name).stem} ({k}){Path(name).suffix}"
        return old.name

    def _api_key(self):
        import os
        env = self.base / "config" / "aletheia.env"
        if env.exists():
            for line in env.read_text(encoding="utf-8").splitlines():
                if line.startswith("ASTROMETRY_NET_API_KEY="):
                    return line.split("=", 1)[1].strip()
        return os.environ.get("ASTROMETRY_NET_API_KEY") or None   # web edition: a server secret

    # ----------------------------------------------------------------- Session 33b: one folder for your results
    def _credit_line(self):
        """Session 35: the credit line for the solved image (photographer, link, permission), or ''."""
        try:
            import aletheia_credits as cr
            return cr.line(cr.get(self.base, Path(self.mine_sol["path"]).name)) if self.mine_sol else ""
        except Exception:
            return ""

    def _reports_dir(self):
        """Where finished reports, packs and cutouts are copied so you can find them in Windows:
        config/reports_folder.txt if set, else E:\\Document aletheia\\Reports when that drive folder exists."""
        cfg = self.base / "config" / "reports_folder.txt"
        try:
            if cfg.exists() and cfg.read_text().strip():
                return Path(cfg.read_text().strip())
        except Exception:
            pass
        home = Path("/mnt/e/Document aletheia")
        return home / "Reports" if home.exists() else None

    @staticmethod
    def _win_path(p):
        p = str(p)
        if p.startswith("/mnt/") and len(p) > 6 and p[6] in "/":
            return p[5].upper() + ":\\" + p[7:].replace("/", "\\")
        return p

    def _export(self, path, sub=""):
        """Copies a finished file into the reports folder. Returns the place to tell you (a Windows path when
        there is one), or None when there is no reports folder."""
        dest = self._reports_dir()
        if dest is None:
            return None
        try:
            d = dest / sub if sub else dest
            d.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, d / Path(path).name)      # (copy also sets Linux permissions, which drive E refuses)
            return self._win_path(d / Path(path).name)
        except Exception as exc:
            hl.log_problem("copying to the reports folder", exc)
            return None

    def _open_reports(self):
        dest = self._reports_dir()
        if dest is None:
            self.status.value = "&nbsp;Reports are kept in Aletheia/results (no reports folder on drive E)"
            return
        dest.mkdir(parents=True, exist_ok=True)
        try:
            import subprocess
            subprocess.Popen(["explorer.exe", self._win_path(dest)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass
        self.status.value = f"&nbsp;Your reports folder: {self._win_path(dest)}"

    def _offer(self, path, mime):
        """Web edition: the file appears as a download button (and starts downloading by itself)."""
        import base64
        p = Path(path)
        data = base64.b64encode(p.read_bytes()).decode()
        uid = abs(hash((str(p), p.stat().st_mtime))) % 10 ** 8
        self.info.value = (f"<div style='margin:10px 0'><a id='dl{uid}' download='{p.name}' "
                           f"href='data:{mime};base64,{data}' style='display:inline-block;padding:8px 16px;"
                           "border-radius:8px;background:#4B5057;color:#fff;text-decoration:none;font-weight:500'>"
                           f"Download {p.name}</a> <span class='al-muted' style='margin-left:8px'>"
                           f"{p.stat().st_size / 1e6:.1f} MB</span></div>")

    def _request_stop(self):
        self._stop_req = True
        self.mine_stop.description = "Stopping..."

    def _stoppable(self, on):
        """Session 28c: no more listening for clicks during a solve (the jupyter-ui-poll helper of 27c to 28b
        could stall a solve on Colab). Every step of a plate solve has its own time limit, so it always ends by
        itself; the button beside Plate solve now only shows the running seconds. Colab's own Interrupt
        (Runtime > Interrupt execution) still ends a solve cleanly. Each step is also written, with the time,
        to Aletheia/results/solve_log.txt, so a slow step can be found afterwards."""
        import time as _t
        import aletheia_index as ix
        if on:
            self._in_job, self._in_poll, self._poll_off = True, False, True
            if not self._job_live:          # Session 47: a Stop pressed just before the solve is not forgotten
                self._stop_req = False
            self._job_word = "Solving"
            self._job_t0, self._job_shown, self._job_logged = _t.time(), 0.0, _t.time()
            self._poll_ctx = None
            up.TICK = ix.TICK = self._tick
            self.mine_stop.description = "Solving 0 s"
            self.mine_stop.disabled = False      # Session 43: jobs run in a worker thread, so Stop works
            self.mine_stop.layout.display = "inline-flex"
            self._solve_log(f"start: {self.mine_files.value}")
        else:
            self._in_job, self._job_word = False, "Running"
            if self._job_live:              # Session 47: Run everything goes on: Stop stays there
                return
            up.TICK = ix.TICK = None
            self.mine_stop.layout.display = "none"
            self.mine_stop.disabled = False

    def _busy_flag(self, name):
        """Session 44: the page knows which job runs (data-busy on the workspace; used by the smoke test)."""
        try:
            ch = getattr(self, "_ws_chrome", None)
            if ch is not None:
                ch.send({"busy": name})
        except Exception:
            pass

    def _action_log(self, msg):
        """Session 44: one line per job (what, how long, how it ended) in results/actions_log.txt and Logs."""
        import re as _re
        import time as _t
        try:
            f = self.base / "results" / "actions_log.txt"
            f.parent.mkdir(parents=True, exist_ok=True)
            text = " ".join(_re.sub("<[^>]+>", " ", str(msg)).split())
            old = f.read_text(encoding="utf-8").splitlines(keepends=True)[-599:] if f.exists() else []
            f.write_text("".join(old) + f"{_t.strftime('%Y-%m-%d %H:%M:%S')}  {text[:300]}\n", encoding="utf-8")
            hl.mirror(f)
        except Exception:
            pass

    def _solve_log(self, msg):
        """Session 28c: one line per step in Aletheia/results/solve_log.txt (kept short: the last 400 lines)."""
        import re as _re
        import time as _t
        try:
            f = self.base / "results" / "solve_log.txt"
            f.parent.mkdir(parents=True, exist_ok=True)
            text = _re.sub("<[^>]+>", " ", str(msg)).replace("&nbsp;", " ")
            line = f"{_t.strftime('%Y-%m-%d %H:%M:%S')} +{_t.time() - getattr(self, '_job_t0', _t.time()):.0f}s  " \
                   f"{' '.join(text.split())[:240]}\n"
            old = f.read_text(encoding="utf-8").splitlines(keepends=True)[-399:] if f.exists() else []
            f.write_text("".join(old) + line, encoding="utf-8")
            hl.mirror(f)
        except Exception:
            pass

    def _release_poll(self, ctx):
        """Kept for older callers; nothing to release since Session 28c."""
        return None

    def _tick(self):
        """Session 28c: called often during long waits; shows the running seconds and notes in the solve log
        every 15 s that the solve is still alive (and with what it is busy)."""
        import time as _t
        now = _t.time()
        if now - self._job_shown > 1:
            self._job_shown = now
            self.mine_stop.description = "Stopping..." if self._stop_req else f"{self._job_word} {now - self._job_t0:.0f} s"
        if now - getattr(self, "_job_logged", now) > 15:
            self._job_logged = now
            if self._in_job:
                self._solve_log("still working: " + str(self.mine_status.value)[:160])
        if self._stop_req:
            raise up.StopRequested()

    def _hook(self, event, *a):
        """Session 45: tells the screen what the plate solve is doing (aletheia_glass); never stops a solve."""
        fn = getattr(self, "_solve_hook", None)
        if fn is None:
            return
        try:
            fn(event, *a)
        except Exception as exc:
            hl.log_problem(f"loading picture: {event}", exc)

    def _mine_run(self):
        if self._busy or not self.mine_files.value:
            return self._mine_run_now()
        before = self.mine_sol
        self._hook("start")
        try:
            self._mine_run_now()
        finally:
            ok = self.mine_sol is not None and self.mine_sol is not before
            self._picture_state()
            if ok:
                self._sec("picture")
            if ok or self._next is None:      # (a new picture is waiting: its loading ring stays)
                self._hook("solved" if ok else "failed")

    def _mine_run_now(self):
        self._now("SOLVE")
        if self._busy:
            self.mine_status.value = "&nbsp;Busy with another job: please wait for it to finish"
            return
        if not self.mine_files.value:
            self.mine_status.value = "<span style='color:#EC8442'>&nbsp;Choose an image first. The list is empty: put " \
                                     "your image in Aletheia/uploads in your Drive and press Refresh list.</span>"
            return
        import time
        file = str(self.mine_files.value)     # Session 47: kept for the whole solve, whatever is chosen meanwhile
        self._busy = True
        self._working(True)
        self._stoppable(True)
        try:
            def say(m):
                self.mine_status.value = "&nbsp;" + m
                self._solve_log(m)
                self._tick()
            hint = getattr(self, "_hint_override", None) or self._hint_coord(say)
            if hint is None and not (self.mine_hint.value or "").strip():   # Session 23b: the file name may say it
                hint = self._hint_from_filename(file, say)
            sol = up.plate_solve(self.mine_paths.get(file, self._uploads() / file),
                                 self._api_key(), say, cache_dir=self.base / "results" / "solved", hint=hint,
                                 scales_file=self.base / "config" / "plate_scales.json",
                                 index_dirs=self._index_dirs(),
                                 width_deg=getattr(self, "_width_override", None) or up.parse_width(self.mine_width.value),
                                 budget_s=getattr(self, "_budget_override", None),
                                 preview=lambda d, c: self._hook("preview", d, c))
            up.save_solution(sol, self.base / "results" / "solved")
            self.mine_sol, self.mine_points, self.mine_known, self.mine_circle = sol, [], [], None
            self._clear_object(Path(file).name)
            say(up.summary(sol))
            self.mine_out.clear_output()
        except (up.StopRequested, KeyboardInterrupt):
            self._solve_log("stopped")
            self.mine_status.value = ("<span style='color:#EC8442'>&nbsp;Plate solve stopped. Nothing was changed; "
                                      "press Plate solve to start again.</span>")
            return
        except Exception as exc:   # shown in this panel, never a silent stop
            self._solve_log("failed: " + " ".join(str(exc).split())[:200])
            if getattr(self, "_budget_override", None) is None:   # a circle's own solve has a fallback: not a problem
                hl.log_problem("your image: plate solve", exc)
            self.mine_status.value = f"<span style='color:#EC8442'>&nbsp;Could not solve this image: " \
                                     f"{' '.join(str(exc).split())[:320]}</span>"
            return
        finally:
            self._stoppable(False)
            self._working(False)
            self._busy = False
        # Session 27g: catalogued nebulae inside the image (SIMBAD). Never more than 12 s: when SIMBAD is slow the
        # image is shown without the markers instead of the screen waiting for ever.
        known = []
        try:
            try:
                known = up.waited(lambda: up.known_in_field(sol, self.own, xm.EXTRA), 12, "SIMBAD") or []
            except TimeoutError:   # Session 29: SIMBAD slow: the local sky library marks them instead
                known = up.waited(lambda: up.known_in_field(sol, self.own, xm.EXTRA, querier=up.library_field), 5,
                                  "sky library") or []
                self.mine_status.value += "<br>&nbsp;(SIMBAD was slow: catalogued objects marked from the local sky library)"
            self.mine_known = known
            if known:   # Session 19b: name them in words too
                names = "; ".join(f"{o['name']} ({o['kind']})" for o in known[:8])
                self.mine_status.value += (f"<br>&nbsp;<span style='color:#EC8442'>Catalogued in your image: {names}"
                                           f"{' ...' if len(known) > 8 else ''}</span>")
        except Exception as exc:
            hl.log_problem("your image: catalogued objects", exc)
            self.mine_status.value += ("<br>&nbsp;(catalogued objects not marked: "
                                       f"{' '.join(str(exc).split())[:80]})")
        try:
            with self.mine_out:
                from IPython.display import HTML, display
                display(HTML(up.viewer_html(sol, abs(hash((sol["path"], time.time()))) % 10 ** 8, known=known)))
        except Exception as exc:
            hl.log_problem("your image: viewer", exc)
            self.mine_status.value += f"<br><span style='color:#EC8442'>&nbsp;Solved, but the viewer failed: {exc}</span>"
        # Session 27g: no automatic survey search of the image centre any more (it held the screen for up to two
        # minutes after every solve, and the nebula is rarely at the centre). Clicking the nebula searches there.
        self.mine_status.value += ("<br>&nbsp;Click the nebula on your image (or draw a circle round it) to search "
                                   "the catalogues and surveys there.")
        self._live_field(sol)   # Session 29b: Live sky shows your whole field at once (streamed, nothing to wait for)
        if getattr(self, "_budget_override", None) is None:   # Session 53: not for a circle's own small picture
            self._find_start()

    # ----------------------------------------------------------------- Session 53: Aletheia looks for shells by itself
    def _find_stop(self):
        """Ends a running search of an earlier picture and forgets its finds."""
        self._find_id += 1
        p, self._find_proc, self.mine_finds, self._rec_run = self._find_proc, None, None, None
        if getattr(self, "_ws_find_btn", None) is not None:
            self._ws_find_btn.description = "Finds"
        if p is not None and p.poll() is None:
            try:
                p.kill()
            except Exception:
                pass

    def _find_start(self, palette=""):
        """Searches the solved picture for small round glows, in a process of its own (the page stays quick)."""
        import threading
        sol = self.mine_sol
        if sol is None:
            return
        self._find_stop()
        self._find_sol = sol
        palette = palette if palette in ("HOO", "SHO") else ""
        threading.Thread(target=self._find_work, args=(sol, list(self.mine_known or []), palette, self._find_id, self._pointed()), daemon=True,
                         name="aletheia-finds").start()

    def _find_note(self, text):
        from IPython.display import HTML
        self.mine_find_out.outputs = self.mine_find_say.outputs = ()
        self.mine_find_out.append_display_data(HTML(f"<div class='fd-wait'>{text}</div>"))

    # ----------------------------------------------------------------- Session 54: the discovery record
    def _pointed(self):
        """The places you had already clicked or circled in this picture (the record says whether a find came first)."""
        return [tuple(map(float, p[:2])) for p in list(self.mine_points) + ([self.mine_circle] if self.mine_circle else [])]

    def _record_show(self):
        """Draws the Record view again (after a new entry, or another choice)."""
        import time as _t
        from IPython.display import HTML
        import aletheia_record as rec
        try:
            page = rec.view_html(self.base, int(_t.time() * 1000) % 10 ** 9, self._rec_run, self._rec_all)
            self.mine_rec_out.outputs = ()
            self.mine_rec_out.append_display_data(HTML(page))
        except Exception as exc:
            hl.log_problem("discovery record: view", exc)

    def _record_done(self):
        import aletheia_record as rec
        try:
            rec.backup(self.base, self._reports_dir())
        except Exception as exc:
            hl.log_problem("discovery record: second copy", exc)
        self._record_show()

    def _record_search(self, sol, finds, info, palette, known, pointed, seconds, jpeg):
        """Every search is written down, also one that found nothing. A problem here never stops the search itself."""
        import aletheia_credits as cr
        import aletheia_record as rec
        try:
            credit = cr.line(cr.get(self.base, Path(sol["path"]).name))
            return rec.record_search(self.base, sol, finds, info, seconds=round(seconds, 1), palette=palette, pointed=pointed, known=known,
                                     lists=sol.get("known_from", "not asked"), credit=credit, hint=(self.mine_hint.value or "").strip(), jpeg=jpeg)
        except Exception as exc:
            hl.log_problem("discovery record: search", exc)
            return None

    def _record_check(self):
        """A full check of a place where a find is: its outcome goes into the record."""
        import aletheia_record as rec
        try:
            if self.result is None or self.mine_sol is None or not self.mine_finds or self._rec_run is None:
                return
            c = self.result["coord"]
            x, y = self.mine_sol["to_pixel"](c.ra.deg, c.dec.deg)
            x, y = float(np.ravel(x)[0]), self.mine_sol["disp"].shape[0] - 1 - float(np.ravel(y)[0])
            far = lambda q: np.hypot(q["x"] - x, q["y"] - y) * float(self.mine_sol["scale"]) / max(12.0, .6 * q["diameter_arcsec"])
            q = min(self.mine_finds, key=far)
            if far(q) > 1:
                return
            rec.record_check(self.base, self._rec_run, q["n"], rec.facts(self.result, known_level(self.result["known"])))
            self._record_done()
        except Exception as exc:
            hl.log_problem("discovery record: check", exc)

    def _record_call(self, what, run=0, n=0):
        """The buttons of the Record view."""
        import aletheia_record as rec
        what = str(what)
        if what == "scope":
            self._rec_all = bool(run)
            self._record_show()
        elif what.startswith("mark:"):
            rec.record_mark(self.base, run, n, what[5:])
            self._record_done()
        elif what in ("pdf", "bundle"):
            self.mine_status.value = "&nbsp;Making the " + ("PDF..." if what == "pdf" else "folder for a professional...")
            out = self.base / "results" / "discovery_record" / "made"
            f = rec.pdf(self.base, run, n, out) if what == "pdf" else rec.bundle(self.base, out)
            where = self._export(f, "Discovery record")
            if where is None:
                self._offer(f, "application/pdf" if what == "pdf" else "application/zip")
            self.mine_status.value = f"&nbsp;Saved {html_escape(f.name)}" + (f" in {html_escape(str(where))}" if where else "")
            self._notice(f"Saved: {f.name}" + (" (reports folder, Discovery record)" if where else ""))

    def _find_work(self, sol, known, palette, job, pointed=()):
        import json
        import subprocess
        import sys as _sys
        import tempfile
        import time as _t
        from IPython.display import HTML
        import aletheia_shells as sh
        t0, folder = _t.time(), Path(tempfile.mkdtemp(prefix="aletheia_finds_"))
        proc = None
        try:
            self._find_note("Looking for small round glows in your picture. This takes about a minute; you can keep working.")
            (folder / "job.json").write_text(json.dumps(dict(path=str(sol["path"]), factor=int(sol["factor"]), scale=float(sol["scale"]),
                                                             palette=palette, out=str(folder / "finds.json"))), encoding="utf-8")
            with open(folder / "log.txt", "w") as log:
                proc = subprocess.Popen([_sys.executable, sh.__file__, str(folder / "job.json")], stdout=log, stderr=subprocess.STDOUT,
                                        cwd=str(Path(sh.__file__).parent))
            if job != self._find_id:
                proc.kill()
                return
            self._find_proc = proc
            try:
                proc.wait(FIND_LIMIT_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                raise RuntimeError(f"the search took longer than {FIND_LIMIT_S // 60} minutes and was ended")
            if job != self._find_id:
                return
            if not (folder / "finds.json").exists():
                raise RuntimeError("the search ended early: " + (folder / "log.txt").read_text(errors="replace")[-300:])
            got = json.loads((folder / "finds.json").read_text(encoding="utf-8"))
            finds = sh.place(got["finds"], got["info"], sol, known)
            jpeg = up._jpeg(sol)
            uid = f"{job}{int(t0) % 10 ** 7}"
            got["info"]["ai"] = (self.base / "config" / "ai_judge.npz").exists()
            page = sh.view_html(finds, got["info"], sol, uid, jpeg)
            if job != self._find_id:
                return
            self._rec_run = self._record_search(sol, finds, got["info"], palette, known, pointed, _t.time() - t0, jpeg)
            self.mine_finds = finds
            btn = getattr(self, "_ws_find_btn", None)
            if btn is not None:
                btn.description = f"Finds {sum(q['grade'] in 'AB' for q in finds[:sh.SHOWN])}"
            self.mine_find_out.outputs = self.mine_find_say.outputs = ()
            self.mine_find_out.append_display_data(HTML(page))
            n = sum(q["grade"] in "AB" for q in finds)
            self._record_done()
            self._action_log(f"Finds: {n} A or B, {len(finds) - n} weaker, {_t.time() - t0:.0f} s ({Path(sol['path']).name}, {got['info']['colours']['palette']})")
            self._find_page = (uid, sol, float(got["info"].get("star_width") or 3.0))
            self._seen_start()
        except Exception as exc:
            if job == self._find_id:
                hl.log_problem("your image: finds", exc)
                self._find_note("The search for round glows did not finish on this picture. Everything else works as before.")
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
            import shutil
            shutil.rmtree(folder, ignore_errors=True)

    def _seen_start(self):
        """Session 55: looks for every find graded A or B in pictures of other telescopes, in the background."""
        import threading
        if self.mine_finds and self._find_page and self._find_page[1] is self.mine_sol:
            threading.Thread(target=self._seen_work, args=(self._find_id, self.mine_finds, *self._find_page, self._rec_run), daemon=True,
                             name="aletheia-seen").start()

    def _seen_work(self, job, finds, uid, sol, star, run):
        import time as _t
        from IPython.display import HTML
        import aletheia_record as rec
        import aletheia_seen as se
        import aletheia_shells as sh
        t0 = _t.time()
        todo = [q for q in finds if q["grade"] in "AB"][:sh.SHOWN]
        import aletheia_judge as aj
        net = aj.load(self.base / "config" / "ai_judge.npz")
        top = todo
        todo = [q for q in todo if not q.get("seen")]
        both = [q for part in sh.shown(finds) for q in part]      # the AI judge looks at the weaker finds too
        if not todo and not (net and any(not q.get("ai") for q in both)):
            return

        def done(q):
            if job == self._find_id:
                self.mine_find_say.append_display_data(HTML(sh.seen_script(uid, q)))
        try:
            cover = None if os.environ.get("ALETHEIA_FAKE_SURVEYS") else pn.covering_ids(sol["centre"], float(sol.get("radius") or .3))
            if todo:
                se.check_all(todo, sol, star, cover, going=lambda: job == self._find_id, done=done)
            if job != self._find_id:
                return
            if net:                                          # Session 59: the AI judge scores each find and puts the best first
                t1 = _t.time()

                def scored(q):
                    if job == self._find_id:
                        self.mine_find_say.append_display_data(HTML(sh.ai_script(uid, q)))
                try:
                    aj.judge_all([q for q in both if not q.get("ai")], net, going=lambda: job == self._find_id, done=scored)
                    if job != self._find_id:
                        return
                    self.mine_find_say.append_display_data(HTML(sh.order_script(uid, [q["n"] for q in aj.order(both)], sh.ai_summary(both))))
                    told = [q["ai"]["score"] for q in both if q.get("ai") and q["ai"]["score"] is not None]
                    self._action_log(f"Aletheia Eye: {len(told)} of {len(both)} finds scored ({', '.join(map(str, sorted(told, reverse=True)))}); {_t.time() - t1:.0f} s")
                except Exception as exc:
                    hl.log_problem("your image: Aletheia Eye", exc)
            todo = [q for q in top if q.get("seen")]
            n = {k: sum(q["seen"]["level"] == k for q in todo) for k in ("real", "one", "star", "missing")}
            quiet = sorted({r["name"] + (": " + r["why"] if r.get("why") else "") for q in todo for r in q["seen"]["rows"] if r["result"] == "no answer"})
            self._action_log(f"Other surveys: {n['real']} seen in two or more, {n['one']} in one, {n['star']} at a star, {n['missing']} missing, of {len(todo)}; {_t.time() - t0:.0f} s"
                             + (f"; no answer: {'; '.join(quiet)[:300]}" if quiet else ""))
            if run is not None:
                rec.record_surveys(self.base, run, todo)
                self._record_done()
        except Exception as exc:
            hl.log_problem("your image: finds in other surveys", exc)

    def _find_wait(self, limit_s=150):
        """Run all: the finds of this picture, waiting for a search that is still going."""
        import time as _t
        t0 = _t.time()
        while self.mine_finds is None and self._find_proc is not None and self._find_proc.poll() is None and _t.time() - t0 < limit_s:
            self._tick()
            _t.sleep(.3)
        t0 = _t.time()
        while self.mine_finds is None and self._find_proc is not None and _t.time() - t0 < 5:      # its result is being placed
            _t.sleep(.2)
        return self.mine_finds

    def _find_open(self, ra, dec, radius_arcmin, n=0):
        """A find was pressed: it becomes the object, and its place is checked in the catalogues and surveys."""
        r = max(0.05, 1.3 * float(radius_arcmin))
        self.mine_circle = (float(ra), float(dec), r)
        self.mine_points = (self.mine_points + [(float(ra), float(dec))])[-20:]
        self.size.value = f"{2 * float(radius_arcmin):.2f}"
        self._analyse_at(float(ra), float(dec), None, f"find {int(n)}", keep_size=True)

    def _live_field(self, sol):
        """Session 29b: right after a solve, Live sky shows the surveys over your whole field, centred like your
        image. Streamed by the browser from CDS, so it costs no waiting here; the catalogue checks and the survey
        downloads (Grid view, Processing) still start when you click the nebula."""
        import time
        from IPython.display import HTML, display
        try:
            if self.result is None:
                self.covered = None      # no position analysed yet: every ticked survey is offered
            layers = self._live_layers()
            if not layers:
                return
            fov = float(min(1200.0, max(sol["width_arcmin"], sol["height_arcmin"])))   # Session 40: wide fields
            self.live_out.clear_output(wait=True)
            with self.live_out:
                display(HTML(live_viewer_html(abs(hash((str(sol["path"]), time.time()))) % 10 ** 8, sol["centre"], fov,
                                              [{k: v for k, v in L.items() if k != "key"} for L in layers], 0, None, [])))
            self._view("live")
        except Exception as exc:
            hl.log_problem("your image: live sky of the field", exc)

    def _mine_measure(self):
        """Session 24: measures the nebula at your last click, or inside the circle you drew."""
        self._now("MEASURE")
        import aletheia_measure as me
        if self.mine_sol is None:
            self.mine_status.value = "&nbsp;Plate solve your image first, then click the nebula"
            return
        if self.mine_circle is not None and (not self.mine_points or
                                             tuple(self.mine_points[-1]) == tuple(self.mine_circle[:2])):
            ra, dec, rad = self.mine_circle
        elif self.mine_points:
            (ra, dec), rad = self.mine_points[-1], None
        elif (named := self._full_target()) is not None:   # Session 44d: the named object in the picture
            ra, dec, rad, _how = named
        else:
            self.mine_status.value = ("<span style='color:#EC8442'>&nbsp;Measure: click the nebula on your picture "
                                      "first (or draw a circle round it)</span>")
            return
        try:
            m = up.waited(lambda: me.measure(self.mine_sol, ra, dec, rad), 300, "measuring")
        except ValueError as exc:
            self.mine_status.value = f"<span style='color:#EC8442'>&nbsp;Could not measure: {exc}</span>"
            return
        self.mine_meas = m
        # the measured outline becomes the object's size everywhere (report ring, dossier, emails)
        self.mine_circle = (m["ra"], m["dec"], m["major10"] / 120.0)
        self.mine_points = (self.mine_points + [(m["ra"], m["dec"])])[-20:]
        self.size.value = f"{m['major10'] / 60.0:.2f}"
        import base64
        png = base64.b64encode(me.picture(self.mine_sol, m, 560)).decode()
        rows = "".join(f"<div>{t}</div>" for t in me.text_lines(m))
        self.mine_meas_out.clear_output()
        with self.mine_meas_out:
            from IPython.display import HTML, display
            display(HTML(f"<div class='ms'><img src='data:image/png;base64,{png}' alt='the measured nebula'>"
                         f"<div class='ms-t'><h4>Measured on your image (candidate)</h4>"
                         f"{rows}<div class='al-muted'>Blue: outer outline. Orange: ellipse at 10% "
                         f"of the peak, used as the size in the report and the submission pack.</div></div></div>"))
        self._sec("measure")
        self.mine_status.value = "&nbsp;Measured. The size and outline are now used in the report and the pack."
        if self.mine_auto.value:
            self._analyse_at(m["ra"], m["dec"], None, "the measured centre", keep_size=True)

    def _compare_view(self):
        """Your image on the survey grid of the analysed position (None if not possible)."""
        import aletheia_compare as cm
        if self.mine_sol is None or self.result is None or not self.panel:
            return None
        m = self._measure_here(self.result)
        size = (m["major10"] / 60.0) if m else (float(self.result["size"]) if self.result.get("size") else None)
        return up.waited(lambda: cm.build(self.mine_sol, self.panel, self.result["coord"], self.fov, size), 300, "comparing")

    FIELD_MAX_SURVEYS, FIELD_PIXELS, FIELD_BUDGET_S = 5, 500, 25

    def _target_rows(self):
        """Session 29d: only the visibility numbers at the target (no pictures made), kept per position."""
        import aletheia_compare as cm
        tag = (str(self.mine_sol["path"]), str(self.result["coord"]), round(self.fov, 3), tuple(sorted(self.panel)))
        if getattr(self, "_rows_cache", (None,))[0] != tag:
            m = self._measure_here(self.result)
            size = (m["major10"] / 60.0) if m else (float(self.result["size"]) if self.result.get("size") else None)
            grid = pn.grid_wcs(self.result["coord"], self.fov, 400)
            grey, _, covered = cm.resample(self.mine_sol, grid, 400)
            if covered.mean() < 0.05:
                raise ValueError("your image does not cover this field (analyse a position inside your picture)")
            self._rows_cache = (tag, cm.visibility(self.panel, grey, self.fov, size))
        return self._rows_cache[1]

    FIELD_MAX_DEG = 20.0      # Session 40: the whole picture, up to 20 degrees across

    def _compare_field(self, target_view, area=None):
        """Session 29c/29d: your whole picture against the surveys. Only the most useful surveys are fetched over
        the field (H-alpha and red first, at most 5, 500 px), in parallel, for at most 25 s: what has arrived is
        shown, the rest is named. Kept per image, so the next Compare of the same picture is instant."""
        import time
        from concurrent.futures import ThreadPoolExecutor, wait
        import aletheia_compare as cm
        sol = self.mine_sol
        if area is not None:   # Session 40: the area you drew, at full detail
            centre, fov = area
        else:                  # the whole picture (no longer cut to the central degree)
            centre = sol["centre"]
            fov = float(min(self.FIELD_MAX_DEG * 60.0, 1.04 * max(sol["width_arcmin"], sol["height_arcmin"])))
        npx = self.FIELD_PIXELS if fov <= 60 else 900
        self._cmp_centre = centre
        ok = [k for k, p in self.panel.items() if p.get("status") == "ok"]
        keys = [k for k in cm.DIFF_ORDER if k in ok] + [k for k in ok if k not in cm.DIFF_ORDER]
        keys = tuple(keys[:self.FIELD_MAX_SURVEYS])
        tag = (str(sol["path"]), round(fov, 2), keys, str(centre))
        late = []
        if self._field_panel is None or self._field_panel[0] != tag:
            todo = [x for x in self.registry if x["key"] in keys]
            pool = ThreadPoolExecutor(max_workers=max(1, len(todo)))
            futs = {pool.submit(pn.fetch_panel, centre, fov, [x], npx, self.fetcher): x for x in todo}
            t0, got = time.time(), {}
            budget = self.FIELD_BUDGET_S if fov <= 60 else 2 * self.FIELD_BUDGET_S
            while time.time() - t0 < budget:
                done, pending = wait(list(futs), timeout=1.0)
                up.tick()
                what = "the circle you drew" if area is not None else "your whole field"
                size_txt = f"{fov / 60:.1f} deg" if fov >= 90 else f"{fov:.1f}'"
                self.mine_status.value = (f"&nbsp;Fetching survey images over {what} ({size_txt}): "
                                          f"{len(done)} of {len(futs)} in {time.time() - t0:.0f} s "
                                          f"(at most {budget} s)")
                if not pending:
                    break
            for f, x in futs.items():
                if f.done() and f.exception() is None:
                    got.update(f.result())
                else:
                    late.append(x["label"])
            pool.shutdown(wait=False, cancel_futures=True)   # never wait for a survey that does not answer
            self._field_panel = (tag, got, late)
        field, late = self._field_panel[1], self._field_panel[2]
        if not any(p.get("status") == "ok" for p in field.values()) and not self._remote_surveys(centre, fov):
            raise ValueError("the surveys did not answer in time for the whole field; choose 'around the target'")
        view = up.waited(lambda: cm.build_field(sol, field, centre, fov, self.result["coord"], target_view["rows"], n=npx),
                         300, "comparing")
        view["late"] = late
        return view

    def _remote_surveys(self, centre, fov):
        """Session 48: every survey that covers the place, for Blink: (key, name, [addresses]). The pictures come straight
        from CDS into the browser on the same sky grid (TAN, North up), so nothing waits for them here."""
        from urllib.parse import urlencode
        import aletheia_mirrors as mr
        hosts = sorted(mr.HIPS2FITS, key=lambda h: h != mr.STATE["hips2fits"])
        out = []
        for x in self.registry:
            if not x.get("hips_id") or (self.covered is not None and x["hips_id"] not in self.covered):
                continue
            q = dict(hips=x["hips_id"], width=800, height=800, fov=f"{fov / 60.0:.6f}", projection="TAN", coordsys="icrs",
                     ra=f"{centre.ra.deg:.6f}", dec=f"{centre.dec.deg:.6f}", format="jpg")
            if x["kind"] == "grey":
                q["stretch"] = "asinh"
            out.append((x["key"], x["label"], [f"{h}?{urlencode(q)}" for h in hosts]))
        return out

    def _mine_compare(self):
        """Session 25: blink, fade and difference your image against the surveys of the analysed position."""
        self._now("COMPARE")
        import time
        import aletheia_compare as cm
        if self.mine_sol is None:
            self.mine_status.value = "&nbsp;Plate solve your image first"
            return
        if not self._need_position("Compare"):
            return
        if not any(p.get("status") == "ok" for p in (self.panel or {}).values()) and not self._remote_surveys(
                self.result["coord"], self.fov):
            self.mine_status.value = ("&nbsp;No survey images for this position yet: tick surveys on the left and "
                                      "press Analyse field, then Compare again")
            return
        try:
            if self.mine_cmp_mode.value == "field":   # Session 29c: your whole picture against the same surveys
                view = self._compare_field(dict(rows=up.waited(self._target_rows, 300, "comparing")))
            elif self.mine_cmp_mode.value == "area":  # Session 40: the circle you drew
                if self.mine_circle is None:
                    raise ValueError("draw a circle round the area first (Circle, then drag on your image)")
                from astropy.coordinates import SkyCoord
                import astropy.units as u
                ra, dec, rad = self.mine_circle
                view = self._compare_field(dict(rows=self._target_rows()),
                                           area=(SkyCoord(ra * u.deg, dec * u.deg), float(max(4.0, 2.4 * rad))))
            else:
                view = self._compare_view()
        except ValueError as exc:
            self.mine_status.value = f"<span style='color:#EC8442'>&nbsp;Could not compare: {exc}</span>"
            return
        if int(self.mine_cmp_up.value or 1) > 1:   # Session 44b: nebula-safe enlargement
            try:
                if view.get("whole"):
                    cen = self._cmp_centre
                else:
                    cen = self.result["coord"]
                self.mine_status.value = f"&nbsp;Enlarging Blink x{int(self.mine_cmp_up.value)} (nebula-safe)..."
                view = cm.enlarge_view(view, self.mine_sol, cen, int(self.mine_cmp_up.value))
            except Exception as exc:
                hl.log_problem("compare: upscale", exc)
        m = self._measure_here(self.result)
        size = (m["major10"] / 60.0) if m else (float(self.result["size"]) if self.result.get("size") else None)
        centre = self._cmp_centre if view.get("whole") else self.result["coord"]
        have = {k for k, _l, _p in view["surveys"]}
        view["remote"] = [x for x in self._remote_surveys(centre, view["fov"]) if x[0] not in have]
        self.mine_cmp_out.clear_output()
        with self.mine_cmp_out:
            from IPython.display import HTML, display
            display(HTML(cm.html(view, abs(hash(time.time())) % 10 ** 8, size)))
        self.mine_cmp_n = len(view["surveys"]) + len(view["remote"])      # Session 28: for the progress strip
        self._sec("blink")
        bar = getattr(self, "_ws_cmp_bar", None)
        if bar is not None:
            bar.layout.display = "flex"
        late = view.get("late") or []
        seen = [lab for lab, c, v in view["rows"] if v == "clearly visible" and lab != "Your image"]
        self.mine_status.value = ("&nbsp;Blink has " + str(self.mine_cmp_n) + " surveys of this field. "
                                  + ("Already visible in: " + ", ".join(seen) if seen else
                                     "Not clearly visible in any grey optical or H-alpha survey here.")
                                  + (" Whole image." if view.get("whole") else "")
                                  + (f" Still loading in Blink: {', '.join(late)}." if late else ""))

    def _starless_target(self):
        """(centre in display pixels, half width in pixels, what) for the star-removal view."""
        sol = self.mine_sol
        m = self.mine_meas
        if m is not None:
            mx, my = m["ellipse"][:2]
            return (mx, my), max(120, int(3 * m["major10"] / sol["scale"])), "the measured nebula"
        if self.mine_points:
            ra, dec = self.mine_points[-1]
            x, y = sol["to_pixel"](ra, dec)
            return (float(x[0]), float(y[0])), 200, "your last click"
        return None, None, "the whole image"

    NEB_LIMIT_S = 240     # Session 29e: star removal waits at most this long on screen (it carries on behind)

    def _neb_result(self, protect):
        """Session 29e: star removal over the whole picture, done once per image (and measured nebula) in a helper
        thread, with a live counter. If it takes longer than NEB_LIMIT_S the screen is freed and the work carries
        on behind: the next press picks it up (or waits for the rest) instead of starting again."""
        import threading
        import time
        import aletheia_starless as sl
        sol = self.mine_sol
        tag = (str(sol.get("path")), id(sol), None if protect is None else tuple(round(float(v), 1) for v in protect))
        job = self._neb_job
        if job is None or job["tag"] != tag or ("e" in job):
            job = dict(tag=tag, t0=time.time())

            def run(job=job):
                try:
                    job["res"] = sl.prepare(sol, protect_ellipse=protect)
                except BaseException as exc:   # noqa: BLE001 (shown below)
                    job["e"] = exc
            job["th"] = threading.Thread(target=run, daemon=True)
            self._neb_job = job
            job["th"].start()
        H, W = np.asarray(sol["disp"]).shape[:2]
        t1 = time.time()
        while job["th"].is_alive():
            job["th"].join(0.5)
            up.tick()
            self.mine_status.value = (f"&nbsp;Removing stars over your whole picture ({W} x {H} px): "
                                      f"{time.time() - job['t0']:.0f} s (usually under a minute)")
            if time.time() - t1 > self.NEB_LIMIT_S:
                raise TimeoutError(f"star removal is still running after {self.NEB_LIMIT_S} s; it carries on "
                                   f"behind, press Stars and emission again in a minute")
        if "e" in job:
            raise job["e"]
        return job["res"]

    def _mine_starless(self):
        """Session 26: star removal and emission maps of your image (viewing aids only). Session 29e: the whole
        picture by default with the target ringed, or around the target; star removal is kept per image so
        switching between the two is instant."""
        import time
        import aletheia_starless as sl
        self._now("STARS + EMISSION")
        if self.mine_sol is None:
            self.mine_status.value = "&nbsp;Plate solve your image first"
            return
        if self._busy:
            self.mine_status.value = "&nbsp;Busy with another job: please wait for it to finish"
            return
        centre, half, what = self._starless_target()
        whole = self.mine_neb_mode.value == "field" or centre is None
        protect = self.mine_meas["ellipse"] if self.mine_meas is not None else None
        self._busy = True
        self._working(True)
        try:
            try:
                res = self._neb_result(protect)
            except TimeoutError as exc:
                self.mine_status.value = f"<span style='color:#EC8442'>&nbsp;{exc}</span>"
                return
            ring = None
            if centre is not None:
                r = (self.mine_meas["major10"] / 2 / self.mine_sol["scale"] if self.mine_meas is not None
                     else half / 4)
                ring = (centre[0], centre[1], max(6.0, float(r)))
            if whole:
                views, info = sl.views_from(res, max_px=1200, ring_xyr=ring)
                where = "your whole picture" + (f" ({what} ringed)" if ring else "")
            else:
                views, info = sl.views_from(res, centre, half)
                where = what
        finally:
            self._working(False)
            self._busy = False
        self.mine_neb = dict(views=views, info=info, what=what,
                             at=(self.mine_points[-1] if self.mine_points else None))
        self.mine_neb_out.clear_output()
        with self.mine_neb_out:
            from IPython.display import HTML, display
            display(HTML(sl.html(views, info, abs(hash(time.time())) % 10 ** 8, width=(680 if whole else 560))))
        self._sec("stars")
        fl = info.get("flags") or {}
        warn = (f" <span style='color:#EC8442'>Check 'Where it was changed': {fl['brighter']} filled pixels came out "
                f"brighter than their surroundings.</span>" if fl.get("brighter") else "")
        self.mine_status.value = (f"&nbsp;Stars removed and emission maps made: {where} (viewing aids only: "
                                  f"measurements always use your original image). Artefact check: "
                                  f"{len(fl.get('remnants', []))} small leftovers of stars." + warn)

    def _clear_object(self, why="a new image"):
        """Session 27b: forget the previous object (its analysis, report state, pack and panels), so nothing
        from an earlier picture is shown or packed with a new one."""
        self.result, self.card, self.last_pack = None, None, None
        self.mine_cmp_n = None
        self.diffs = {}
        self.pos.value, self.size.value, self.cut.value = "", "", ""
        self.summary.value = (f"<div style='color:#A3A8AE;font-family:monospace;padding:12px'>Cleared for {why}: "
                              "analyse a position (click your image, Measure, or Run everything).</div>")
        self.table.value = ""
        self.mine_meas, self.mine_neb = None, None
        if self.mine_sol is not self._find_sol:        # Session 53: the finds belong to the picture, not to the object
            self._find_stop()
            self.mine_find_out.clear_output()
            self.mine_find_say.clear_output()
        for out in (self.mine_meas_out, self.mine_cmp_out, self.mine_neb_out, self.mine_all_out):
            out.clear_output()
        # Session 27c: the survey views below (Live sky, Grid, Processing) belonged to the previous object too
        W = self.W
        self.panel, self.items, self._live_ready = {}, {}, False
        msg = (f"<div style='color:#A3A8AE;font-family:monospace;padding:20px'>Cleared for {why}: the survey images of a spot appear "
               "here when a position is analysed.</div>")
        self.live_out.clear_output()
        with self.live_out:
            from IPython.display import HTML, display
            display(HTML(msg))
        self.grid.children = [W.HTML(msg)]
        self.strip.children = []
        self.pick.options = []
        self.big.value = placeholder_png(self.BIG, "Analyse a field to see images here")
        self.big_note.value, self.info.value = "", ""
        self.hires_out.clear_output()

    def _reset_image_panel(self):
        """Back to an empty Your image panel (used after the cell's own check)."""
        self._find_sol = None
        self._find_stop()
        self.mine_find_out.clear_output()
        self.mine_find_say.clear_output()
        self._clear_object("your next image")
        self.mine_sol, self.mine_points, self.mine_known, self.mine_circle = None, [], [], None
        self.mine_out.clear_output()
        self.mine_status.value = ""
        self.status.value = ""

    def _full_target(self):
        """(ra, dec, radius_arcmin or None, how) of the object to run on: your circle, your last click, or the
        object named in the file name if it lies inside the picture."""
        if self.mine_circle is not None:
            ra, dec, r = self.mine_circle
            return ra, dec, r, "your circle"
        if self.mine_points:
            ra, dec = self.mine_points[-1]
            return ra, dec, None, "your last click"
        hint = self._hint_from_filename(Path(self.mine_sol["path"]).name if self.mine_sol is not None else self.mine_files.value, lambda m: None)
        if hint is not None and self.mine_sol is not None:
            x, y = self.mine_sol["to_pixel"](hint.ra.deg, hint.dec.deg)
            H, W = self.mine_sol["disp"].shape
            if 0 <= float(x[0]) < W and 0 <= float(y[0]) < H:
                return hint.ra.deg, hint.dec.deg, None, "the object named in the file name"
        return None

    RUN_STEPS = (("Plate solve", "picture"), ("Object", "picture"), ("Measure", "measure"), ("Known or new", "field"),
                 ("Central star", "star"), ("Against the surveys", "blink"), ("Stars and emission", "stars"),
                 ("Report and pack", ""))

    def _sec(self, name):
        """Session 48: shows one process of the picture window (run, picture, measure, blink, stars)."""
        try:
            ch = getattr(self, "_ws_chrome", None)
            if ch is not None:
                ch.send({"sec": name})
        except Exception:
            pass

    def _known_target(self, glow):
        """Session 48: nothing clicked: when the glow belongs to a nebula that is already catalogued in the picture,
        that nebula is the target (on 1 Jan 2027 Run all took the rim of StDr 1 for a new object)."""
        sol = self.mine_sol
        pns = [o for o in self.mine_known or [] if o.get("kind") in ("PN", "possible PN", "planetarynebulae.net")
               and o.get("ra") is not None]
        if not pns and sol is not None and max(sol["width_arcmin"], sol["height_arcmin"]) <= 90:
            # Session 49: a picture of a known supernova remnant is run on that remnant (the one nearest the middle)
            H, W = sol["disp"].shape
            snr = [o for o in self.mine_known or [] if o.get("kind") in ("SNR", "possible SNR") and o.get("ra") is not None]
            if snr:
                b = min(snr, key=lambda o: (o["x"] - W / 2) ** 2 + (o["y"] - H / 2) ** 2)
                other = (" Another glow was found too: click it on your picture and press Run all to check it." if glow else "")
                return b["ra"], b["dec"], None, f"{xm.clean_name(b['plain'])}, a catalogued supernova remnant in your picture.{other}"
        if not pns or sol is None:
            return glow
        import astropy.units as u
        from astropy.coordinates import SkyCoord
        if glow is None:
            best = max(pns, key=lambda o: o.get("radius") or 0)
        else:
            g = SkyCoord(glow[0] * u.deg, glow[1] * u.deg)
            sep = lambda o: g.separation(SkyCoord(o["ra"] * u.deg, o["dec"] * u.deg)).arcmin
            near = [o for o in pns if sep(o) <= max(2.0 * (glow[2] or 0), 1.3 * (o.get("radius") or 0),
                                                    min(6.0, 0.25 * min(sol["width_arcmin"], sol["height_arcmin"])))]
            if not near:
                return glow
            best = min(near, key=lambda o: sep(o) - (0.5 if o.get("radius") else 0))
        rad = 1.25 * best["radius"] if best.get("radius") else (glow[2] if glow else None)
        return best["ra"], best["dec"], max(0.3, rad) if rad else None, f"{best['plain']}, catalogued in your picture"

    def _full_run(self):
        """Session 27 (master plan item 22): every step for one object, in order, each one allowed to fail
        without stopping the others, then one summary card. Nothing is sent anywhere. Session 48: every step is
        listed from the start and its own view is shown as soon as it is ready."""
        import time
        if self._busy:
            self.mine_status.value = "&nbsp;Busy with another job: please wait for it to finish"
            return
        t0 = time.time()
        steps = []
        file = self._run_file = str(self.mine_files.value or "")   # Session 47: results are named after this picture

        def step(name, ok, note="", big="", show=None):
            steps.append((name, ok, note, big))
            self._full_card(steps, time.time() - t0, running=True)
            if show:
                self._sec(show)
            up.tick()                          # Stop, or a new picture, ends the run between steps
        auto = self.mine_auto.value
        try:
            # 1. plate solve (without the automatic analysis of the image centre)
            if self.mine_sol is None or Path(self.mine_sol["path"]).name != Path(file).name:
                self.mine_auto.value = False
                self._mine_run()
                if self.mine_sol is None or Path(self.mine_sol["path"]).name != Path(file).name:
                    step("Plate solve", False, self.mine_status.value, "not solved", show="run")
                    return
            sol = self.mine_sol
            pts, circ = list(self.mine_points), self.mine_circle
            self._clear_object(Path(file).name)
            self.mine_points, self.mine_circle = pts, circ
            step("Plate solve", True, f"{sol['scale']:.2f}\" per pixel. {sol['method']}",
                 f"{sol['width_arcmin']:.1f}' × {sol['height_arcmin']:.1f}'", show="picture")
            # 2. the object
            tgt = self._full_target() or self._known_target(self._smudge_target())
            if tgt is None:
                step("Object", False, "no nebula-like glow found on its own: click the nebula on your image (or draw "
                                      "a circle round it), then press Run all again", "nothing found", show="run")
                return
            ra, dec, rad, how = tgt
            if rad is None:
                self.mine_points = (self.mine_points + [(ra, dec)])[-20:]
            else:                                # Session 48: Measure gets the same circle (it asked for a click)
                self.mine_circle = (ra, dec, rad)
                self.mine_points = (self.mine_points + [(ra, dec)])[-20:]
                self.size.value = f"{2 * rad:.2f}"
            from astropy.coordinates import Angle
            import astropy.units as u_
            step("Object", True, how[:1].upper() + how[1:] + (f". Circle {2 * rad:.1f}' across" if rad else ""),
                 f"{Angle(ra * u_.deg).to_string(u_.hour, sep=':', precision=1, pad=True)} "
                 f"{Angle(dec * u_.deg).to_string(sep=':', precision=0, alwayssign=True, pad=True)}")
            # 3. measure (then 4. the analysis runs at the measured centre)
            self.mine_auto.value = True
            self.result = None
            self._mine_measure()
            m = self.mine_meas
            if m is not None and self._measure_here(dict(coord=m["centre"])) is not None:
                step("Measure", True, f"At 10% of the peak. Position angle {m['pa']:.0f} deg",
                     f"{m['major10'] / 60:.1f}' × {m['minor10'] / 60:.1f}'" if m["major10"] >= 90 else
                     f"{m['major10']:.0f}\" × {m['minor10']:.0f}\"")
            else:
                step("Measure", False, re.sub("<[^>]+>", "", self.mine_status.value.replace("&nbsp;", " ")).strip()[:200],
                     "not measured")
                self._analyse_at(ra, dec, None, how, keep_size=rad is not None)
            r = self.result
            if r is None:
                step("Known or new", False, self.status.value[:200], "no answer", show="run")
                return
            import astropy.units as u
            from astropy.coordinates import SkyCoord
            off = r["coord"].separation(SkyCoord(ra * u.deg, dec * u.deg)).arcsec
            lim = max(120.0, 60.0 * (rad or 0) * 2, (m["major10"] if m is not None else 0))
            if off > lim:
                step("Known or new", False, f"the analysis on screen is for another position ({off / 60:.1f}' away): "
                                            "stopped so nothing is mixed up", "stopped", show="run")
                return
            best = (self.card or {}).get("best")
            level, word, line = known_level(r["known"])
            best = best if level in ("new", "maybe") else None
            step("Known or new", level != "none", f"{r['desc']['pn_g']}. {line}" + (f". Evidence leans towards {best}" if best else ""),
                 word)
            # Session 44: the central star and white dwarf search, named in its own line
            try:
                import aletheia_cspn as cs
                cspn = r.get("cspn") or {}
                stars = cspn.get("stars") or []
                if stars:
                    line, why = cs.plain_summary(stars[0], len(stars))
                    wd = [x for x in stars if (x.get("p_wd") or 0) >= 0.75]
                    step("Central star", True, f"Best of {len(stars)} Gaia stars: {line}" + (f" ({why})" if why else "")
                         + (f". {len(wd)} likely white dwarf(s) in the area" if wd else ". No likely white dwarf listed"),
                         f"{len(wd)} white dwarf{'s' if len(wd) != 1 else ''}" if wd else f"{len(stars)} stars")
                else:
                    step("Central star", False, str(cspn.get("error") or "No Gaia star in the search area"),
                         "no answer" if cspn.get("error") else "none found")
            except (up.StopRequested, KeyboardInterrupt):
                raise
            except Exception as exc:
                hl.log_problem("run everything: central star line", exc)
            # 5. compare with the surveys
            try:
                seen = [lab for lab, c, v in up.waited(self._target_rows, 300, "comparing")
                        if v == "clearly visible" and lab != "Your image"]
                self._mine_compare()
                n = getattr(self, "mine_cmp_n", None)
                step("Against the surveys", bool(n), ("Already visible in " + ", ".join(seen)) if seen
                     else "Not clearly visible in any optical or H-alpha survey here",
                     f"{n} surveys" if n else "no survey images")
            except Exception as exc:
                step("Against the surveys", False, " ".join(str(exc).split())[:160], "not compared")
            # 6. stars and emission
            try:
                self._mine_starless()
                fl = (self.mine_neb or {}).get("info", {}).get("flags") or {}
                step("Stars and emission", self.mine_neb is not None,
                     f"Viewing aids only. {len(fl.get('remnants', []))} small star leftovers" +
                     (f", {fl['brighter']} filled pixels brighter than their surroundings" if fl.get("brighter") else ""),
                     "views ready" if self.mine_neb is not None else "not made")
            except Exception as exc:
                step("Stars and emission", False, " ".join(str(exc).split())[:160], "not made")
            # 7. report and submission pack
            try:
                self.last_pack = None
                self._pack(offer=False)
                lp = self.last_pack
                step("Report and pack", lp is not None,
                     (Path(lp['zip']).name + ((". Still to do: " + "; ".join(t.split(".")[0] for t in lp['todo']))
                                              if lp['todo'] else ". Checklist complete"))
                     if lp else self.status.value[:200],
                     (f"{len(lp['todo'])} to fill in" if lp["todo"] else "complete") if lp else "not made", show="run")
            except Exception as exc:
                step("Report and pack", False, " ".join(str(exc).split())[:160], "not made", show="run")
        finally:
            self.mine_auto.value = auto
            if self._next is None:
                self._full_card(steps, time.time() - t0, running=False)
            self._full_summary_file(steps, time.time() - t0)

    def _full_card(self, steps, secs, running):
        """Session 49: the run as one line of eight beads, all there from the start; each opens its own view."""
        done = {st[0]: st for st in steps}
        cur = next((n for n, _ in self.RUN_STEPS if n not in done), None) if running else None
        # the step whose explanation is shown when the mouse is elsewhere: the verdict at the end, the newest before that
        pick = steps[-1][0] if running and steps else "Known or new" if "Known or new" in done else steps[-1][0] if steps else None
        what = "Run all"
        if "Known or new" in done and self.result is not None:
            k = self.result["known"]
            what = (xm.identify(k, self.result.get("official"))[0] or (k.get("is_object") or {}).get("name") or self.result["desc"]["pn_g"])
        tiles = []
        for name, go in self.RUN_STEPS:
            _n, ok, note, big = done.get(name, (name, None, "", ""))
            state = "on" if name == cur else "todo" if ok is None else "ok" if ok else "look"
            note = re.sub("<[^>]+>", "", str(note).replace("&nbsp;", " ")).strip()
            neon = ""
            if name == "Known or new" and ok is not None and self.result is not None:
                neon = " nv-" + known_level(self.result["known"])[0]
            big = big or ("working" if state == "on" else "waiting" if running else "not run")
            tiles.append(f"<div class='rt {state}{neon}{" pick" if name == pick else ""}' data-go='{go if ok is not None else ''}' title='{html_escape(note)}'>"
                         f"<i></i><div class='rt-h'>{name}</div><div class='rt-b'>{html_escape(big)}</div>"
                         f"<div class='rt-n'>{html_escape(note)}</div></div>")
        n_ok, look = sum(1 for st in steps if st[1]), [st for st in steps if not st[1]]
        head = (f"Working on step {min(len(steps) + 1, 8)} of 8" if running else "Stopped" if self._stop_req else
                "All done" if not look and len(steps) == 8 else f"Done, {len(look) or 'some'} to look at")
        self.mine_all_out.clear_output(wait=True)
        with self.mine_all_out:
            from IPython.display import HTML, display
            part = max(0, min(7, len(steps) - (0 if running else 1))) / 7
            display(HTML(f"<div class='runcard'><div class='rc-h'><div><b>{html_escape(what)}</b><small>{html_escape(Path(self._run_file).stem)}</small></div>"
                         f"<div class='rc-s {'on' if running else 'end'}'>{head}<span>{secs:.0f} s</span></div>"
                         "<span class='rc-t' role='button' tabindex='0' title='Show the steps across or down the page' aria-label='Show the steps across or down the page'>"
                         "<svg viewBox='0 0 16 16' fill='none' stroke='currentColor' stroke-width='1.5' stroke-linecap='round'><path d='M5 3.5h9M5 8h9M5 12.5h9'/><circle cx='2' cy='3.5' r='.6'/><circle cx='2' cy='8' r='.6'/><circle cx='2' cy='12.5' r='.6'/></svg></span></div>"
                         f"<div class='rc-g' style='--f:{part:.4f}'><u></u>{''.join(tiles)}</div>"
                         "<div class='rc-f'>Nothing has been sent. Every result is a candidate assessment.</div></div>"))

    def _full_summary_file(self, steps, secs):
        try:
            import datetime as dt
            lines = [f"Aletheia full run, {dt.datetime.now():%Y-%m-%d %H:%M}, {secs:.0f} s",
                     f"Image: {self._run_file}", ""]
            lines += [f"[{'ok' if ok else '!!'}] {name}: {' '.join(str(note).replace('&nbsp;', ' ').split())}"
                      for name, ok, note, *_ in steps]
            out = self.base / "results" / "full_runs"
            out.mkdir(parents=True, exist_ok=True)
            stem = Path((self._run_file or "image")).stem
            (out / f"{stem}_full_run.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            self.last_full_run = lines
        except Exception as exc:
            hl.log_problem("full run summary file", exc)

    def _hint_coord(self, say):
        """Rough position typed by you: RA/Dec in any format, a name from the planetarynebulae.net list, or any name
        SIMBAD knows. Returns a SkyCoord or None (then the solve simply goes without it)."""
        import astropy.units as u
        from astropy.coordinates import SkyCoord
        text = (self.mine_hint.value or "").strip()
        typed = bool(text)
        # Session 41: the Go to box counts as a rough position. Session 44: only when you typed it there; a position
        # Aletheia filled in for the previous picture is not a hint for this one (it sent a solve down a slow path)
        if not text and (self.pos.value or "").strip() and self.pos.value != getattr(self, "_pos_auto", None):
            text = self.pos.value.strip()
            say(f"no rough position typed: using the Go to box ({text})")
        if not text:
            return None
        g = pn_g_coord(text)
        if g is not None:
            return g
        try:
            return ac.parse_position(text)
        except Exception:
            pass
        key = "".join(text.split()).lower()
        hit = next((e for e in xm.EXTRA if "".join(e["name"].split()).lower() == key), None)
        if hit:
            return hit["coord"]
        try:
            from astroquery.simbad import SimbadClass
            sim = SimbadClass()
            sim.TIMEOUT = 30
            t = sim.query_object(text)
            if t is not None and len(t):
                cols = {c.lower(): c for c in t.colnames}
                return SkyCoord(float(t[cols["ra"]][0]) * u.deg, float(t[cols["dec"]][0]) * u.deg)
        except Exception as exc:
            hl.log_problem("rough position lookup", exc)
        try:   # Session 41c: the local sky library knows names too, when SIMBAD does not answer
            import aletheia_library as lib
            got = lib.by_name(text)
            if got:
                return SkyCoord(got[0] * u.deg, got[1] * u.deg)
        except Exception:
            pass
        if not typed:
            say(f"the Go to box ('{text}') is not a position; solving without it")
            return None
        # Session 41c: never solve blind for minutes when you DID type a position: say so at once
        raise ValueError(f"the rough position '{text}' was not understood (not RA Dec, not a G name, and no catalogue "
                         "answered for it). Type it as RA Dec, e.g. 13 08 -66 05, or as G304.4-3.1")

    def _lib_dirs(self):
        """Session 29: the sky library: a fast local copy for this session, kept in My Drive > Aletheia > library."""
        import tempfile
        local = Path("/content/aletheia_library") if Path("/content").is_dir() else \
            Path(tempfile.gettempdir()) / "aletheia_library"
        return local, self.base / "library"

    def _build_library(self):
        """Session 29: downloads every catalogue not yet in the library, one at a time (each saved to your Drive
        as soon as it is done, so an interrupted build simply carries on next time)."""
        import time
        import aletheia_library as lib
        t0 = time.time()

        def say(m):
            self.status.value = f"&nbsp;{m} ({time.time() - t0:.0f} s)"
        say("Sky library: starting (one step per catalogue; everything is kept in My Drive > Aletheia > library)")
        report = lib.build(self._lib_dirs(), say)
        bad = [f"{s}: {r}" for s, r in report if not isinstance(r, int)]
        got = sum(r for _, r in report if isinstance(r, int))
        self.status.value = (f"&nbsp;Sky library: {lib.summary()}. This run added {got:,} entries"
                             + (f"; {len(bad)} step(s) not done yet (tried again next time): "
                                + "; ".join(b[:80] for b in bad[:3]) if bad else "; complete.")
                             + f" ({time.time() - t0:.0f} s)")
        self.services.value = self._services()

    def _index_dirs(self):
        """Session 23e: where the astrometry.net index files live: a fast local folder for this session and
        My Drive > Aletheia > index, which keeps them for every later session."""
        import tempfile
        local = Path("/content/aletheia_index") if Path("/content").is_dir() else \
            Path(tempfile.gettempdir()) / "aletheia_index"
        return local, self.base / "index"

    def _hint_from_filename(self, filename, say):
        """Session 23b: a rough position from the file name when the box is empty: a PN G designation
        (PNG206.2+05.4), or an object name at its start (StDr_166_image_3.jpg -> StDr 166) found in the
        planetarynebulae.net list or SIMBAD. Returns a SkyCoord or None."""
        import re as _re
        stem = Path(str(filename or "")).stem
        g = pn_g_coord(stem)
        if g is not None:
            say(f"no rough position typed: using {stem[:30]} from the file name")
            return g
        words = [w for w in _re.split(r"[\s_\-.]+", stem) if w]
        if len(words) < 2 or not any(ch.isdigit() for ch in words[1]):
            return None
        tries = [" ".join(words[:2])] + ([" ".join(words[:3])] if len(words) > 2 and words[2].isdigit() else [])
        for name in tries:
            key = "".join(name.split()).lower()
            hit = next((e for e in xm.EXTRA if "".join(e["name"].split()).lower() == key), None)
            if hit:
                say(f"no rough position typed: using {hit['name']} (from the file name, planetarynebulae.net list)")
                return hit["coord"]
        try:
            import astropy.units as u
            from astropy.coordinates import SkyCoord
            from astroquery.simbad import SimbadClass
            say(f"no rough position typed: looking up {tries[0]} (from the file name) in SIMBAD...")
            sim = SimbadClass()
            sim.TIMEOUT = 30
            t = sim.query_object(tries[0])
            if t is not None and len(t):
                cols = {c.lower(): c for c in t.colnames}
                say(f"no rough position typed: using {tries[0]} (from the file name, SIMBAD)")
                return SkyCoord(float(t[cols["ra"]][0]) * u.deg, float(t[cols["dec"]][0]) * u.deg)
        except Exception as exc:
            hl.log_problem("rough position from the file name", exc)
        return None

    def _mine_circle(self, ra, dec, radius_arcmin):
        """Session 44: Analyse circle turns the circle into a picture of its own ("<picture> - Circle N"), solves it
        again from the circle's centre and runs every step on it (see _circle_space)."""
        if self.mine_sol is None:
            return self._mine_circle_here(ra, dec, radius_arcmin)
        self._threaded(lambda: self._circle_space(float(ra), float(dec), float(radius_arcmin)), "Analyse circle")()

    def _circle_space(self, ra, dec, r):
        import time as _t
        import astropy.units as u
        from astropy.coordinates import SkyCoord
        import aletheia_circle as circ
        parent = self.mine_sol
        pname = Path(parent["path"]).name
        snap = self._snapshot()      # Session 44b: the original picture and its results come back afterwards
        try:
            self._circle_work(ra, dec, r, parent, pname)
        finally:
            got = self._circle_capture() if getattr(self, "_circle_ok", False) else None
            self._restore(snap)
            self._record_show()
            if self.mine_sol is not None and self.mine_finds is None:      # Session 53: the circle ended that search
                self._find_start()
            elif self.mine_sol is not None and self.mine_finds:            # Session 55: ... or the look into other surveys
                self._seen_start()
            # Session 44d: you drew the circle on the original: its buttons now work on that area too
            if self.mine_sol is not None and Path(self.mine_sol["path"]).name == pname:
                self.mine_circle, self.mine_points = (ra, dec, r), (list(self.mine_points) + [(ra, dec)])[-20:]
                d = ac.describe(ac.parse_position(f"{ra:.6f} {dec:+.6f}"))
                self.pos.value = self._pos_auto = f"{d['ra_hms']} {d['dec_dms']}"
            if got is not None:
                self._circle_window(got)
                self._sec("picture")          # under the window: your picture, not the circle's last step
                self.mine_status.value = (f"&nbsp;{got['name']} is open in its own window over {html_escape(pname)}. "
                                          "Minimise it to see your original picture and its details; close it when "
                                          "done (its picture stays in your image list).")

    CIRCLE_KEEP = {"_worker", "_worker_name", "_busy", "_job_running", "_job_lock", "_stop_req", "_in_job",
                   "_job_t0", "_job_shown", "_job_logged", "_hint_override", "_width_override", "_budget_override",
                   "_circle_layer", "_circle_wins", "_circle_ok", "_ws_chrome", "callbacks", "mine_paths",
                   "_neb_job", "_poll_ctx", "_poll_off", "_in_poll", "_next", "_next_lock", "_worker_on", "_worker_files",
                   "_job_live", "_job_id", "_job_word", "_next_view", "_solve_hook", "_find_id", "_find_proc"}

    def _snapshot(self):
        """Session 44b: everything on screen and in memory for the current picture (shallow: the objects
        themselves are kept, not copied; a later job replaces them rather than changing them)."""
        import ipywidgets as W
        attrs = dict(self.__dict__)
        wid = {}
        for k, v in attrs.items():
            if k in self.CIRCLE_KEEP:
                continue
            if isinstance(v, W.Output):
                wid[k] = ("outputs", v.outputs)
            elif isinstance(v, (W.HTML, W.Text, W.Textarea, W.Image, W.Label, W.Dropdown, W.Checkbox)):
                wid[k] = ("value", v.value)
            elif isinstance(v, W.Box):
                wid[k] = ("children", v.children)
        return attrs, wid

    def _restore(self, snap):
        import ipywidgets as W
        attrs, wid = snap
        for k, (what, val) in wid.items():
            w = attrs[k]
            try:
                if getattr(w, what) is not val and getattr(w, what) != val:
                    setattr(w, what, val)
            except Exception as exc:
                hl.log_problem(f"restore {k}", exc)
        for k, v in attrs.items():
            if k in self.CIRCLE_KEEP or isinstance(v, W.Widget):
                continue
            if self.__dict__.get(k) is not v:
                self.__dict__[k] = v
        try:
            self._pipe_refresh()
        except Exception:
            pass

    def _circle_capture(self):
        """What the circle's window shows: copies of the picture, the run card, Blink, measure, stars and emission,
        and the verdict and evidence."""
        import copy
        outs = [tuple(copy.deepcopy(o.outputs)) for o in (self.mine_all_out, self.mine_out, self.mine_cmp_out,
                                                        self.mine_meas_out, self.mine_neb_out)]
        return dict(name=str(self.mine_files.value), outs=outs, summary=self.summary.value,
                    title=getattr(self, "_circle_title", str(self.mine_files.value)))

    def _circle_window(self, got):
        """Session 44b: a window over the original picture, with a minimise and a close button; the original and
        its details stay underneath, unchanged."""
        import ipywidgets as W
        layer = getattr(self, "_circle_layer", None)
        if layer is None:
            return
        outs = []
        card, viewer, cmp_, meas, neb = got["outs"]
        secs = []
        for key, words, data in (("picture", "Picture", viewer), ("run", "Run all", card), ("measure", "Measure", meas),
                                 ("blink", "Blink", cmp_), ("stars", "Stars and emission", neb)):
            o = W.Output()                    # Session 49: one process at a time here too, with the same buttons
            o.outputs = data
            o.add_class(f"pv-{key}")
            outs.append(o)
            b = W.Button(description=words)
            b.add_class(f"cw-sec-{key}")
            if data:
                b.add_class("has")
            secs.append(b)
        strip = W.HBox(secs)
        strip.add_class("ws-secs")
        title = W.HTML(f"<div class='ws-cw-title'>{got['title']}</div>")
        mini = W.Button(description="\u2013", tooltip="Minimise (the original picture is underneath)")
        mini.add_class("ws-cw-min")
        close = W.Button(description="\u00d7", tooltip="Close this circle (its files stay in your uploads and results)")
        close.add_class("ws-cw-close")
        head = W.HBox([title, mini, close])
        head.add_class("ws-cw-head")
        # Session 44c: the window takes the place of your picture; its verdict and evidence go in the Verdict and
        # evidence panel on the right while it is open (your picture's come back when it is minimised or closed)
        body = W.VBox(outs)
        body.add_class("ws-cw-body")
        body.add_class("ws-cw-left")
        circle_summary = f"<div class='cw-note'>Showing: {got['title'].split('&nbsp;')[0]}</div>" + got["summary"]
        win = W.VBox([head, strip, body])
        win.add_class("ws-cw")
        win._cw_min, win._cw_summary = mini, circle_summary

        def set_open(w, on):
            b = getattr(w, "_cw_min", None)
            mine = getattr(w, "_cw_summary", None)
            if on and mine is not None and self.summary.value != mine:
                w._cw_prev = self.summary.value
                self.summary.value = mine
            elif not on and mine is not None and self.summary.value == mine:
                self.summary.value = getattr(w, "_cw_prev", "")
            if on:
                w.add_class("open")
                w.remove_class("min")
                if b is not None:
                    b.description = "\u2013"
                    b.remove_class("wide")
            else:
                w.remove_class("open")
                w.add_class("min")
                if b is not None:
                    b.description = "Open"
                    b.add_class("wide")

        def toggle(_b):
            if "open" in win._dom_classes:
                set_open(win, False)
            else:
                for other in layer.children:
                    set_open(other, False)
                set_open(win, True)
        mini.on_click(toggle)
        def do_close(_b):
            set_open(win, False)
            layer.children = tuple(c for c in layer.children if c is not win)
        close.on_click(do_close)
        for other in layer.children:
            set_open(other, False)
        set_open(win, True)
        layer.children = tuple(layer.children) + (win,)

    def _circle_work(self, ra, dec, r, parent, pname):
        import time as _t
        import astropy.units as u
        from astropy.coordinates import SkyCoord
        import aletheia_circle as circ
        self._circle_ok = False
        self.mine_status.value = f"&nbsp;Cutting the circle out of {html_escape(pname)}..."
        try:
            out = circ.make(parent, ra, dec, r, self._uploads())
        except Exception as exc:
            hl.log_problem("analyse circle: cut-out", exc)
            self.mine_status.value = (f"<span style='color:#EC8442'>&nbsp;Could not cut the circle out: "
                                      f"{html_escape(' '.join(str(exc).split())[:200])}</span>")
            return
        self._mine_list()
        self.mine_paths.setdefault(out["name"], out["path"])
        self.mine_files.options = list(self.mine_paths)
        self._worker_files.append(out["name"])
        self.mine_files.value = out["name"]
        width_deg = out["size"][0] * out["scale"] / 3600.0
        t0 = _t.time()
        self._hint_override, self._width_override, self._budget_override = SkyCoord(ra * u.deg, dec * u.deg), width_deg, 30
        try:
            self._mine_run()       # solved again, on its own, from the circle's centre
        finally:
            self._hint_override = self._width_override = self._budget_override = None
        solved_alone = self.mine_sol is not None and Path(self.mine_sol["path"]).name == out["name"]
        if not solved_alone:
            # its own solve did not match in time: the position comes from the parent picture's solution
            from astropy.io import fits
            folder = self.base / "results" / "solved"
            folder.mkdir(parents=True, exist_ok=True)
            fits.PrimaryHDU(header=out["wcs_header"]).writeto(folder / f"{Path(out['name']).stem}_solved.fits",
                                                              overwrite=True)
            self._mine_run()
            if self.mine_sol is None or Path(self.mine_sol["path"]).name != out["name"]:
                return
            self.mine_sol["method"] = f"position from {pname} (its own solve did not match within 30 s)"
            how = "position taken from the parent picture"
        else:
            from astropy.wcs import WCS
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                wd = WCS(out["wcs_header"], naxis=2)
            H, W_ = self.mine_sol["disp"].shape
            c_alone = self.mine_sol["centre"]
            pr, pd = wd.all_pix2world((W_ - 1) / 2.0, (H - 1) / 2.0, 0)
            off = c_alone.separation(SkyCoord(float(pr) * u.deg, float(pd) * u.deg)).arcsec
            how = f"solved on its own in {_t.time() - t0:.0f} s; agrees with {pname} within {off:.1f}\""
        self.mine_sol["circle_of"] = pname
        self.mine_circle, self.mine_points = (ra, dec, r), [(ra, dec)]
        self.mine_status.value = (f"&nbsp;<b>Circle {out['n']}</b> of {html_escape(pname)} is now its own picture "
                                  f"({out['size'][0]} x {out['size'][1]} px, enlarged x{out['upscale']:.1f}; {how}). "
                                  "Running every step on it...")
        self._action_log(f"Circle {out['n']} of {pname}: {how}")
        d = ac.describe(ac.parse_position(f"{ra:.6f} {dec:+.6f}"))
        self._circle_title = (f"<b>Circle {out['n']}</b> of {html_escape(pname)} &nbsp;·&nbsp; {d['pn_g']} &nbsp;·&nbsp; "
                              f"{2 * r:.1f}' across &nbsp;·&nbsp; {how}")
        self._full_run()
        self._circle_ok = True

    def _mine_circle_here(self, ra, dec, radius_arcmin):
        """Session 21: the circle you drew on your image. Its centre is analysed with the circle's diameter as the
        object size, and the report rings exactly your circle."""
        ra, dec, r = float(ra), float(dec), float(radius_arcmin)
        self.mine_circle = (ra, dec, r)
        self.mine_points = (self.mine_points + [(ra, dec)])[-20:]
        self.size.value = f"{2 * r:.2f}"
        self._analyse_at(ra, dec, None, f"your circle ({2 * r:.2f}' across)", keep_size=True)

    def _mine_picked(self, ra, dec):
        self.mine_points = (self.mine_points + [(float(ra), float(dec))])[-20:]
        if self.mine_auto.value:
            self._analyse_at(ra, dec, None, "the point you clicked")
            return
        d = ac.describe(ac.parse_position(f"{float(ra):.6f} {float(dec):+.6f}"))
        self.pos.value = self._pos_auto = f"{d['ra_hms']} {d['dec_dms']}"
        self.status.value = f"&nbsp;Position set from your image ({d['pn_g']}): give a size if you know it, then " \
                            "press Analyse field"

    def _context(self, size):
        """Session 49: facts about the place that the verdict needs: is the object the catalogued remnant itself, and is
        anything there in your own picture."""
        k = self.result["known"]
        k["size_arcmin"] = size
        for o in k.get("around") or []:
            if o["sep_arcmin"] <= (max(1.0, 0.4 * size) if size else 0.5):
                k["is_object"] = o
                break
        try:
            inside = self.mine_sol is not None and self.mine.layout.display != "none"
            if inside:
                k["seen"] = next((v for lab, _c, v in self._target_rows() if lab == "Your image"), None)
        except ValueError:        # the position is outside your picture: nothing to say
            pass
        except Exception as exc:
            hl.log_problem("verdict: your own picture", exc)

    def _stands_out(self, ra, dec, rad):
        """Session 49: does this glow really stand out from the sky in your own picture? (None when it cannot be told)"""
        import astropy.units as u
        from astropy.coordinates import SkyCoord
        import aletheia_compare as cm
        try:
            fov = pn.field_of_view(2 * rad)
            grey, _, cov = cm.resample(self.mine_sol, pn.grid_wcs(SkyCoord(ra * u.deg, dec * u.deg), fov, 400), 400)
            return cm.visibility({}, grey, fov, 2 * rad)[0][2] in ("clearly visible", "faint")
        except Exception as exc:
            hl.log_problem("run everything: does the glow stand out", exc)
            return None

    def _smudge_target(self):
        """Session 44d: nothing clicked or drawn: the most nebula-like isolated glow the smudge finder sees in the
        picture (ra, dec, radius_arcmin, how), or None."""
        best = next((q for q in self._find_wait() or [] if q["grade"] == "A" and not q["known"] and not q["inside"]), None)
        if best is not None:             # Session 53: the clearest small round glow found at full size
            return (best["ra"], best["dec"], max(0.1, 1.3 * best["diameter_arcsec"] / 120.0),
                    f"find {best['n']}, the clearest round glow in your picture (see Finds; press another one to choose it)")
        try:
            import aletheia_smudge as sm
            self.mine_status.value = "&nbsp;Nothing clicked: looking for the most nebula-like glow in your picture..."
            cands, _info = up.waited(lambda: sm.find(self.mine_sol), 300, "smudge finder")
            cands = [c for c in cands if c.get("score", 0) >= 0.35]
            if not cands:
                return None
            cands.sort(key=lambda c: -c["score"])
            c = next((c for c in cands[:8] if self._stands_out(c["ra"], c["dec"], max(0.3, 1.3 * c["radius_arcsec"] / 60.0))
                      is not False), None)           # Session 49: a "glow" that is only sky noise is never the object
            if c is None:
                return None
            return (c["ra"], c["dec"], max(0.3, 1.3 * c["radius_arcsec"] / 60.0),
                    f"the most nebula-like glow found (score {c['score']:.2f}; click elsewhere to choose another)")
        except Exception as exc:
            hl.log_problem("run everything: smudge finder", exc)
            return None

    def _need_position(self, what):
        """Session 44d: a button that needs an analysed position. If none is analysed yet but your picture has a
        clicked point, a drawn circle or a named object in it, that is analysed first. True when ready."""
        if self.result is not None:
            return True
        if self.mine_sol is None:
            self.mine_status.value = f"&nbsp;{what}: open and Solve a picture first, or type a position in Go to and press Analyse"
            return False
        tgt = self._full_target()
        if tgt is None:
            self.mine_status.value = (f"<span style='color:#EC8442'>&nbsp;{what}: click the nebula on your picture "
                                      "first (or draw a circle round it, or press Run all and Aletheia picks the "
                                      "most nebula-like glow)</span>")
            return False
        ra, dec, rad, how = tgt
        self._analyse_at(ra, dec, None, how, keep_size=rad is not None)
        return self.result is not None

    def _analyse_at(self, ra, dec, cut_arcmin, what, keep_size=False):
        """Fills the search boxes and runs the full analysis (catalogues, imposters, central star, surveys)."""
        if self._busy:
            self.status.value = "&nbsp;Still busy with the previous search: click again when it has finished"
            return
        d = ac.describe(ac.parse_position(f"{float(ra):.6f} {float(dec):+.6f}"))
        self.pos.value = self._pos_auto = f"{d['ra_hms']} {d['dec_dms']}"
        self.cut.value = f"{cut_arcmin:.0f}" if cut_arcmin else ""
        if not keep_size and self.mine_circle is not None:   # a plain click after a circle: the circle's size no longer applies
            self.size.value = ""
        self.status.value = f"&nbsp;Searching the surveys at {what} ({d['pn_g']})..."
        try:
            self.run()
        except Exception as exc:   # never leave the screen locked
            hl.log_problem(f"search at {what}", exc)
            self._busy = False
            self.status.value = f"<span style='color:#EC8442'>&nbsp;Search at {what} failed: " \
                                f"{' '.join(str(exc).split())[:140]}</span>"

    def _measure_here(self, r):
        """The measurement, if it belongs to the position being reported (within half its size or 5")."""
        m = self.mine_meas
        if m is None or r is None:
            return None
        return m if m["centre"].separation(r["coord"]).arcsec <= max(5.0, 0.5 * m["major10"]) else None

    def _report(self):
        """Session 14: one PDF with summary, finding chart, survey overview and credits."""
        if self.result is None or self._busy:
            return
        r = self.result
        self._working(True)
        try:
            self._report_inner(r)
        finally:
            self._working(False)

    def _report_inner(self, r, offer=True):
        if not any(self.panel.get(k, {}).get("status") == "ok" for k in rp.FINDER_KEYS):
            self.status.value = "&nbsp;Fetching an optical image for the finding chart..."
            todo = [x for x in self.registry if x["key"] in rp.FINDER_KEYS and self._covered(x["key"])][:1]
            if todo:
                self.panel.update(pn.fetch_panel_parallel(r["coord"], self.fov, todo, 400, self.fetcher, 1))
        self.status.value = "&nbsp;Writing the candidate report..."
        name = r["desc"]["pn_g"].replace(" ", "")
        mine = dict(sol=self.mine_sol, points=self.mine_points, known=self.mine_known,
                    circle=self.mine_circle, measure=self._measure_here(r),
                    credit_line=self._credit_line()) if self.mine_sol else None
        out = rp.build_report(self.base / "results" / "reports" / f"{name}.pdf", r, self.card, self.panel,
                              self.diffs, self.fov, summary_lines(r), RANK_ACCURACY, user_image=mine)
        where = self._export(out["path"]) if offer else None
        self.status.value = (f"&nbsp;Saved {name}.pdf ({out['pages']} pages) in " + (where or "Aletheia/results/reports")
                             + (" with your image on page 2" if out.get("user_image") else
                                (" (your image does not contain this position, so it is not included)" if mine else "")))
        if not offer:
            return out
        if self.web:
            self._offer(out["path"], "application/pdf")
            return
        try:
            from google.colab import files
            files.download(out["path"])
        except Exception:
            pass
        return out

    # ----------------------------------------------------------------- submission pack (Session 23)
    def _toggle_pack(self):
        box = self.pack_box.layout
        box.display = None if box.display == "none" else "none"

    def _pack_settings(self):
        st = {k: (w.value or "").strip() for k, w in self.pack_fields.items()}
        try:
            ds.save_settings(self.base, st)
        except Exception as exc:   # the pack still works without saving the details
            hl.log_problem("submission pack: saving details", exc)
        return st

    def _pack(self, offer=True):
        self._now("PACK")
        if self.result is None:
            self.status.value = "&nbsp;Analyse a field first: the pack is made from the analysis on screen"
            return
        if self._busy:
            self.status.value = "&nbsp;Busy with another job: please wait for it to finish"
            return
        r = self.result
        st = self._pack_settings()
        if self._credit_line():   # Session 35: the photographer goes into the dossier and the emails
            st = dict(st, image_credit=self._credit_line())
        name = r["desc"]["pn_g"].replace(" ", "")
        folder = self.base / "results" / "packs" / f"{name}_pack"
        self._busy = True
        self._working(True)
        try:
            if folder.exists():
                shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True, exist_ok=True)
            self._set_progress(10, "Submission pack: writing the report...")
            out = self._report_inner(r, offer=False)
            shutil.copyfile(out["path"], folder / Path(out["path"]).name)
            self._set_progress(55, "Submission pack: survey images...")
            surveys = self._write_cutouts(folder / "survey_images") if self.panel else []
            self._set_progress(85, "Submission pack: dossier and draft emails...")
            vis = None
            try:   # Session 25: your image against the surveys, as a picture and a table
                view = self._compare_view()
                if view is not None:
                    import aletheia_compare as cm
                    (folder / "survey_images").mkdir(parents=True, exist_ok=True)
                    (folder / "survey_images" / "your_image_vs_surveys.png").write_bytes(
                        cm.figure_png(view, self.panel, f"{r['desc']['pn_g']}: your image and the surveys"))
                    vis = view["rows"]
            except Exception as exc:
                hl.log_problem("pack: comparison with surveys", exc)
            if self.mine_neb is not None:   # Session 26: the star-removed and emission views, if made
                try:
                    import aletheia_starless as sl
                    (folder / "survey_images").mkdir(parents=True, exist_ok=True)
                    (folder / "survey_images" / "your_image_stars_and_emission.png").write_bytes(
                        sl.figure_png(self.mine_neb["views"], f"{r['desc']['pn_g']}: your image"))
                except Exception as exc:
                    hl.log_problem("pack: stars and emission views", exc)
            stars = [cs.describe_star(s) for s in (r.get("cspn") or {}).get("stars", [])[:5]]
            mine_name = Path(self.mine_sol["path"]).name if (self.mine_sol and out.get("user_image")) else None
            checks = ds.write_pack(folder, r, sc.scorecard_text(self.card), stars, summary_lines(r), st,
                                   circle=self.mine_circle, surveys_ok=surveys, user_image_name=mine_name,
                                   card_best=(self.card or {}).get("best"), report_name=Path(out["path"]).name,
                                   measure=self._measure_here(r), visibility=vis)
            z = shutil.make_archive(str(folder), "zip", folder)
            self._set_progress(100, "")
        finally:
            self._working(False)
            self._busy = False
        todo = [t for ok, t in checks if ok is False]
        where = self._export(z, "Submission packs")
        self.status.value = (f"&nbsp;Saved {Path(z).name} in " + (where or "Aletheia/results/packs")
                             + (f"<br><span style='color:#EC8442'>&nbsp;Still to do: {', '.join(todo)}</span>"
                                if todo else " (checklist complete)"))
        self.last_pack = dict(zip=z, todo=todo, folder=folder)
        if not offer:
            return
        if self.web:
            self._offer(z, "application/zip")
            return
        try:
            from google.colab import files
            files.download(z)
        except Exception:
            pass


# --------------------------------------------------------------------------- live sky viewer (Session 10c)
# Pinned stable version (Session 16b): "latest" moved to a 3.9 beta that broke the live view.
# Tried in order; the label of the one that loaded is shown under the viewer.
ALADIN_JS = [("Aladin Lite 3.8.2 (CDS)", "https://aladin.cds.unistra.fr/AladinLite/api/v3/3.8.2/aladin.js"),
             ("Aladin Lite 3.8.2 (jsDelivr)", "https://cdn.jsdelivr.net/npm/aladin-lite@3.8.2/dist/aladin.js"),
             ("Aladin Lite latest (CDS)", "https://aladin.cds.unistra.fr/AladinLite/api/v3/latest/aladin.js")]


def survey_stats(item, bins=120, zlo=-6.0, zhi=60.0):
    """Sky level, noise and a small histogram from the preview cutout (sets the live cuts in data units)."""
    d = item.get("data")
    if d is None or d.ndim != 2:
        return None
    f = np.isfinite(d)
    if not f.any():
        return None
    med = float(np.median(d[f]))
    sig = float(pn._robust_sigma(d[f] - med)) or 1.0
    h, _ = np.histogram(np.clip((d[f] - med) / sig, zlo, zhi), bins=bins, range=(zlo, zhi))
    return dict(med=med, sig=sig, hist=[int(v) for v in h], zlo=zlo, zhi=zhi)


def live_viewer_html(uid, coord, fov_arcmin, layers, start_index=0, ring_arcmin=None, marks=None, width=760):
    """Aladin Lite v3 embedded with all of its own controls hidden. Everything runs in the browser:
    black/white point (in sky-noise units), midtones (gamma), stretch, colour map, invert, blur,
    per-survey settings, survey menu with previous/next, RA/Dec readout, ring and candidate markers.
    layers: list of dict(id, label, fits, colour, stats or None)."""
    import json
    cfg = dict(ra=float(coord.ra.deg), dec=float(coord.dec.deg), fov=float(fov_arcmin) / 60.0, layers=layers,
               start=int(start_index), ring=(float(ring_arcmin) / 120.0 if ring_arcmin else None),
               marks=marks or [], js=[u for _, u in ALADIN_JS], jsl=[l for l, _ in ALADIN_JS])
    return """
<style>
 #W{uid} .aladin-logo-container, #W{uid} .aladin-logo {{ display:none !important; }}
 #W{uid} label {{ color:#A3A8AE; font-size:12px; display:block; margin-top:10px; }}
 #W{uid} input[type=range] {{ width:230px; accent-color:#EC8442; }}
 #W{uid} select {{ background:#15181B; color:#E6E2D8; border:1px solid rgba(255,255,255,0.12); border-radius:0;
   padding:6px 10px; color-scheme:dark; }}
 #W{uid} select option {{ background:#15181B; color:#E6E2D8; }}
 #W{uid} .aladin-input-text {{ background:rgba(28,28,30,0.78) !important; color:#E6E2D8 !important; }}
</style>
<div id="W{uid}" style="display:flex;gap:14px;align-items:flex-start">
 <div>
  <div style="margin-bottom:6px">
   <button id="P{uid}">&#9664;</button>
   <select id="S{uid}"></select>
   <button id="N{uid}">&#9654;</button>
   <span style="color:#A3A8AE;font-family:monospace;font-size:11px">&nbsp;wheel = zoom · drag = pan</span>
  </div>
  <div id="A{uid}" style="width:{w}px;height:{w}px;background:#000"></div>
  <div id="C{uid}" style="font-family:monospace;color:#EC8442;margin-top:4px">RA --  Dec --</div>
  <div id="E{uid}" style="font-family:monospace;color:#EC8442;font-size:11px"></div>
  <div id="V{uid}" style="font-family:monospace;color:#555;font-size:10px"></div>
 </div>
 <div style="min-width:250px">
  <label>Black point (sky sigma) <span id="bv{uid}"></span></label><input id="b{uid}" type="range" min="0" max="8" step="0.25">
  <label>White point (sky sigma) <span id="wv{uid}"></span></label><input id="w{uid}" type="range" min="2" max="80" step="0.5">
  <label>Midtones (gamma) <span id="gv{uid}"></span></label><input id="g{uid}" type="range" min="0.2" max="3" step="0.05">
  <canvas id="H{uid}" width="240" height="56" style="display:block;margin-top:8px;background:rgba(28,28,30,0.7)"></canvas>
  <label>Stretch</label><select id="t{uid}"><option>asinh</option><option>sqrt</option><option>log</option><option>linear</option><option>pow2</option></select>
  <label>Colour map</label><select id="m{uid}"><option>grayscale</option><option>native</option><option>viridis</option><option>inferno</option><option>cubehelix</option><option>redtemperature</option></select>
  <label><input id="r{uid}" type="checkbox" style="width:auto"> Invert</label>
  <label>Blur (viewing aid) <span id="lv{uid}"></span></label><input id="l{uid}" type="range" min="0" max="4" step="0.25">
  <div style="margin-top:8px"><button id="R{uid}">Reset this survey</button></div>
  <div id="I{uid}" style="color:#6E6E73;font-family:monospace;font-size:11px;margin-top:8px;max-width:250px"></div>
 </div>
</div>
<script>
(function() {{
 const cfg = {cfg};
 const $ = (k) => document.getElementById(k + "{uid}") || {{style: {{}}, value: "", textContent: "", innerHTML: "", classList: {{add() {{}}, remove() {{}}, toggle() {{}}}}, addEventListener() {{}}}};   // Session 44: never throws after the view was replaced
 const err = (m) => {{ $("E").textContent = m; }};
 const settings = {{}};
 const defaults = (L) => ({{black: 2, white: 10, gamma: 1, stretch: L.colour ? "linear" : "asinh",
                            cmap: L.colour ? "native" : "grayscale", invert: false, blur: 0}});
 let al = null, idx = cfg.start, cache = {{}};
 function fmtRA(d) {{ let h = d / 15, H = Math.floor(h), m = (h - H) * 60, M = Math.floor(m), S = (m - M) * 60;
   if (S >= 59.995) {{ S = 0; M += 1; }} if (M >= 60) {{ M = 0; H = (H + 1) % 24; }}
   return String(H).padStart(2, "0") + ":" + String(M).padStart(2, "0") + ":" + S.toFixed(2).padStart(5, "0"); }}
 function fmtDec(d) {{ const s = d < 0 ? "-" : "+"; d = Math.abs(d); let D = Math.floor(d), m = (d - D) * 60, M = Math.floor(m), S = (m - M) * 60;
   if (S >= 59.95) {{ S = 0; M += 1; }} if (M >= 60) {{ M = 0; D += 1; }}
   return s + String(D).padStart(2, "0") + ":" + String(M).padStart(2, "0") + ":" + S.toFixed(1).padStart(4, "0"); }}
 function cuts(L, st) {{  // black/white point in sky-noise units -> data units (needs preview stats)
   if (!L.stats) return null;
   return [L.stats.med - st.black * L.stats.sig, L.stats.med + st.white * L.stats.sig];
 }}
 function drawHist(L, st) {{
   const c = $("H"), g = c.getContext("2d"); g.fillStyle = "#0a0a0a"; g.fillRect(0, 0, c.width, c.height);
   if (!L.stats) {{ g.fillStyle = "#555"; g.fillText("no histogram for colour surveys", 10, 30); return; }}
   const h = L.stats.hist, mx = Math.max(...h.map(v => Math.log1p(v))) || 1, bw = c.width / h.length;
   g.fillStyle = "#8c8c8c";
   h.forEach((v, i) => {{ const y = Math.log1p(v) / mx * (c.height - 4); g.fillRect(i * bw, c.height - y, Math.max(1, bw), y); }});
   const X = (z) => (Math.min(Math.max(z, L.stats.zlo), L.stats.zhi) - L.stats.zlo) / (L.stats.zhi - L.stats.zlo) * c.width;
   g.fillStyle = "#EC8442"; g.fillRect(X(-st.black), 0, 2, c.height);
   g.fillStyle = "#EC8442"; g.fillRect(X(st.white), 0, 2, c.height);
 }}
 function layerFor(L) {{
   if (cache[L.id]) return cache[L.id];
   let s;
   if (typeof A.imageHiPS === "function") s = A.imageHiPS(L.id, {{imgFormat: L.fits ? "fits" : "jpeg"}});
   else {{ s = al.newImageSurvey(L.id); if (L.fits && s.setImageFormat) {{ try {{ s.setImageFormat("fits"); }} catch (e) {{}} }} }}
   cache[L.id] = s; return s;
 }}
 function apply() {{
   const L = cfg.layers[idx], st = settings[L.id] || (settings[L.id] = defaults(L));
   $("b").value = st.black; $("w").value = st.white; $("g").value = st.gamma; $("t").value = st.stretch;
   $("m").value = st.cmap; $("r").checked = st.invert; $("l").value = st.blur;
   $("bv").textContent = st.black; $("wv").textContent = st.white; $("gv").textContent = st.gamma; $("lv").textContent = st.blur + " px";
   ["b", "w", "g"].forEach(k => $(k).disabled = !L.stats);
   const s = al ? al.getBaseImageLayer() : null;
   if (s) {{
     try {{ s.setColormap(st.cmap, {{stretch: st.stretch, reversed: st.invert}}); }} catch (e) {{ err("colour map: " + e); }}
     const c = cuts(L, st); if (c) {{ try {{ s.setCuts(c[0], c[1]); }} catch (e) {{ err("cuts: " + e); }} }}
     if (typeof s.setGamma === "function") {{ try {{ s.setGamma(st.gamma); }} catch (e) {{}} }}
   }}
   $("A").style.filter = st.blur > 0 ? `blur(${{st.blur}}px)` : "none";
   $("I").textContent = L.label + (L.stats ? "" : " (colour survey: black/white/midtones not used)") + (L.fits ? " · full-depth FITS tiles" : "");
   drawHist(L, st);
 }}
 function show(i) {{
   idx = (i + cfg.layers.length) % cfg.layers.length; $("S").value = String(idx);
   const L = cfg.layers[idx];
   try {{ al.setImageLayer(layerFor(L)); }} catch (e) {{ err("could not load " + L.label + ": " + e); }}
   apply();
 }}
 function wire() {{
   cfg.layers.forEach((L, i) => {{ const o = document.createElement("option"); o.value = String(i); o.textContent = L.label; $("S").appendChild(o); }});
   $("S").onchange = () => show(parseInt($("S").value));
   $("P").onclick = () => show(idx - 1); $("N").onclick = () => show(idx + 1);
   const upd = (k, key, conv) => {{ $(k).oninput = () => {{ const L = cfg.layers[idx]; settings[L.id][key] = conv($(k)); apply(); }}; }};
   upd("b", "black", e => parseFloat(e.value)); upd("w", "white", e => parseFloat(e.value)); upd("g", "gamma", e => parseFloat(e.value));
   upd("t", "stretch", e => e.value); upd("m", "cmap", e => e.value); upd("r", "invert", e => e.checked); upd("l", "blur", e => parseFloat(e.value));
   $("R").onclick = () => {{ const L = cfg.layers[idx]; settings[L.id] = defaults(L); apply(); }};
   $("A").addEventListener("mousemove", (ev) => {{
     const r = $("A").getBoundingClientRect(); let p = null;
     try {{ p = al.pix2world(ev.clientX - r.left, ev.clientY - r.top); }} catch (e) {{}}
     $("C").textContent = p ? "RA " + fmtRA(p[0]) + "   Dec " + fmtDec(p[1]) + "   (" + p[0].toFixed(5) + ", " + p[1].toFixed(5) + ")" : "RA --  Dec --";
   }});
 }}
 function start() {{
   A.init.then(() => {{
     al = A.aladin("#A{uid}", {{target: cfg.ra + " " + cfg.dec, fov: cfg.fov, projection: "TAN",
       showLayersControl: false, showGotoControl: false, showZoomControl: false, showFullscreenControl: false,
       showProjectionControl: false, showCooGridControl: false, showSimbadPointerControl: false,
       showShareControl: false, showContextMenu: false, showFrame: false, showReticle: false}});
     if (cfg.ring) {{ const ov = A.graphicOverlay({{color: "#E8A33D", lineWidth: 1}}); al.addOverlay(ov); ov.add(A.circle(cfg.ra, cfg.dec, cfg.ring)); }}
     if (cfg.marks.length) {{
       const cat = A.catalog({{name: "candidates", shape: "circle", color: "#E8A33D", sourceSize: 16, labelColumn: "n", labelColor: "#E8A33D"}});
       al.addCatalog(cat); cat.addSources(cfg.marks.map(m => A.source(m.ra, m.dec, {{n: m.n}})));
     }}
     show(cfg.start);
   }}).catch(e => err("sky viewer failed to start: " + e));
 }}
 wire();
 function load(i) {{   // pinned version first; next source only if one fails
   if (i >= cfg.js.length) {{ err("could not load the sky viewer (no internet?)"); return; }}
   const sc = document.createElement("script"); sc.src = cfg.js[i]; sc.charset = "utf-8";
   sc.onload = () => {{ if (window.A && window.A.init) {{ $("V").textContent = "viewer: " + cfg.jsl[i]; start(); }}
                       else load(i + 1); }};
   sc.onerror = () => load(i + 1); document.head.appendChild(sc);
 }}
 if (window.A && window.A.init) start(); else load(0);
}})();
</script>""".format(uid=uid, w=width, cfg=json.dumps(cfg))
