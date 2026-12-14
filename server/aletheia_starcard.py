"""
aletheia_starcard: the central-star window (Session 32).

For a candidate central star (CSPN) of a nebula it gathers, from Gaia on your own disk (aletheia_xpsd) plus
whatever the online steps already found (white dwarf catalogue, GALEX, Bailer-Jones distances):
  * colour and brightness, and a TEMPERATURE estimate from the Gaia colour (a lower limit: dust only makes a
    star look redder, so the real star is at least this hot; above about 30,000 K the colour stops changing);
  * DISTANCE from the parallax, with a range from the parallax quality tier stored in the PixInsight files;
  * ABSOLUTE brightness, the nebula's real size at that distance, the speed across the sky;
  * where the star falls on the Hertzsprung-Russell diagram, drawn against the stars around it;
  * the Gaia BP/RP spectrum when the star is bright enough to have one in your files.
Everything is a catalogue value or a simple calculation from one; nothing is corrected for dust, and every
estimate says so. Reference curves on the diagram are approximate (labelled as such).
"""
import base64
import io
import math

import numpy as np

import aletheia_xpsd as xp

# Approximate intrinsic Gaia BP-RP against temperature. Cooler than 10,700 K: Pecaut & Mamajek (2013,
# table version 2022, dwarfs). Hotter: approximate values for hot stars (blackbody-like colours flatten out);
# the Helix central star (about 100,000 K, little dust) shows BP-RP = -0.59 in Gaia.
BPRP_TEFF = [(-0.60, 100000), (-0.53, 50000), (-0.45, 30000), (-0.33, 20000), (-0.22, 15000), (-0.16, 12300),
             (-0.120, 10700), (-0.037, 9700), (0.194, 8100), (0.377, 7220), (0.587, 6550), (0.823, 5770),
             (0.98, 5270), (1.43, 4450), (1.84, 3850), (2.6, 3400), (3.2, 3060)]
# Approximate reference sequences on the diagram (BP-RP, M_G)
MAIN_SEQUENCE = [(-0.45, -3.9), (-0.28, -1.2), (-0.12, 0.5), (0.0, 1.1), (0.19, 2.0), (0.38, 2.5), (0.59, 3.3),
                 (0.82, 4.6), (0.98, 5.9), (1.43, 7.2), (1.84, 8.3), (2.6, 10.3), (3.2, 12.7)]
WHITE_DWARFS = [(-0.55, 8.6), (-0.45, 10.0), (-0.2, 11.0), (0.0, 11.8), (0.4, 13.0), (0.9, 14.5), (1.3, 15.6)]
CSPN_ZONE = dict(bprp=(-0.75, 0.6), mg=(-2.0, 9.0))   # where known central stars sit (approximate, with dust)
FIELD_RADIUS_DEG = 15 / 60.0                           # stars drawn behind the candidates


def teff_from_colour(bprp):
    """(estimate in K, text). The estimate is a lower limit when dust is present."""
    if bprp is None or not np.isfinite(bprp):
        return None, "no Gaia colour"
    xs = [c for c, _ in BPRP_TEFF]
    if bprp <= xs[0]:
        return 100000, "at least about 100,000 K (bluer than the bluest reference colour)"
    if bprp >= xs[-1]:
        return 3000, "cool (about 3,000 K or less)"
    t = float(np.exp(np.interp(bprp, xs, [math.log(v) for _, v in BPRP_TEFF])))
    if bprp <= -0.45:
        return t, (f"very hot: at least about {round(t, -3):,.0f} K. Above about 30,000 K Gaia colours barely "
                   "change, so the star could be much hotter")
    if bprp <= 0.0:
        return t, f"hot: about {round(t, -2):,.0f} K or hotter (dust would make it look cooler than it is)"
    return t, (f"about {round(t, -2):,.0f} K if there is no dust; dust makes stars look redder, so a reddened hot "
               "star can also look like this")


def distance_from_parallax(plx, flags):
    """dict(d, lo, hi, quality, err_band, text) in parsecs, or None when the parallax says nothing useful."""
    if plx is None or not np.isfinite(plx):
        return None
    lo_e, hi_e = xp.parallax_error_band(flags)
    tier = next(k for k, v in xp.PARX_ERR.items() if v == (lo_e, hi_e))
    e = hi_e if hi_e is not None else 2.0                    # conservative: the top of the tier
    if plx <= 0 or plx / e < 3:
        return dict(d=None, lo=1000.0 / (plx + e) if plx + e > 0 else None, hi=None, quality=tier, err=e,
                    text=(f"parallax {plx:.2f} mas, error up to about {e:.2f} mas: too uncertain for a distance"
                          + (f"; farther than about {1000.0 / (plx + e):,.0f} pc" if plx + e > 0 else "")))
    d, lo = 1000.0 / plx, 1000.0 / (plx + e)
    hi = 1000.0 / (plx - e) if plx - e > 0 else None
    rng = f"{lo:,.0f} to {hi:,.0f} pc" if hi else f"more than {lo:,.0f} pc"
    return dict(d=d, lo=lo, hi=hi, quality=tier, err=e,
                text=f"about {d:,.0f} pc ({rng}; 1/parallax, parallax {plx:.3f} mas, {tier} quality)")


def nearest(stars, ra, dec, max_arcsec=1.5):
    if not stars or not len(stars.get("ra", [])):
        return None
    sep = xp.separation_deg(ra, dec, stars["ra"], stars["dec"]) * 3600
    i = int(np.argmin(sep))
    if sep[i] > max_arcsec:
        return None
    return {k: (v[i].item() if hasattr(v[i], "item") else v[i]) for k, v in stars.items()} | {"sep_match": float(sep[i])}


def star_facts(cand, centre_ra, centre_dec, size_arcmin, local=None, apass=None):
    """Everything the window shows about one candidate. cand: a star dict from aletheia_cspn (keys G, bp_rp,
    plx, coord, sep, p_wd, teff, dist...). local: Gaia dict of the nebula area from the local files."""
    ra, dec = cand["coord"].ra.deg, cand["coord"].dec.deg
    g = nearest(local, ra, dec) if local else None
    G = g["g"] if g else cand.get("G")
    bp_rp = (g["bp"] - g["rp"]) if g and np.isfinite(g["bp"]) and np.isfinite(g["rp"]) else cand.get("bp_rp")
    plx = g["plx"] if g else cand.get("plx")
    flags = g["flags"] if g else 0
    pmra, pmdec = (g["pmra"], g["pmdec"]) if g else (None, None)
    facts = dict(ra=ra, dec=dec, G=G, bp_rp=bp_rp, plx=plx, flags=flags, pmra=pmra, pmdec=pmdec,
                 offset=cand.get("sep"), rank=cand.get("rank"), source=cand.get("source"),
                 catalogued=bool(cand.get("cspn")), cspn_note=cand.get("cspn_note", ""))
    facts["teff_colour"], facts["teff_text"] = teff_from_colour(bp_rp)
    if cand.get("teff"):
        facts["teff_wd"] = cand["teff"]
        facts["teff_wd_text"] = (f"{cand['teff']:,.0f} K from the white dwarf catalogue (Gentile Fusillo et al. "
                                 "2021, model fit)" + (f", log g {cand['logg']:.2f}" if cand.get("logg") else ""))
    dist = distance_from_parallax(plx, flags) if g else None
    if cand.get("dist") and cand.get("dist_source") != "parallax":   # Bailer-Jones et al. 2021 (online step)
        dist = dict(d=cand["dist"], lo=cand.get("dist_lo"), hi=cand.get("dist_hi"), quality="Bailer-Jones",
                    text=(f"about {cand['dist']:,.0f} pc ({cand.get('dist_lo') or 0:,.0f} to "
                          f"{cand.get('dist_hi') or 0:,.0f} pc; Bailer-Jones et al. 2021)"))
    facts["distance"] = dist
    if dist and dist.get("d") and G is not None:
        facts["abs_G"] = G - 5 * math.log10(dist["d"] / 10.0)
        lo, hi = dist.get("lo"), dist.get("hi")
        facts["abs_G_range"] = (G - 5 * math.log10(hi / 10.0) if hi else None, G - 5 * math.log10(lo / 10.0) if lo else None)
        if size_arcmin:
            facts["radius_pc"] = 0.5 * float(size_arcmin) * 60.0 * dist["d"] / 206264.806
        if pmra is not None and np.isfinite(pmra):
            facts["v_tan"] = 4.74047 * math.hypot(pmra, pmdec) / 1000.0 * dist["d"]
    if apass:
        a = nearest(apass, ra, dec, 2.0)
        if a:
            facts["apass"] = a
    for k in ("nuv", "fuv", "p_wd", "ruwe"):
        if cand.get(k) is not None:
            facts[k] = cand[k]
    facts["verdict"] = verdict(facts)
    return facts


V_EXP = (15.0, 20.0, 30.0)     # km/s: typical expansion speeds of planetary nebulae (low, typical, high)
PC_PER_KMS_YR = 1.0227e-6      # 1 km/s for one year, in parsecs


def _pa(ra0, dec0, ra1, dec1):
    """Position angle (deg, east of north) from point 0 to point 1."""
    d0, d1 = math.radians(dec0), math.radians(dec1)
    dra = math.radians(ra1 - ra0)
    y = math.sin(dra) * math.cos(d1)
    x = math.cos(d0) * math.sin(d1) - math.sin(d0) * math.cos(d1) * math.cos(dra)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _compass_word(pa):
    return ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"][int((pa + 22.5) // 45) % 8]


def relation(f, cand, centre_ra, centre_dec, size_arcmin, local=None, field=None):
    """How the star relates to the nebula: where it sits, how old the nebula would be, how the star moves
    against its neighbours, whether Gaia's photometry is polluted by nebular light, close companions."""
    r = {}
    sep = xp.separation_deg(centre_ra, centre_dec, np.array([f["ra"]]), np.array([f["dec"]]))[0] * 3600
    r["offset"] = float(sep)
    r["pa"] = _pa(centre_ra, centre_dec, f["ra"], f["dec"]) if sep > 0.05 else None
    if size_arcmin:
        rad = 30.0 * float(size_arcmin)                 # nebula radius in arcsec
        r["offset_frac"] = sep / rad if rad > 0 else None
        if f.get("radius_pc"):
            lo_v, mid_v, hi_v = V_EXP
            rp = f["radius_pc"]
            r["age_yr"] = (rp / (hi_v * PC_PER_KMS_YR), rp / (mid_v * PC_PER_KMS_YR), rp / (lo_v * PC_PER_KMS_YR))
    if field and len(field.get("pmra", [])) and f.get("pmra") is not None and np.isfinite(f["pmra"]):
        ok = np.isfinite(field["pmra"]) & np.isfinite(field["pmdec"])
        if ok.sum() >= 10:
            mra, mde = float(np.median(field["pmra"][ok])), float(np.median(field["pmdec"][ok]))
            dra, dde = f["pmra"] - mra, f["pmdec"] - mde
            r["rel_pm"] = math.hypot(dra, dde)
            r["rel_pm_pa"] = (math.degrees(math.atan2(dra, dde)) + 360) % 360
            r["field_pm"] = (mra, mde, int(ok.sum()))
            if f.get("distance") and f["distance"].get("d"):
                r["rel_v"] = 4.74047 * r["rel_pm"] / 1000.0 * f["distance"]["d"]
    fl = int(f.get("flags") or 0)
    r["excess"] = "high" if fl & xp.BPRP_EXCESS_HIGH else ("some" if fl & 0x10000000 else None)
    if local and len(local.get("ra", [])):
        d = xp.separation_deg(f["ra"], f["dec"], local["ra"], local["dec"]) * 3600
        near = (d > 0.3) & (d < 3.0)
        r["neighbours"] = [(float(d[i]), float(local["g"][i])) for i in np.where(near)[0]]
    c = f.get("bp_rp")
    r["hot_enough"] = (None if c is None else "yes" if c <= -0.2 else "possibly (if reddened by dust)" if c <= 0.5
                       else "unlikely unless heavily reddened")
    r["parts"] = cand.get("parts")
    r["score"] = cand.get("score")
    return r


def relation_html(f):
    r = f.get("rel") or {}
    rows = []
    if r.get("offset") is not None:
        where = f"{r['offset']:.1f}\" from the nebula centre"
        if r.get("pa") is not None:
            where += f", towards the {_compass_word(r['pa'])} (PA {r['pa']:.0f}°)"
        if r.get("offset_frac") is not None:
            fr = r["offset_frac"]
            where += (f"; {100 * fr:.0f}% of the radius: " + ("at the centre, as expected for the ionising star"
                      if fr < 0.15 else "near the centre (old PNe often have a shifted star)" if fr < 0.4 else
                      "well off-centre: less likely to be the central star unless the nebula is lopsided"))
        rows.append(_row("Position in the nebula", where))
    if r.get("hot_enough"):
        rows.append(_row("Hot enough to light it?", f"{r['hot_enough']} (judged from the Gaia colour only; a "
                         "nebula glows when its star is hotter than about 25,000 K)"))
    if r.get("age_yr"):
        a_lo, a_mid, a_hi = r["age_yr"]
        rows.append(_row("Age of the nebula", f"about {a_mid:,.0f} years ({a_lo:,.0f} to {a_hi:,.0f}), if it "
                         f"expands at {V_EXP[1]:.0f} km/s ({V_EXP[0]:.0f} to {V_EXP[2]:.0f}). PNe fade after "
                         "roughly 20,000 to 50,000 years"))
    if r.get("rel_pm") is not None:
        txt = (f"{r['rel_pm']:.1f} mas/yr towards the {_compass_word(r['rel_pm_pa'])} (PA {r['rel_pm_pa']:.0f}°), "
               f"against the median of {r['field_pm'][2]} stars around it")
        if r.get("rel_v"):
            txt += f"; about {r['rel_v']:.0f} km/s"
        txt += (". If the nebula is brighter, flattened or open on that side, the star may be ploughing into the "
                "gas between the stars (a common sign of an old PN)")
        rows.append(_row("Motion against its neighbours", txt))
    if r.get("excess"):
        rows.append(_row("Gaia photometry", ("Gaia flags extra light in BP/RP (" + r["excess"] + "): often nebular "
                         "emission lines or a close neighbour inside Gaia's measurement window. Supports a star "
                         "sitting in bright nebulosity, but makes its colour less reliable")))
    nb = r.get("neighbours")
    if nb is not None:
        rows.append(_row("Close companions", "none within 3\" in Gaia" if not nb else
                         "; ".join(f"G {g:.1f} at {d:.1f}\"" for d, g in sorted(nb)[:4]) +
                         " (a close pair can mean a binary central star, or blending)"))
    if r.get("parts"):
        p = r["parts"]
        rows.append(_row("Why it ranks here", f"centrality {p.get('centrality', 0):.2f} x 0.5 + blueness "
                         f"{p.get('blueness', 0):.2f} x 0.3 + white dwarf probability {p.get('p_wd', 0):.2f} x 0.2 "
                         f"= score {r.get('score') or 0:.2f}"))
    if not rows:
        return ""
    return "<div class='al-sc-h' style='margin-top:10px'>THE STAR AND THE NEBULA</div><table class='al-sc-t'>" + "".join(rows) + "</table>"


def compare_html(facts, chosen):
    """All candidates side by side."""
    head = ("<tr><td class='al-sc-k'>#</td><td class='al-sc-k'>offset</td><td class='al-sc-k'>G</td>"
            "<td class='al-sc-k'>BP-RP</td><td class='al-sc-k'>temperature (colour)</td><td class='al-sc-k'>distance</td>"
            "<td class='al-sc-k'>M_G</td><td class='al-sc-k'>score</td></tr>")
    rows = []
    for i, f in enumerate(facts):
        d = f.get("distance") or {}
        t = f.get("teff_colour")
        sc = (f.get("rel") or {}).get("score")
        cells = [f"#{f.get('rank') or i + 1}",
                 f"{f['offset']:.1f}\"" if f.get("offset") is not None else "-",
                 f"{f['G']:.2f}" if f.get("G") is not None else "-",
                 f"{f['bp_rp']:+.2f}" if f.get("bp_rp") is not None else "-",
                 (("at least " if f.get("bp_rp") is not None and f["bp_rp"] <= 0 else "about ")
                  + f"{round(t, -3):,.0f} K") if t else "-",
                 f"{d['d']:,.0f} pc" if d.get("d") else "-",
                 f"{f['abs_G']:+.1f}" if f.get("abs_G") is not None else "-",
                 f"{sc:.2f}" if sc is not None else "-"]
        style = " style='background:#1F2630;color:#E8A33D'" if i == chosen else ""
        rows.append(f"<tr{style}>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    return ("<div class='al-sc-h' style='margin-top:10px'>ALL CANDIDATES</div><table class='al-sc-t'>" + head
            + "".join(rows) + "</table>")


def verdict(f):
    """Plain-language reading of where the star sits (a guide, not a classification)."""
    bits = []
    c, mg = f.get("bp_rp"), f.get("abs_G")
    if f.get("catalogued"):
        bits.append("Already listed in a central-star catalogue.")
    if c is None:
        return " ".join(bits) or "No Gaia colour, so no reading is possible."
    if c <= -0.3:
        bits.append("Very blue: the colour of a hot star, as central stars are.")
    elif c <= 0.2:
        bits.append("Blue: hot, or a hot star dimmed and reddened a little by dust.")
    else:
        bits.append("Not blue: a central star would have to be behind a lot of dust to look like this.")
    if mg is not None:
        if mg > 9.5:
            bits.append(f"Absolute brightness M_G {mg:+.1f}: faint like a white dwarf. An old, faded central star "
                        "fits, as does an unrelated white dwarf.")
        elif mg >= CSPN_ZONE["mg"][0]:
            bits.append(f"Absolute brightness M_G {mg:+.1f}: in the range where central stars sit, between hot "
                        "giants and white dwarfs.")
        else:
            bits.append(f"Absolute brightness M_G {mg:+.1f}: brighter than most central stars; a young hot star "
                        "(and an H II region) is the more usual reading.")
    elif f.get("distance") is None:
        bits.append("The parallax is too uncertain to give its true brightness.")
    if f.get("radius_pc"):
        r = f["radius_pc"]
        bits.append(f"At this distance the nebula would be {r:.2f} pc in radius"
                    + (" (larger than almost all PNe)." if r > 2 else " (large, like an old PN)." if r > 1 else
                       " (typical of PNe)."))
    if f.get("nuv") is not None and f.get("G") is not None and f["nuv"] - f["G"] < 1.5:
        bits.append("Bright in GALEX ultraviolet: supports a hot star.")
    return " ".join(bits)


# ----------------------------------------------------------------------------- the pictures
def _area(y, x):
    """Area under a curve (np.trapz was renamed in NumPy 2)."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, facecolor=fig.get_facecolor())
    import matplotlib.pyplot as plt
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def diagram_png(field, nebula_stars, facts_list, chosen=0):
    """Two panels: the HR diagram (BP-RP vs absolute G, stars with good parallaxes) and the colour-magnitude
    diagram of the nebula area (BP-RP vs G, no distance needed). Candidates are numbered."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bg, fg, grid, accent = "#0E1116", "#C9CDD2", "#2A2F36", "#E8A33D"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.6), facecolor=bg)
    for a in (a1, a2):
        a.set_facecolor(bg)
        a.tick_params(colors=fg, labelsize=8)
        for s in a.spines.values():
            s.set_color(grid)
        a.grid(color=grid, lw=0.5)
    # --- panel 1: HR diagram
    if field and len(field.get("ra", [])):
        good = np.array([xp.parallax_error_band(fl)[1] for fl in field["flags"]], dtype=object)
        e = np.array([g if g is not None else 9.0 for g in good], float)
        ok = np.isfinite(field["plx"]) & (field["plx"] > 0) & (field["plx"] / e >= 5) & np.isfinite(field["bp"])
        if ok.any():
            c = field["bp"][ok] - field["rp"][ok]
            m = field["g"][ok] + 5 * np.log10(field["plx"][ok] / 100.0)
            a1.scatter(c, m, s=5, c="#6B737D", lw=0, label=f"stars within 15' with good parallaxes ({int(ok.sum())})")
    ms, wd = np.array(MAIN_SEQUENCE), np.array(WHITE_DWARFS)
    a1.plot(ms[:, 0], ms[:, 1], color="#6FA8DC", lw=1, ls="--", label="main sequence (approx.)")
    a1.plot(wd[:, 0], wd[:, 1], color="#B4A7D6", lw=1, ls="--", label="white dwarfs (approx.)")
    z = CSPN_ZONE
    a1.add_patch(plt.Rectangle((z["bprp"][0], z["mg"][0]), z["bprp"][1] - z["bprp"][0], z["mg"][1] - z["mg"][0],
                               color=accent, alpha=0.10, lw=0, label="where central stars sit (approx.)"))
    for i, f in enumerate(facts_list):
        if f.get("abs_G") is None or f.get("bp_rp") is None:
            continue
        lo, hi = f.get("abs_G_range") or (None, None)
        col = accent if i == chosen else "#E6E6E6"
        if lo is not None and hi is not None:
            a1.plot([f["bp_rp"]] * 2, [lo, hi], color=col, lw=1)
        a1.scatter([f["bp_rp"]], [f["abs_G"]], s=60 if i == chosen else 30, c=col, edgecolors="black", zorder=5)
        a1.annotate(f"#{f.get('rank', i + 1)}", (f["bp_rp"], f["abs_G"]), xytext=(5, -3), textcoords="offset points",
                    color=col, fontsize=9, fontweight="bold")
    a1.set_xlim(-0.9, 3.4)
    a1.set_ylim(16, -5)
    a1.set_xlabel("Gaia colour BP-RP (bluer = hotter)", color=fg, fontsize=9)
    a1.set_ylabel("absolute brightness M_G (no dust correction)", color=fg, fontsize=9)
    a1.set_title("Where the star sits (HR diagram)", color=fg, fontsize=10)
    a1.legend(loc="lower left", fontsize=6.5, facecolor=bg, edgecolor=grid, labelcolor=fg)
    # --- panel 2: colour-magnitude of the nebula area
    if nebula_stars and len(nebula_stars.get("ra", [])):
        c = nebula_stars["bp"] - nebula_stars["rp"]
        ok = np.isfinite(c)
        a2.scatter(c[ok], nebula_stars["g"][ok], s=6, c="#59616B", lw=0,
                   label=f"stars in the search area ({int(ok.sum())})")
    for i, f in enumerate(facts_list):
        if f.get("bp_rp") is None or f.get("G") is None:
            continue
        col = accent if i == chosen else "#E6E6E6"
        a2.scatter([f["bp_rp"]], [f["G"]], s=60 if i == chosen else 30, c=col, edgecolors="black", zorder=5)
        a2.annotate(f"#{f.get('rank', i + 1)}", (f["bp_rp"], f["G"]), xytext=(5, -3), textcoords="offset points",
                    color=col, fontsize=9, fontweight="bold")
    a2.invert_yaxis()
    a2.set_xlabel("Gaia colour BP-RP", color=fg, fontsize=9)
    a2.set_ylabel("Gaia G magnitude (as seen)", color=fg, fontsize=9)
    a2.set_title("Colour against brightness (no distance needed)", color=fg, fontsize=10)
    if a2.get_legend_handles_labels()[0]:
        a2.legend(loc="lower left", fontsize=6.5, facecolor=bg, edgecolor=grid, labelcolor=fg)
    fig.tight_layout()
    return _png(fig)


def spectrum_png(spec):
    """The Gaia BP/RP spectrum with blackbody shapes for comparison (all scaled to the same area)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bg, fg, grid = "#0E1116", "#C9CDD2", "#2A2F36"
    w, f = spec["wavelength"], spec["flux"]
    fig, a = plt.subplots(figsize=(9.6, 2.8), facecolor=bg)
    a.set_facecolor(bg)
    a.tick_params(colors=fg, labelsize=8)
    for s in a.spines.values():
        s.set_color(grid)
    a.grid(color=grid, lw=0.5)
    norm = _area(f, w) or 1.0
    a.plot(w, f / norm, color="#E8A33D", lw=1.6, label="this star (Gaia BP/RP)")
    h, c, k = 6.626e-34, 2.998e8, 1.381e-23
    for t, col in ((5800, "#D98C5F"), (10000, "#DDDDDD"), (30000, "#9FC5E8"), (100000, "#6FA8DC")):
        lam = w * 1e-9
        b = 1 / lam ** 5 / (np.exp(np.clip(h * c / (lam * k * t), 0, 700)) - 1)
        a.plot(w, b / _area(b, w), color=col, lw=0.8, ls="--", label=f"blackbody {t:,} K")
    a.axvline(656.3, color="#E06666", lw=0.6, ls=":")
    a.text(658, 0.5, "H-alpha", color="#E06666", fontsize=7, transform=a.get_xaxis_transform())
    a.set_xlabel("wavelength (nm)", color=fg, fontsize=9)
    a.set_ylabel("flux (same area)", color=fg, fontsize=9)
    a.set_title("Spectrum shape: steeper to the blue = hotter (dust flattens it)", color=fg, fontsize=10)
    a.legend(fontsize=6.5, facecolor=bg, edgecolor=grid, labelcolor=fg, ncol=5, loc="upper right")
    fig.tight_layout()
    return _png(fig)


# ----------------------------------------------------------------------------- close-up of the star
# Colour surveys tried in order (sharpest first); the first that covers the star is used.
CLOSEUP_SURVEYS = [("CDS/P/DESI-Legacy-Surveys/DR10/color", "Legacy Surveys DR10 (g, r, z)"),
                   ("CDS/P/PanSTARRS/DR1/color-i-r-g", "Pan-STARRS DR1 (g, r, i)"),
                   ("CDS/P/DECaPS/DR2/color", "DECaPS DR2"),
                   ("CDS/P/DSS2/color", "DSS2 colour")]
UV_SURVEY = ("CDS/P/GALEXGR6_7/color", "GALEX (FUV blue, NUV yellow)")
CLOSEUP_ARCSEC, CONTEXT_ARCSEC, UV_ARCSEC = 40.0, 120.0, 120.0
_CLOSEUP_CACHE = {}


def _fetch_rgb(hips, ra, dec, fov_arcsec, pixels, fetcher=None):
    """A colour cutout centred on the star (North up, East left), or None when the survey has no data here."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    import aletheia_panels as pn
    fetch = fetcher or pn._fetch
    img = np.asarray(fetch(hips, SkyCoord(ra * u.deg, dec * u.deg), fov_arcsec / 60.0, pixels, "jpg"))
    if img.ndim != 3 or pn._colour_coverage(img) < 0.5 or float(img[..., :3].std()) < 2:
        return None
    return img[..., :3]


def closeup_images(ra, dec, fetcher=None):
    """dict(close, context, survey, uv, uv_survey); any part may be None (no network or no coverage)."""
    key = (round(ra, 6), round(dec, 6))
    if key in _CLOSEUP_CACHE:
        return _CLOSEUP_CACHE[key]
    if fetcher is None:
        try:   # no point waiting on four surveys when no CDS site answers
            import aletheia_mirrors as mr
            if mr.light()[1] == "CDS DOWN":
                return dict(close=None, context=None, survey=None, uv=None, uv_survey=UV_SURVEY[1],
                            errors=["the CDS image sites are not answering right now"])
        except Exception:
            pass
    from concurrent.futures import ThreadPoolExecutor
    out = dict(close=None, context=None, survey=None, uv=None, uv_survey=UV_SURVEY[1], errors=[])

    def first_colour():
        for hips, label in CLOSEUP_SURVEYS:
            try:
                close = _fetch_rgb(hips, ra, dec, CLOSEUP_ARCSEC, 256, fetcher)
            except Exception as exc:
                out["errors"].append(f"{label}: {' '.join(str(exc).split())[:60]}")
                continue
            if close is not None:
                try:
                    ctx = _fetch_rgb(hips, ra, dec, CONTEXT_ARCSEC, 300, fetcher)
                except Exception:
                    ctx = None
                return close, ctx, label
        return None, None, None

    def uv():
        try:
            return _fetch_rgb(UV_SURVEY[0], ra, dec, UV_ARCSEC, 200, fetcher)
        except Exception as exc:
            out["errors"].append(f"GALEX: {' '.join(str(exc).split())[:60]}")
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        fc, fu = pool.submit(first_colour), pool.submit(uv)
        out["close"], out["context"], out["survey"] = fc.result()
        out["uv"] = fu.result()
    if out["close"] is not None or out["uv"] is not None:
        _CLOSEUP_CACHE[key] = out
    return out


def _mark(ax, n, fov_arcsec, gap_frac=0.10, arm_frac=0.14, color="#E8A33D"):
    """Crosshair with a gap, so the star itself stays visible."""
    c = (n - 1) / 2.0
    g, a = gap_frac * n, (gap_frac + arm_frac) * n
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ax.plot([c + dx * g, c + dx * a], [c + dy * g, c + dy * a], color=color, lw=1.6)


def _scalebar(ax, n, fov_arcsec, length_arcsec, color="#FFFFFF"):
    px = n * length_arcsec / fov_arcsec
    x0, y0 = 0.06 * n, 0.92 * n
    ax.plot([x0, x0 + px], [y0, y0], color=color, lw=2)
    ax.text(x0 + px / 2, y0 - 0.03 * n, f'{length_arcsec:g}"', color=color, ha="center", va="bottom", fontsize=8)


def _compass(ax, n, color="#FFFFFF"):
    x, y, L = 0.90 * n, 0.92 * n, 0.12 * n
    ax.annotate("", xy=(x, y - L), xytext=(x, y), arrowprops=dict(arrowstyle="-|>", color=color, lw=1))
    ax.annotate("", xy=(x - L, y), xytext=(x, y), arrowprops=dict(arrowstyle="-|>", color=color, lw=1))
    ax.text(x, y - L - 0.02 * n, "N", color=color, ha="center", va="bottom", fontsize=8)
    ax.text(x - L - 0.02 * n, y, "E", color=color, ha="right", va="center", fontsize=8)


def closeup_png(imgs, label="#1"):
    """Close-up (40"), context (2' with the close-up box) and GALEX ultraviolet (2'), as one PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [(imgs.get("close"), f"{label} close-up · {CLOSEUP_ARCSEC:.0f}\"", imgs.get("survey"), CLOSEUP_ARCSEC, 10, False),
              (imgs.get("context"), f"around it · {CONTEXT_ARCSEC / 60:.0f}'", imgs.get("survey"), CONTEXT_ARCSEC, 30, True),
              (imgs.get("uv"), f"ultraviolet · {UV_ARCSEC / 60:.0f}'", imgs.get("uv_survey"), UV_ARCSEC, 30, False)]
    panels = [p for p in panels if p[0] is not None]
    if not panels:
        return None
    bg, fg = "#0E1116", "#C9CDD2"
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.75), facecolor=bg)
    axes = np.atleast_1d(axes)
    for ax, (img, title, survey, fov, bar, boxed) in zip(axes, panels):
        n = img.shape[0]
        ax.imshow(img, origin="upper", interpolation="nearest" if fov <= CLOSEUP_ARCSEC else "bilinear")
        _mark(ax, n, fov)
        _scalebar(ax, n, fov, bar)
        _compass(ax, n)
        if boxed and imgs.get("close") is not None:
            c, h = (n - 1) / 2.0, n * CLOSEUP_ARCSEC / CONTEXT_ARCSEC / 2
            ax.add_patch(plt.Rectangle((c - h, c - h), 2 * h, 2 * h, fill=False, ec="#E8A33D", lw=0.8, ls="--"))
        ax.set_title(title, color=fg, fontsize=9)
        ax.text(0.5, -0.04, survey or "", color="#8C939B", fontsize=7, ha="center", va="top", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#2A2F36")
    fig.tight_layout()
    return _png(fig)


# ----------------------------------------------------------------------------- the window content
def _row(label, value):
    return f"<tr><td class='al-sc-k'>{label}</td><td>{value}</td></tr>"


def facts_html(f):
    rows = []
    pos = f"RA {f['ra']:.6f}°, Dec {f['dec']:+.6f}°"
    rows.append(_row("Position", pos + (f" · {f['offset']:.1f}\" from the nebula centre" if f.get("offset") is not None else "")))
    if f.get("G") is not None:
        rows.append(_row("Brightness", f"G {f['G']:.2f}" + (f" · BP-RP {f['bp_rp']:+.2f}" if f.get("bp_rp") is not None else "")))
    rows.append(_row("Temperature (colour)", f["teff_text"]))
    if f.get("teff_wd_text"):
        rows.append(_row("Temperature (catalogue)", f["teff_wd_text"]))
    d = f.get("distance")
    rows.append(_row("Distance", d["text"] if d else "no usable parallax"))
    if f.get("abs_G") is not None:
        lo, hi = f.get("abs_G_range") or (None, None)
        rng = f" (range {lo:+.1f} to {hi:+.1f})" if lo is not None and hi is not None else ""
        rows.append(_row("Absolute brightness", f"M_G {f['abs_G']:+.2f}{rng}, no dust correction"))
    if f.get("radius_pc"):
        rows.append(_row("Nebula radius", f"{f['radius_pc']:.2f} pc at this distance"))
    if f.get("pmra") is not None and np.isfinite(f["pmra"]):
        v = f" · about {f['v_tan']:.0f} km/s across the sky" if f.get("v_tan") else ""
        rows.append(_row("Motion", f"{f['pmra']:+.2f}, {f['pmdec']:+.2f} mas/yr{v}"))
    a = f.get("apass")
    if a:
        bits = [f"{k} {a[k]:.2f}" for k in ("B", "V", "g", "r", "i") if a.get(k) is not None and np.isfinite(a[k])]
        if bits:
            bv = (f" · B-V {a['B'] - a['V']:+.2f}" if np.isfinite(a.get("B", np.nan)) and np.isfinite(a.get("V", np.nan)) else "")
            rows.append(_row("APASS", " · ".join(bits) + bv))
    if f.get("nuv") is not None:
        rows.append(_row("GALEX", f"NUV {f['nuv']:.2f}" + (f", FUV {f['fuv']:.2f}" if f.get("fuv") is not None else "")))
    if f.get("p_wd") is not None:
        rows.append(_row("White dwarf probability", f"{100 * f['p_wd']:.0f}% (Gentile Fusillo et al. 2021)"))
    if f.get("catalogued"):
        rows.append(_row("Catalogued", f.get("cspn_note") or "central-star catalogue"))
    return ("<table class='al-sc-t'>" + "".join(rows) + "</table>"
            f"<div class='al-sc-v'><b>Reading:</b> {f['verdict']}</div>")


STYLE = """<style>
.al-sc-modal{position:fixed;top:5vh;left:50%;transform:translateX(-50%);width:min(1040px,94vw);max-height:90vh;
 overflow:auto;z-index:10000;background:#12161C;border:1px solid #E8A33D;box-shadow:0 10px 40px rgba(0,0,0,.6);
 padding:14px 18px;color:#D6D9DD}
.al-sc-t{border-collapse:collapse;font-size:13px;width:100%;margin:8px 0}
.al-sc-t td{padding:4px 8px;border-bottom:1px solid #222831;vertical-align:top}
.al-sc-k{color:#8C939B;white-space:nowrap;width:190px;font-family:monospace;font-size:11px;letter-spacing:.06em;
 text-transform:uppercase}
.al-sc-v{margin:8px 0;padding:8px 10px;background:#1A1F27;border-left:3px solid #E8A33D;font-size:13px}
.al-sc-h{font-family:monospace;letter-spacing:.12em;color:#E8A33D;font-size:13px}
.al-sc-n{color:#8C939B;font-size:11px;margin-top:6px}
</style>"""


CLOSEUP_SLOT = "<!--al-closeup-->"
CLOSEUP_LOADING = (CLOSEUP_SLOT + "<div class='al-sc-n' style='padding:18px 0'>Loading close-up images of the star "
                   "from the surveys...</div>" + CLOSEUP_SLOT)


def closeup_block(closeup_b64=None, closeup_note=""):
    return (f"<img style='width:100%;margin-top:6px' src='data:image/png;base64,{closeup_b64}'/>"
            "<div class='al-sc-n'>Survey cutouts centred on the Gaia position (epoch 2016); a fast-moving star can "
            "sit slightly off the cross in older images. A hot star looks blue-white in colour images and bright in "
            "GALEX ultraviolet.</div>" if closeup_b64 else
            f"<div class='al-sc-n'>No close-up image: {closeup_note or 'the survey sites did not answer'}.</div>")


def with_closeup(html, block):
    """Puts the close-up block into a window built without it."""
    a = html.find(CLOSEUP_SLOT)
    b = html.find(CLOSEUP_SLOT, a + 1)
    if a < 0 or b < 0:
        return html
    return html[:a] + block + html[b + len(CLOSEUP_SLOT):]


def window_html(f, diagram_b64, spectrum_b64=None, source_note="", closeup_b64=None, closeup_note="",
                facts=None, chosen=0, closeup_pending=False):
    close = CLOSEUP_LOADING if closeup_pending else closeup_block(closeup_b64, closeup_note)
    img = f"<img style='width:100%;margin-top:6px' src='data:image/png;base64,{diagram_b64}'/>" if diagram_b64 else ""
    sp = (f"<img style='width:100%;margin-top:6px' src='data:image/png;base64,{spectrum_b64}'/>" if spectrum_b64 else
          "<div class='al-sc-n'>No Gaia spectrum for this star in your files (the spectrum files you have cover "
          "stars brighter than about G 13.5).</div>")
    return (STYLE + facts_html(f) + close + relation_html(f) + img + sp + (compare_html(facts, chosen) if facts and len(facts) > 1 else "") +
            "<div class='al-sc-n'>Stars: " + (source_note or "Gaia") + ". Temperatures from colour are lower limits "
            "(dust reddens); distances are 1/parallax with a range from the parallax quality tier unless "
            "Bailer-Jones et al. (2021) is given. Reference curves are approximate. Candidate status only: this is "
            "not a confirmation of a planetary nebula. Star data read with software from the PixInsight project "
            "(Pleiades Astrophoto, https://pixinsight.com/); Gaia data ESA/Gaia/DPAC.</div>")


_AREA_CACHE = {}


def _area_stars(cat, ra, dec, radius_deg):
    """Local Gaia (search area and 15' field) and APASS for one nebula, read once and kept."""
    key = (round(ra, 6), round(dec, 6), round(radius_deg, 6))
    if key not in _AREA_CACHE:
        local = field = apass = None
        if cat.has_gaia:
            local = cat.gaia(ra, dec, radius_deg + 2 / 3600)
            field = cat.gaia(ra, dec, FIELD_RADIUS_DEG, g_max=20.5)
            try:
                apass = cat.apass(ra, dec, radius_deg + 2 / 3600) if cat.apass_files else None
            except Exception:
                apass = None
        if len(_AREA_CACHE) > 20:
            _AREA_CACHE.clear()
        _AREA_CACHE[key] = (local, field, apass)
    return _AREA_CACHE[key]


def build(result, chosen=0, top=5, cat=None, fetcher=None, closeups=True):
    """(html, facts list) for the window from an analysis result (aletheia_app.analyse).
    closeups=False: the window comes back at once with a 'loading' slot; fill it with
    with_closeup(html, closeup_for(facts[chosen])) when the survey images have arrived."""
    cat = cat or xp.catalogues()
    cs = (result.get("cspn") or {})
    stars = cs.get("stars", [])[:top]
    if not stars:
        return STYLE + "<div>No central-star candidates were found in the search area.</div>", []
    c = result["coord"]
    size = result.get("size_arcmin") or result.get("size")
    radius_deg = (cs.get("radius") or 60.0) / 3600.0
    local, field, apass = _area_stars(cat, c.ra.deg, c.dec.deg, radius_deg)
    facts = []
    for st in stars:
        f = star_facts(st, c.ra.deg, c.dec.deg, size, local, apass)
        f["rel"] = relation(f, st, c.ra.deg, c.dec.deg, size, local, field)
        facts.append(f)
    chosen = max(0, min(chosen, len(facts) - 1))
    spec = None
    if cat.spectra_files:
        try:
            spec = cat.spectrum(facts[chosen]["ra"], facts[chosen]["dec"])
        except Exception:
            spec = None
    diag = diagram_png(field, local, facts, chosen)
    note = cat.describe() if cat.has_gaia else "Gaia DR3 via VizieR (no local Gaia files found)"
    close_b64, close_note = None, ""
    if closeups:
        close_b64, close_note = closeup_for(facts[chosen], fetcher, chosen)
    html = window_html(facts[chosen], diag, spectrum_png(spec) if spec else None, note, close_b64, close_note,
                       facts=facts, chosen=chosen, closeup_pending=not closeups)
    return html, facts


def closeup_for(f, fetcher=None, chosen=0):
    """(png base64 or None, note) for one star's close-up panels."""
    try:
        imgs = closeup_images(f["ra"], f["dec"], fetcher)
        b64 = closeup_png(imgs, f"#{f.get('rank') or chosen + 1}")
        if b64 is None:
            return None, "; ".join(imgs.get("errors", [])[:2]) or "no survey covers this star"
        return b64, ""
    except Exception as exc:
        return None, " ".join(str(exc).split())[:100]
