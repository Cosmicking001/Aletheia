"""
aletheia_sweep: the automatic check of each swept image (Session 37)

For every image the AstroBin sweep brings in:
 1. plate solve (the AstroBin position is used as a hint when the page shows one)
 2. look for isolated smudges (aletheia_smudge)
 3. for each promising smudge:
    - known or unknown: SIMBAD, HASH (your copy), planetarynebulae.net and the other catalogues (as Analyse)
    - imposters (H II, SNR, reflection, galaxies, variable stars)
    - central-star candidates: Gaia, white dwarf catalogue, GALEX FUV and NUV, temperature and distance estimates
    - the surveys that cover the place (H-alpha minus r where IPHAS, VPHAS+ or SHS exist, optical, WISE, GALEX)
    - other images: earlier swept images that also cover the place, and smudges flagged there before
 4. everything is saved per day: results/sweep/YYYY-MM-DD/<image>/ with a reduced copy, the marked picture,
    close-ups, survey panels and a summary with the link and the photographer; and a day list of flags.
    The day folder is also copied to your Reports folder (Reports/Sweep/YYYY-MM-DD).

Scores and flags are a ranking for your own eyes, always worded as candidates.
"""
import csv
import datetime as dt
import json
import shutil
from pathlib import Path

import numpy as np

FLAG_SCORE = 0.55          # smudges at or above this are checked in full
MAX_CHECKED = 4            # per image, the best ones only (each check takes about a minute)
SURVEY_KEYS = ("iphas_ha", "iphas_r", "vphas_ha", "vphas_r", "shs_ha", "shs_sr", "dss2_red", "ps_r",
               "decaps_r", "allwise_w3", "galex_nuv", "galex_fuv")


def _day_dir(base, day=None):
    d = Path(base) / "results" / "sweep" / (day or dt.date.today().isoformat())
    d.mkdir(parents=True, exist_ok=True)
    return d


def _index(base):
    p = Path(base) / "results" / "sweep" / "index.json"
    try:
        return p, json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return p, {"images": {}, "smudges": []}


def _save_index(p, idx):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(idx, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def _others(idx, ra, dec, this_id):
    """Earlier swept images that cover this place, and smudges flagged within 1' there."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    c = SkyCoord(ra * u.deg, dec * u.deg)
    imgs = []
    for k, im in idx["images"].items():
        if k == this_id or im.get("ra") is None:
            continue
        if c.separation(SkyCoord(im["ra"] * u.deg, im["dec"] * u.deg)).deg <= im["radius_deg"]:
            imgs.append(dict(id=k, link=im.get("link", ""), photographer=im.get("photographer", ""),
                             tags=im.get("tags", [])))
    near = [s for s in idx["smudges"] if s["image"] != this_id
            and c.separation(SkyCoord(s["ra"] * u.deg, s["dec"] * u.deg)).arcmin <= 1.0]
    return imgs, near


def _star_lines(cspn, size_arcmin):
    """The best central-star candidates in plain words, with GALEX FUV and NUV and a temperature estimate."""
    import aletheia_cspn as cs
    import aletheia_starcard as stc
    out = []
    for s in (cspn or {}).get("stars", [])[:3]:
        line = cs.describe_star(s)
        t, ttxt = stc.teff_from_colour(s.get("bp_rp"))
        if t:
            line += f" · Teff from colour {ttxt}"
        if s.get("fuv") is not None or s.get("nuv") is not None:
            fuv = "n/a" if s.get("fuv") is None else f"{s['fuv']:.2f}"
            nuv = "n/a" if s.get("nuv") is None else f"{s['nuv']:.2f}"
            line += f" · GALEX FUV {fuv}, NUV {nuv} (AB)"
            if s.get("fuv") is not None and s.get("nuv") is not None:
                line += f", FUV-NUV {s['fuv'] - s['nuv']:+.2f}" + (" (very hot)" if s["fuv"] - s["nuv"] < -0.3 else "")
        if s.get("plx") and s.get("e_plx") and s["plx"] > 3 * s["e_plx"]:
            line += f" · about {1000 / s['plx']:.0f} pc from parallax"
        out.append(line)
    return out


def _surveys(coord, size_arcmin, registry, folder, n, title):
    """Fetches the surveys that cover the place; H-alpha minus r contrast where possible. Returns notes."""
    import aletheia_panels as pn
    regs = [r for r in registry if r["key"] in SURVEY_KEYS]
    fov = float(max(4.0, min(30.0, 6 * size_arcmin)))
    panel = pn.fetch_panel(coord, fov, regs, 300)
    ok = [p["label"] for p in panel.values() if p.get("status") == "ok"]
    diffs = pn.difference_images(panel)
    notes = [f"covered by: {', '.join(ok) or 'none'}"]
    for name, d in diffs.items():
        c = pn.emission_contrast(d["data"], fov, max(size_arcmin, 0.2))
        if np.isfinite(c):
            notes.append(f"{name} H-alpha minus r inside the smudge: {c:+.1f} sigma"
                         + (" (emission seen in the survey)" if c > 3 else " (nothing clear in the survey)"))
    try:
        pn.make_panel_png(panel, diffs, folder / f"surveys_{n}.png", title, size_arcmin, "", fov)
    except Exception:
        pass
    return notes


def check_image(base, path, meta, solve, registry, progress=print, day=None):
    """The full automatic check of one image. meta: id, link, title, photographer, tags, ra, dec (page values).
    solve(path, hint) -> sol. Returns the image record (also saved as result.json)."""
    import aletheia_app as app
    import aletheia_coords as ac
    import aletheia_smudge as sm
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    day_dir = _day_dir(base, day)
    iid = meta.get("id") or Path(path).stem
    folder = day_dir / iid
    folder.mkdir(parents=True, exist_ok=True)
    rec = dict(meta, file=str(path), checked=dt.datetime.now().isoformat(timespec="seconds"), smudges=[])
    say = lambda m: progress(f"{iid}: {m}")
    hint = None
    if meta.get("ra") and meta.get("dec"):
        try:
            hint = ac.parse_position(f"{meta['ra']} {meta['dec']}".replace("′", "'").replace("″", '"'))
        except Exception:
            hint = None
    try:
        sol = solve(path, hint)
    except Exception as exc:
        rec["status"] = f"not solved: {' '.join(str(exc).split())[:160]}"
        (folder / "result.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
        return rec
    rec.update(ra=float(sol["centre"].ra.deg), dec=float(sol["centre"].dec.deg),
               radius_deg=float(sol["radius"]) if np.isscalar(sol.get("radius")) else
               0.5 * np.hypot(sol["width_arcmin"], sol["height_arcmin"]) / 60.0,
               scale=float(sol["scale"]), field=f"{sol['width_arcmin']:.0f}' x {sol['height_arcmin']:.0f}'")
    say("solved, looking for smudges")
    try:
        from PIL import Image
        arr = sol["rgb"] if sol.get("rgb") is not None else np.asarray(sol["disp"])
        im = Image.fromarray(np.asarray(arr).astype(np.uint8) if np.asarray(arr).dtype == np.uint8 else
                             (np.clip(np.asarray(arr, float) / max(1e-9, np.nanpercentile(arr, 99.8)), 0, 1) * 255)
                             .astype(np.uint8))
        im.thumbnail((1600, 1600))
        im.convert("RGB").save(folder / "reduced_copy.jpg", quality=88)
    except Exception:
        pass
    cands, info = sm.find(sol)
    rec["detector"] = info
    try:
        (folder / "marked.png").write_bytes(sm.picture_png(sol, cands, meta.get("title", "")[:80]))
    except Exception:
        pass
    pidx, idx = _index(base)
    checked = 0
    for n, c in enumerate(cands, 1):
        c = dict(c, n=n)
        try:
            (folder / f"closeup_{n}.png").write_bytes(sm.crop_png(sol, c))
        except Exception:
            pass
        if c["score"] >= FLAG_SCORE and checked < MAX_CHECKED:
            checked += 1
            size_arcmin = max(0.15, c["diameter_arcsec"] / 60.0)
            pos = f"{c['ra']:.6f} {c['dec']:+.6f}"
            say(f"smudge {n}: catalogues, central star, surveys")
            try:
                r = app.analyse(pos, size_arcmin)
                c["pn_g"] = r["desc"]["pn_g"]
                c["known"] = r["known"]["verdict"]
                c["known_names"] = [f"{f.get('name')} ({f.get('source')})" for f in r["known"].get("inside", [])][:5]
                c["nearby"] = [f"{f.get('name')} ({f.get('sep_arcmin', 0):.1f}')" for f in r["known"].get("nearby", [])][:5]
                c["imposters"] = r.get("imposters", {}).get("verdict", "")
                c["central_stars"] = _star_lines(r.get("cspn"), size_arcmin)
                c["checks"] = app.summary_lines(r)
            except Exception as exc:
                c["known"] = f"NOT CHECKED ({' '.join(str(exc).split())[:80]})"
            try:
                c["surveys"] = _surveys(SkyCoord(c["ra"] * u.deg, c["dec"] * u.deg), size_arcmin, registry,
                                        folder, n, f"{iid} smudge {n}")
            except Exception as exc:
                c["surveys"] = [f"surveys not reached ({type(exc).__name__})"]
            imgs, near = _others(idx, c["ra"], c["dec"], iid)
            c["other_images"] = imgs
            c["seen_before"] = [f"{s['image']} on {s['day']} (score {s['score']})" for s in near]
            c["flag"] = c.get("known") == "NO MATCH" and c["isolation"] >= 0.5
        rec["smudges"].append(c)
    rec["status"] = "checked"
    rec["flagged"] = [c["n"] for c in rec["smudges"] if c.get("flag")]
    idx["images"][iid] = dict(ra=rec["ra"], dec=rec["dec"], radius_deg=rec["radius_deg"], link=meta.get("link", ""),
                              photographer=meta.get("photographer", ""), tags=meta.get("tags", []),
                              day=day_dir.name)
    for c in rec["smudges"]:
        if c.get("flag"):
            idx["smudges"].append(dict(image=iid, day=day_dir.name, ra=c["ra"], dec=c["dec"], score=c["score"]))
    _save_index(pidx, idx)
    (folder / "result.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    (folder / "summary.txt").write_text("\n".join(summary_lines(rec)), encoding="utf-8")
    return rec


def summary_lines(rec):
    L = [f"{rec.get('title') or rec.get('id')}",
         f"Link: {rec.get('link', '')}",
         f"Photographer: {rec.get('photographer') or 'not found on the page'} (credit them in any report)",
         f"Filters seen: {', '.join(rec.get('tags', [])) or 'not stated'}",
         f"Field: {rec.get('field', '?')} centred RA {rec.get('ra', 0):.4f} Dec {rec.get('dec', 0):+.4f}",
         f"Status: {rec.get('status')}", ""]
    for c in rec.get("smudges", []):
        L.append(f"Smudge {c['n']}: score {c['score']:.2f}, {c['diameter_arcsec']:.0f}\" across, S/N {c['snr']}, "
                 f"roundness {c['roundness']}, isolation {c['isolation']}"
                 + (f", blue-green share {c['colour']}" if c.get("colour") is not None else "")
                 + (f" ({'; '.join(c['reasons'])})" if c.get("reasons") else ""))
        L.append(f"   RA {c['ra']:.5f} Dec {c['dec']:+.5f}" + (f"  {c['pn_g']}" if c.get("pn_g") else ""))
        if "known" in c:
            L.append(f"   Known check: {c['known']}" + (f": {', '.join(c['known_names'])}" if c.get("known_names") else ""))
            if c.get("nearby"):
                L.append(f"   Nearby: {', '.join(c['nearby'])}")
            if c.get("imposters"):
                L.append(f"   Imposters: {c['imposters']}")
            for s in c.get("central_stars", []):
                L.append(f"   Central star candidate: {s}")
            for s in c.get("surveys", []):
                L.append(f"   Surveys: {s}")
            if c.get("other_images"):
                L.append("   Also in: " + ", ".join(f"{o['id']} ({o['photographer'] or '?'}) {o['link']}"
                                                   for o in c["other_images"][:5]))
            if c.get("seen_before"):
                L.append("   Flagged before: " + ", ".join(c["seen_before"]))
            if c.get("flag"):
                L.append("   >>> POTENTIAL OBJECT OF INTEREST: no catalogue match. Candidate only, check by eye.")
    return L


def finish_day(base, reports_dir=None, day=None):
    """Writes the day's list of flags (flagged.csv, index.html) and copies the day folder to Reports/Sweep."""
    import html as _h
    day_dir = _day_dir(base, day)
    rows = []
    for f in sorted(day_dir.glob("*/result.json")):
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        for c in rec.get("smudges", []):
            if c.get("flag"):
                rows.append(dict(image=rec.get("id"), title=rec.get("title", ""), link=rec.get("link", ""),
                                 photographer=rec.get("photographer", ""), smudge=c["n"], score=c["score"],
                                 ra=f"{c['ra']:.5f}", dec=f"{c['dec']:+.5f}", pn_g=c.get("pn_g", ""),
                                 size_arcsec=c["diameter_arcsec"], why="; ".join(c.get("reasons", [])),
                                 folder=f.parent.name))
    rows.sort(key=lambda r: -r["score"])
    with (day_dir / "flagged.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["image"])
        w.writeheader()
        w.writerows(rows)
    n_img = len(list(day_dir.glob("*/result.json")))
    items = "".join(
        f"<tr><td><img src='{_h.escape(r['folder'])}/closeup_{r['smudge']}.png' width='160'></td>"
        f"<td><b>{_h.escape(r['pn_g'] or r['image'])}</b> smudge {r['smudge']}<br>score {r['score']:.2f}, "
        f"{r['size_arcsec']:.0f}\" across<br>{_h.escape(r['why'])}<br>RA {r['ra']} Dec {r['dec']}</td>"
        f"<td>{_h.escape(r['photographer'] or '?')}<br><a href='{_h.escape(r['link'])}'>original</a><br>"
        f"<a href='{_h.escape(r['folder'])}/summary.txt'>full notes</a></td></tr>" for r in rows)
    (day_dir / "index.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Aletheia sweep " + day_dir.name + "</title>"
        "<style>body{font:14px 'Segoe UI',sans-serif;background:#1a1b1d;color:#e6e6e6;margin:24px}"
        "td{vertical-align:top;padding:8px 12px;border-bottom:1px solid #333}a{color:#e2a23b}</style>"
        f"<h2>Aletheia sweep, {day_dir.name}</h2><p>{n_img} images checked, {len(rows)} potential objects of "
        "interest (no catalogue match). Candidates only: look at each one yourself before telling anyone.</p>"
        f"<table>{items}</table>", encoding="utf-8")
    if reports_dir:
        dest = Path(reports_dir) / "Sweep" / day_dir.name
        try:
            shutil.copytree(day_dir, dest, dirs_exist_ok=True)
        except Exception:
            pass
    return n_img, rows
