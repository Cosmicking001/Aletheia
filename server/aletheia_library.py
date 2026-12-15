"""
aletheia_library: Aletheia's local sky library (Session 29)

Our own copy of the catalogues the checks use, in one SQLite file kept in My Drive > Aletheia > library
(worked on from a fast local copy). Built once, step by step (each catalogue is one step, so an interrupted
build simply carries on next time); after that a known-object or imposter check can be answered in
milliseconds without CDS.

How it is used: the online services stay first. When one fails or does not answer in time, the check is
answered from the library instead, and the result says so ("local library, copied on <date>"), so nothing
is ever silently left out. Every step records its source, row count and date (the manifest).

What is copied:
  - the PN catalogues of the known-object check (Acker/SECGPN, Kohoutek, MASH, the French amateur lists)
  - the imposter catalogues (Green SNR, Sharpless, Lynds, WISE H II, Magakian, van den Bergh)
  - SIMBAD: planetary nebulae and possible PNe (whole sky); H II regions, SNRs, reflection nebulae,
    emission objects and bubbles (whole sky); galaxies with a catalogued size within 20 degrees of the
    Galactic plane (where planetary nebulae are found)
Not copied (stays online): Gaia, variable stars (VSX, two million rows), survey images.
"""
import json
import math
import sqlite3
import time
from pathlib import Path

import numpy as np

LIB_VERSION = 1
DB_NAME = "sky.sqlite"
GAL_B_LIMIT = 20.0       # galaxies copied within this Galactic latitude
SIMBAD_MAXREC = 200000
FIELD_OTYPES = ("HII", "SNR", "SNR?", "RNe", "EmO", "bub")

PATH = None              # set by use(): the local SQLite file the checks read


# ------------------------------------------------------------------------------------------ storage
SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (grp TEXT, tkey TEXT, label TEXT, category TEXT, name TEXT, otype TEXT,
    ra REAL, dec REAL, radius_arcmin REAL, major_arcmin REAL);
CREATE INDEX IF NOT EXISTS entries_pos ON entries (grp, dec, ra);
CREATE TABLE IF NOT EXISTS manifest (step TEXT PRIMARY KEY, grp TEXT, source TEXT, rows INTEGER, fetched TEXT,
    seconds REAL, version INTEGER, note TEXT);
"""


def connect(path):
    con = sqlite3.connect(str(path), timeout=30)
    con.executescript(SCHEMA)
    return con


def use(path):
    """Points the checks at a library file (None switches the library off). Returns True when usable."""
    global PATH
    p = Path(path) if path else None
    PATH = p if p is not None and p.exists() and p.stat().st_size > 0 else None
    return PATH is not None


def manifest(path=None):
    p = path or PATH
    if p is None or not Path(p).exists():
        return {}
    con = sqlite3.connect(str(p), timeout=30)
    try:
        rows = con.execute("SELECT step, grp, source, rows, fetched, note FROM manifest").fetchall()
    except sqlite3.Error:
        rows = []
    con.close()
    return {r[0]: dict(grp=r[1], source=r[2], rows=r[3], fetched=r[4], note=r[5]) for r in rows}


def has(grp):
    """True when every step of this group is in the library."""
    if PATH is None:
        return False
    m = manifest()
    steps = [s for s in steps_of(grp)]
    return bool(steps) and all(s in m for s in steps)


def copied_on(grp):
    m = manifest()
    dates = [v["fetched"] for v in m.values() if v["grp"] == grp]
    return min(dates)[:10] if dates else "?"


# ------------------------------------------------------------------------------------------ the steps
def _known_tables():
    import aletheia_crossmatch as xm
    return {k: v for k, v in xm.VIZIER_TABLES.items()}


def _imposter_tables():
    import aletheia_imposters as im
    out = dict(im.WIDE)
    out.update(im.NARROW)
    return out


def steps_of(grp=None):
    """Every build step: (step id, group). Groups: known (PN catalogues), imposters, simbad_pn, simbad_field,
    simbad_galaxies."""
    out = [(f"vizier:{k}", "known") for k in _known_tables()]
    out += [(f"vizier:{k}", "imposters") for k in _imposter_tables()]
    out += [("simbad:pn", "simbad_pn"), ("simbad:field", "simbad_field")]
    out += [(f"simbad:galaxies:{d0:+03d}", "simbad_galaxies") for d0 in range(-90, 90, 10)]
    return [s for s, g in out if grp is None or g == grp] if grp else out


def _vizier_get(cat):
    from astroquery.vizier import Vizier
    v = Vizier(columns=["*", "_RAJ2000", "_DEJ2000"], row_limit=-1)
    v.TIMEOUT = 300
    return v.get_catalogs(cat)


def _tap(adql):
    from astroquery.simbad import Simbad
    return Simbad.query_tap(adql, maxrec=SIMBAD_MAXREC)


def _rows_vizier(tl, cat, grp):
    """Rows of one VizieR catalogue, with the same names, categories and sizes the online checks use."""
    import aletheia_crossmatch as xm
    import aletheia_imposters as im
    out = []
    for key in tl.keys():
        t = tl[key]
        if grp == "known":
            label, category = xm._table_info(key)
        else:
            label, category = im._label(key, _imposter_tables())
        for row in t:
            try:
                c = xm._row_coord(row)
            except Exception:
                continue
            radius = im._radius_arcmin(row, t) if grp == "imposters" else None
            out.append((grp, key, label, category, xm._name_of(row, t), "", float(c.ra.deg), float(c.dec.deg),
                        radius, None))
    return out


def _b_expr():
    """Galactic latitude in ADQL (degrees), from J2000 RA/Dec."""
    return ("DEGREES(ASIN(SIN(RADIANS(dec)) * SIN(RADIANS(27.12825)) + COS(RADIANS(dec)) * COS(RADIANS(27.12825)) "
            "* COS(RADIANS(ra - 192.85948))))")


def _adql(step):
    import aletheia_crossmatch as xm
    if step == "simbad:pn":
        return "SELECT main_id, ra, dec, otype FROM basic WHERE otype IN ('PN', 'PN?') AND ra IS NOT NULL"
    if step == "simbad:field":
        types = ", ".join(f"'{t}'" for t in FIELD_OTYPES)
        return f"SELECT main_id, ra, dec, otype FROM basic WHERE otype IN ({types}) AND ra IS NOT NULL"
    d0 = int(step.split(":")[-1])
    types = ", ".join(f"'{t}'" for t in xm.GALAXY_TYPES)
    return ("SELECT main_id, ra, dec, otype, galdim_majaxis FROM basic WHERE "
            f"otype IN ({types}) AND galdim_majaxis IS NOT NULL AND dec >= {d0} AND dec < {d0 + 10} "
            f"AND ABS({_b_expr()}) < {GAL_B_LIMIT}")


def _rows_simbad(t, step):
    grp = "simbad_pn" if step == "simbad:pn" else ("simbad_field" if step == "simbad:field" else "simbad_galaxies")
    if t is None:
        return grp, []
    cols = {c.lower(): c for c in t.colnames}
    out = []
    for row in t:
        try:
            ra, dec = float(row[cols["ra"]]), float(row[cols["dec"]])
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(ra) and math.isfinite(dec)):
            continue
        name = " ".join(str(row[cols["main_id"]]).split())
        otype = str(row[cols["otype"]]).strip()
        major = None
        if "galdim_majaxis" in cols:
            try:
                major = float(row[cols["galdim_majaxis"]])
            except (TypeError, ValueError):
                major = None
            if major is None or not math.isfinite(major):
                continue
        out.append((grp, step, "SIMBAD", otype, name, otype, ra, dec, None, major))
    return grp, out


def _save_to_drive(local, drive):
    """The library file goes to Drive through a temporary name (never left half written)."""
    if drive is None:
        return
    import aletheia_index as ix
    try:
        Path(drive).parent.mkdir(parents=True, exist_ok=True)
        ix.copy_file(local, drive, None, "", "saving the sky library to your Drive")
    except Exception:
        pass


def prepare(folders, progress=print):
    """Copies the library from Drive to the fast local disk (once per Colab start) and points the checks at it.
    folders: (local folder, Drive folder or None). Returns the local path (it may not exist yet)."""
    import aletheia_index as ix
    local = Path(folders[0]) / DB_NAME
    local.parent.mkdir(parents=True, exist_ok=True)
    drive = Path(folders[1]) / DB_NAME if folders[1] else None
    if not local.exists() and drive is not None:
        try:
            if ix._drive_has(drive):
                progress("copying the sky library from your Drive...")
                ix.copy_file(drive, local, progress, "", "copying the sky library from your Drive")
        except Exception as exc:
            progress(f"the sky library could not be copied from your Drive ({' '.join(str(exc).split())[:80]})")
    use(local)
    return local


def build(folders, progress=print, vizier_get=None, tap=None, only=None, limit_s=3600):
    """Downloads every step not yet in the library (or the steps named in only), one step at a time.
    Each step is saved (and copied to Drive) as soon as it is done, so an interrupted build carries on
    later. Returns a list of (step, rows or error text)."""
    import aletheia_upload as up
    vizier_get, tap = vizier_get or _vizier_get, tap or _tap
    local = prepare(folders, progress)
    drive = Path(folders[1]) / DB_NAME if folders[1] else None
    con = connect(local)
    done = {r[0] for r in con.execute("SELECT step FROM manifest")}
    todo = [(s, g) for s, g in steps_of() if (only is None or s in only or g in only) and s not in done]
    report, t_all = [], time.time()
    for k, (step, grp) in enumerate(todo, 1):
        if time.time() - t_all > limit_s:
            report.append((step, "not started: time limit for this build reached (it carries on next time)"))
            break
        progress(f"sky library: step {k} of {len(todo)}: {step}...")
        t0 = time.time()
        try:
            if step.startswith("vizier:"):
                cat = step.split(":", 1)[1]
                tl = up.waited(lambda: vizier_get(cat), 600, f"VizieR {cat}")
                rows, source = _rows_vizier(tl, cat, grp), f"VizieR {cat}"
            else:
                adql = _adql(step)
                t = up.waited(lambda: tap(adql), 600, f"SIMBAD {step}")
                if t is not None and len(t) >= SIMBAD_MAXREC:
                    raise RuntimeError(f"{len(t)} rows: the answer was cut at the row limit, not saved")
                grp, rows = _rows_simbad(t, step)
                source = "SIMBAD TAP: " + adql[:300]
        except Exception as exc:
            report.append((step, "failed: " + " ".join(str(exc).split())[:160]))
            progress(f"sky library: {step} failed ({' '.join(str(exc).split())[:100]}); it is tried again next time")
            continue
        with con:
            key = step.split(":", 1)[1] if step.startswith("vizier:") else step
            con.execute("DELETE FROM entries WHERE grp = ? AND (tkey = ? OR tkey LIKE ?)", (grp, key, key + "/%"))
            con.executemany("INSERT INTO entries VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
            con.execute("INSERT OR REPLACE INTO manifest VALUES (?,?,?,?,?,?,?,?)",
                        (step, grp, source, len(rows), time.strftime("%Y-%m-%d %H:%M"), round(time.time() - t0, 1),
                         LIB_VERSION, ""))
        report.append((step, len(rows)))
        _save_to_drive(local, drive)
    con.close()
    use(local)
    return report


# ------------------------------------------------------------------------------------------ searches
def cone(groups, coord, radius_arcmin, tkeys=None):
    """Entries of the groups within radius_arcmin of coord, nearest first, each with sep_arcmin.
    A new connection per call, so it is safe from the checks' worker threads."""
    if PATH is None:
        raise RuntimeError("no sky library on this computer")
    r_deg = radius_arcmin / 60.0
    ra0, dec0 = float(coord.ra.deg), float(coord.dec.deg)
    d_lo, d_hi = max(-90.0, dec0 - r_deg), min(90.0, dec0 + r_deg)
    cosd = math.cos(math.radians(min(89.9, max(abs(d_lo), abs(d_hi)))))
    half = 180.0 if (d_lo <= -89.9 or d_hi >= 89.9 or r_deg / max(cosd, 1e-6) >= 180) else r_deg / cosd
    con = sqlite3.connect(str(PATH), timeout=30)
    q = ("SELECT grp, tkey, label, category, name, otype, ra, dec, radius_arcmin, major_arcmin FROM entries "
         f"WHERE grp IN ({','.join('?' * len(groups))}) AND dec BETWEEN ? AND ?")
    args = list(groups) + [d_lo, d_hi]
    if half < 180.0:
        lo, hi = (ra0 - half) % 360.0, (ra0 + half) % 360.0
        if lo <= hi:
            q += " AND ra BETWEEN ? AND ?"
            args += [lo, hi]
        else:
            q += " AND (ra >= ? OR ra <= ?)"
            args += [lo, hi]
    rows = con.execute(q, args).fetchall()
    con.close()
    if tkeys is not None:
        rows = [r for r in rows if any(r[1] == k or r[1].startswith(k) for k in tkeys)]
    if not rows:
        return []
    ra, dec = np.radians([r[6] for r in rows]), np.radians([r[7] for r in rows])
    a0, d0 = math.radians(ra0), math.radians(dec0)
    cos_sep = np.sin(d0) * np.sin(dec) + np.cos(d0) * np.cos(dec) * np.cos(ra - a0)
    sep = np.degrees(np.arccos(np.clip(cos_sep, -1, 1))) * 60.0
    out = [dict(grp=r[0], tkey=r[1], label=r[2], category=r[3], name=r[4], otype=r[5], ra=r[6], dec=r[7],
                radius_arcmin=r[8], major_arcmin=r[9], sep_arcmin=float(s))
           for r, s in zip(rows, sep) if s <= radius_arcmin]
    return sorted(out, key=lambda e: e["sep_arcmin"])


def by_name(text):
    """Session 41c: (ra, dec) of a catalogued object by name ("NGC 7293", "M 57", "SNR G304.4-03.1"), from the
    local sky library, so names work as a rough position even when SIMBAD does not answer. None if not found."""
    if PATH is None or not text:
        return None
    key = "".join(str(text).split()).lower()
    con = sqlite3.connect(str(PATH), timeout=30)
    try:
        row = con.execute("SELECT ra, dec FROM entries WHERE replace(lower(name), ' ', '') = ? LIMIT 1",
                          (key,)).fetchone()
        if row is None and len(key) >= 4:
            row = con.execute("SELECT ra, dec FROM entries WHERE replace(lower(name), ' ', '') LIKE ? LIMIT 1",
                              (f"%{key}%",)).fetchone()
    finally:
        con.close()
    return (float(row[0]), float(row[1])) if row else None


def note(grp):
    return f" (local library, copied {copied_on(grp)})"


def summary():
    """One line for the report: what the library holds and how old it is."""
    m = manifest()
    if not m:
        return "no sky library yet"
    n_steps, n_all = len(m), len(steps_of())
    rows = sum(v["rows"] or 0 for v in m.values())
    dates = sorted(v["fetched"] for v in m.values())
    return (f"{n_steps} of {n_all} parts, {rows:,} entries, copied {dates[0][:10]}"
            + (f" to {dates[-1][:10]}" if dates[-1][:10] != dates[0][:10] else ""))


def to_json(path):
    return json.dumps(manifest(path), indent=1)
