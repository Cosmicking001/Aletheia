"""
aletheia_astap: plate solving with ASTAP on this computer (Session 31b), so pictures with no position solve
even when the astrometry.net website is down.

ASTAP (Han Kleijn, www.hnsky.org, free) matches the picture's stars against its own star database (D50:
fields from about 0.2 to 10 degrees across, 900 MB, installed once by install.sh). It only answers WHERE the
picture points (centre, scale, rotation); what is in that spot is still decided by Aletheia's own checks.

solve(disp, scale_guess, hint) runs the ASTAP command-line solver on a temporary FITS copy of the reduced
picture and returns a WCS for the same pixels, or raises RuntimeError with the reason.
"""
import glob
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

DB_DIRS = ("/opt/astap", "/usr/share/astap/data", "/usr/share/astap", "/usr/local/share/astap",
           str(Path.home() / ".astap"))
BINARIES = ("astap_cli", "astap-cli", "/opt/astap/astap_cli", "/opt/astap/astap")
RUN_LIMIT_S = 120         # one ASTAP run (a whole-sky search for a small field can take minutes)
TOTAL_LIMIT_S = 480       # all runs for one picture (a field-size ladder when the scale is unknown)
# field heights (degrees) tried when the pixel scale is unknown, most common amateur fields first
FOV_LADDER = (1.0, 0.6, 1.6, 0.4, 2.5, 0.25, 4.0, 6.5, 10.0, 16.0)   # Session 41d: wide fields too


def binary():
    for b in BINARIES:
        p = shutil.which(b) if "/" not in b else (b if os.access(b, os.X_OK) else None)
        if p:
            return p
    return None


def database(fov_deg=None):
    """(folder, abbreviation) of the installed star database for this field, or (None, None).
    Session 41d: the D databases cover fields up to about 6 deg; wider fields need G05 (3 to 20 deg) or W08
    (over 20 deg), which update.sh now installs too."""
    order = ("d80", "d50", "d20", "d05", "v50", "g05", "w08")
    if fov_deg and fov_deg > 20:
        order = ("w08", "g05") + order
    elif fov_deg and fov_deg > 5:
        order = ("g05", "w08") + order
    for abbr in order:
        for d in DB_DIRS:
            if glob.glob(os.path.join(d, f"{abbr}_*.*")):
                return d, abbr
    return None, None


def available():
    return binary() is not None and database()[0] is not None


def why_not():
    """Plain reason ASTAP cannot run, or "" when it can."""
    if binary() is None:
        return "ASTAP is not installed (no astap_cli program; run Update-Aletheia.bat)"
    if database()[0] is None:
        return "ASTAP's star database is missing (run Update-Aletheia.bat; it downloads about 900 MB once)"
    return ""


def _write_fits(disp, path):
    """The same 16-bit FITS copy that astrometry.net gets, so the answer maps onto the same pixels."""
    import aletheia_upload as up
    Path(path).write_bytes(up._fits_bytes(disp))


def _read_wcs(base):
    """ASTAP's answer: base.ini (PLTSOLVD=T) and base.wcs (a FITS header)."""
    from astropy.io import fits
    from astropy.wcs import WCS
    ini = Path(str(base) + ".ini")
    if not ini.exists():
        return None, "ASTAP wrote no result"
    vals = {}
    for line in ini.read_text(errors="replace").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            vals[k.strip()] = v.strip()
    if vals.get("PLTSOLVD", "F").upper().startswith("F"):
        return None, vals.get("ERROR") or vals.get("WARNING") or "no match"
    wf = Path(str(base) + ".wcs")
    if wf.exists():
        text = wf.read_bytes().decode("ascii", "replace")
        cards = [text[i:i + 80] for i in range(0, len(text), 80)] if "\n" not in text.strip() else text.splitlines()
        hdr = fits.Header.fromstring("\n".join(c for c in cards if c.strip()), sep="\n")
    else:   # the .ini carries the same numbers
        hdr = fits.Header()
        for k in ("CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2", "CD1_1", "CD1_2", "CD2_1", "CD2_2"):
            if k in vals:
                hdr[k] = float(vals[k])
        hdr["CTYPE1"], hdr["CTYPE2"] = "RA---TAN", "DEC--TAN"
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return WCS(hdr, naxis=2), ""


def solve(disp, scale_guess=None, hint=None, progress=print, limit_s=TOTAL_LIMIT_S, runner=None, also_ladder=False):
    """disp: the reduced picture (FITS orientation); scale_guess: arcsec per pixel of disp, or None;
    hint: rough position (SkyCoord) or None (then the whole sky is searched)."""
    exe = binary()
    db, abbr = database()
    if exe is None or db is None:
        raise RuntimeError("ASTAP or its star database is not installed")
    H = disp.shape[0]
    fovs = [H * scale_guess / 3600.0] if scale_guess else list(FOV_LADDER)
    if scale_guess and also_ladder:   # a remembered scale may belong to another telescope: try the ladder after it
        fovs += [x for x in FOV_LADDER if abs(x / fovs[0] - 1) > 0.25]
    run = runner or (lambda cmd, t: subprocess.run(cmd, capture_output=True, text=True, timeout=t))
    t0, last = time.time(), ""
    with tempfile.TemporaryDirectory(prefix="aletheia_astap_") as tmp:
        img = Path(tmp) / "field.fits"
        _write_fits(disp, img)
        for n, fov in enumerate(fovs, 1):
            left = limit_s - (time.time() - t0)
            if left < 5:
                last = f"no match within {limit_s} s"
                break
            where = (f"near {hint.to_string('hmsdms', precision=0)}" if hint is not None else "over the whole sky")
            progress(f"ASTAP on this computer: field about {fov:.2f} deg, searching {where}"
                     + (f" ({n} of {len(fovs)}, {time.time() - t0:.0f} s so far)..." if len(fovs) > 1 else "..."))
            base = Path(tmp) / f"try{n}"
            db, abbr = database(fov)      # Session 41d: the right database for this field size
            cmd = [exe, "-f", str(img), "-o", str(base), "-d", db, "-D", abbr, "-fov", f"{fov:.3f}", "-z", "1" if min(disp.shape) < 1600 else "0", "-wcs"]   # Session 41e: no binning of small pictures
            if hint is not None:
                cmd += ["-ra", f"{hint.ra.deg / 15.0:.5f}", "-spd", f"{hint.dec.deg + 90.0:.4f}",
                        "-r", f"{max(15.0, 2.0 * fov):.0f}"]
            else:
                cmd += ["-r", "180"]
            try:
                run(cmd, min(RUN_LIMIT_S, left))
            except subprocess.TimeoutExpired:
                last = f"no match within {RUN_LIMIT_S} s at {fov:.2f} deg"
                continue
            w, why = _read_wcs(base)
            if w is not None:
                return dict(wcs=w, fov=fov, seconds=round(time.time() - t0, 1), database=abbr)
            last = why
    raise RuntimeError(f"ASTAP found no match ({last})")
