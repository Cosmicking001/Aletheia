"""
aletheia_index: plate solving on this computer with the real astrometry.net engine (Session 23e).

Why: the home-made quick solve kept failing on small, tightly cropped fields (StDr 166: about 10 x 7 arcmin
at about 0.5 arcsec per pixel), and the astrometry.net website can wait in its queue for many minutes.
Here the same engine runs inside Colab (the "astrometry" Python package), with its ready-made star index
files downloaded once into My Drive > Aletheia > index and reused for every later image.

Index files used (made by the astrometry.net team from Gaia, 2MASS and Tycho-2):
  wide fields (over ~35')     4100 series (whole sky, Tycho-2), 4200 scale 7, 5200 scales 5, 6   about 130 MB
  medium fields (15 to 60')   5200 scales 3 and 4 for the sky tile around your position          about 76 MB
  small fields (9 to 25')     5200 scale 2                                                      about 101 MB
  very small (5 to 14')       5200 scale 1                                                      about 198 MB
The sky is cut into 48 tiles; only the tile(s) around your rough position are downloaded, so a new part of
the sky costs a new download, but the same part of the sky (or a wide field) is instant the next time.
A stage is only downloaded when the stages before it did not solve the image.
"""
import math
import time
from pathlib import Path

import numpy as np

URLS = {
    "4100": "http://data.astrometry.net/4100/index-41{s:02d}.fits",
    "4200": "http://data.astrometry.net/4200/index-42{s:02d}-{hp:02d}.fits",
    "5200": "https://portal.nersc.gov/project/cosmo/temp/dstn/index-5200/LITE/index-52{s:02d}-{hp:02d}.fits",
}
NSIDE = {"4100": 0, "4200": 1, "5200": 2}       # 0 = one file for the whole sky; 1 = 12 tiles; 2 = 48 tiles
SIZE_MB = {("4100", 8): 95, ("4100", 9): 50, ("4100", 10): 25, ("4100", 11): 10, ("4100", 12): 5.3, ("4100", 13): 2.7,
           ("4100", 14): 1.4, ("4100", 15): 0.7, ("4100", 16): 0.4, ("4100", 17): 0.2, ("4100", 18): 0.2,
           ("4100", 19): 0.1, ("4200", 7): 13.8, ("5200", 6): 6.4, ("5200", 5): 12.8, ("5200", 4): 25.4,
           ("5200", 3): 51.0, ("5200", 2): 101.2, ("5200", 1): 197.7}
# (name, files, smallest and largest field width in arcmin the stage is meant for, tile sampling radius deg)
# (index scale s suits images about 6 * sqrt(2)**s arcmin across: s 1 about 8', s 2 about 12', s 4 about 24',
#  s 6 about 1 degree, s 9 about 3 degrees)
STAGES = (
    ("wide fields", [("4100", s) for s in range(9, 20)] + [("4200", 7), ("5200", 6), ("5200", 5)], 35, 1e9, 2.0),
    ("medium fields", [("5200", 4), ("5200", 3)], 15, 60, 0.6),
    ("small fields", [("5200", 2)], 9, 25, 0.4),
    ("very small fields", [("5200", 1)], 5, 14, 0.3),
)
MAX_SCALE = 120.0         # arcsec per pixel (Session 40: wide lens fields too): wider than any camera and telescope or camera lens Aletheia expects
STARS = 150               # brightest image stars given to the engine (more only slows the search)
SOLVE_LIMIT_S = 60        # one engine run (it normally takes a second or two with a rough position)
DOWNLOAD_TIMEOUT_S = 60   # no data for this long: the download is abandoned


TICK = None   # Session 27c: set by the screen; called often during long waits (Stop button, screen updates)


def tick():
    if TICK is not None:
        TICK()


# ------------------------------------------------------------------------------------------- sky tiles
def healpix(ra_deg, dec_deg, nside):
    """The tile number used in the index file names (astrometry.net's own healpix layout, util/healpix.c)."""
    ra, dec = math.radians(ra_deg), math.radians(dec_deg)
    vx, vy, vz = math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)
    twothirds, halfpi = 2.0 / 3.0, 0.5 * math.pi
    phi = math.atan2(vy, vx)
    if phi < 0.0:
        phi += 2.0 * math.pi
    phi_t = math.fmod(phi, halfpi)
    offset = int(round((phi - phi_t) / halfpi)) % 4
    if vz >= twothirds or vz <= -twothirds:
        north = vz >= twothirds
        zf = 1.0 if north else -1.0
        root = (1.0 - vz * zf) * 3.0 * (nside * (2.0 * phi_t - math.pi) / math.pi) ** 2
        kx = math.sqrt(root) if root > 0 else 0.0
        root = (1.0 - vz * zf) * 3.0 * (nside * 2.0 * phi_t / math.pi) ** 2
        ky = math.sqrt(root) if root > 0 else 0.0
        xx, yy = (nside - kx, nside - ky) if north else (ky, kx)
        x, y = min(nside - 1, int(math.floor(xx))), min(nside - 1, int(math.floor(yy)))
        base = offset if north else 8 + offset
    else:
        zunits = (vz + twothirds) / (4.0 / 3.0)
        phiunits = phi_t / halfpi
        xx, yy = (zunits + phiunits) * nside, (zunits - phiunits + 1.0) * nside
        if xx >= nside:
            xx -= nside
            if yy >= nside:
                yy -= nside
                base = offset
            else:
                base = ((offset + 1) % 4) + 4
        else:
            if yy >= nside:
                yy -= nside
                base = offset + 4
            else:
                base = 8 + offset
        x = max(0, min(nside - 1, int(math.floor(xx))))
        y = max(0, min(nside - 1, int(math.floor(yy))))
    return base * nside * nside + x * nside + y


def tiles_near(ra_deg, dec_deg, radius_deg, nside):
    """Tiles touching a circle around the position (the centre plus 16 points on two rings)."""
    out = {healpix(ra_deg, dec_deg, nside)}
    for r in (0.5 * radius_deg, radius_deg):
        for k in range(8):
            a = math.radians(45.0 * k)
            dec = max(-89.999, min(89.999, dec_deg + r * math.cos(a)))
            ra = (ra_deg + r * math.sin(a) / max(0.01, math.cos(math.radians(dec)))) % 360.0
            out.add(healpix(ra, dec, nside))
    return sorted(out)


def file_names(stage, ra_deg, dec_deg):
    """[(url, file name, approximate MB)] for one stage."""
    _, files, _, _, rad = stage
    out = []
    for series, s in files:
        if NSIDE[series] == 0:
            url = URLS[series].format(s=s)
            out.append((url, url.rsplit("/", 1)[1], SIZE_MB.get((series, s), 10)))
        else:
            for hp in tiles_near(ra_deg, dec_deg, rad, NSIDE[series]):
                url = URLS[series].format(s=s, hp=hp)
                out.append((url, url.rsplit("/", 1)[1], SIZE_MB.get((series, s), 50)))
    return out


# ------------------------------------------------------------------------------------------- downloads
STALL_S = 45   # Session 27d: a copy or download where nothing moves for this long is given up


def _background(work, what, progress=None, label="", stall_s=None):
    """Session 27d: runs work(box) in a helper thread and waits for it here, calling tick() every 0.3 s,
    so the Stop button always works and a stalled Google Drive read or network download can never freeze
    the screen. work() sets box["moved"] = time.time() whenever bytes move and box["got"] = bytes so far;
    after stall_s seconds without movement the work is abandoned (IOError). An abandoned helper is told
    to stop (box["abandon"]) and only ever writes to its own temporary file."""
    import threading
    stall_s = STALL_S if stall_s is None else stall_s
    box = dict(done=False, err=None, res=None, moved=time.time(), got=0, abandon=False)

    def run():
        try:
            box["res"] = work(box)
        except BaseException as exc:   # noqa: BLE001 (handed back to the waiting side)
            box["err"] = exc
        finally:
            box["done"] = True

    th = threading.Thread(target=run, daemon=True)
    t0, last = time.time(), time.time()
    th.start()
    try:
        while not box["done"]:
            th.join(0.3)
            tick()
            if box["done"]:
                break
            if time.time() - box["moved"] > stall_s:
                raise IOError(f"{what}: nothing arrived for {stall_s} s (Google Drive or the network stalled)")
            if progress is not None and time.time() - last > 2:
                last = time.time()
                total = box.get("total") or 0
                pct = f" {100 * box['got'] / total:.0f}%" if total else ""
                progress(f"{label}{what}:{pct} ({box['got'] / 1e6:.0f} MB, {time.time() - t0:.0f} s)")
    except BaseException:
        box["abandon"] = True
        raise
    if box["err"] is not None:
        raise box["err"]
    return box["res"]


def _part_name(dest):
    import os
    return dest.with_name(f"{dest.name}.{os.getpid()}_{time.time_ns()}.part")


def looks_whole(path):
    """A star index is a FITS file: its size is a whole number of 2880-byte blocks and it starts with
    SIMPLE. A file cut short by an interrupted copy fails this test (and is fetched again)."""
    try:
        size = Path(path).stat().st_size
        if size == 0 or size % 2880:
            return False
        with open(path, "rb") as fh:
            return fh.read(6) == b"SIMPLE"
    except OSError:
        return False


def copy_file(src, dest, progress=None, label="", what=None):
    """Copies src to dest through a temporary file, in a helper thread (see _background); dest only
    appears when the copy is complete and has the source's exact size."""
    src, dest = Path(src), Path(dest)
    part = _part_name(dest)

    def work(box):
        box["total"] = src.stat().st_size
        box["moved"] = time.time()
        with open(src, "rb") as a, open(part, "wb") as b:
            while True:
                if box["abandon"]:
                    raise IOError("abandoned")
                chunk = a.read(4 << 20)
                if not chunk:
                    break
                b.write(chunk)
                box["got"] += len(chunk)
                box["moved"] = time.time()
        if box["got"] != box["total"]:
            raise IOError(f"{src.name}: copy incomplete")
        return box["got"]

    try:
        _background(work, what or f"copying {src.name}", progress, label)
        part.replace(dest)
    finally:
        try:
            part.unlink()
        except OSError:
            pass
    return dest


def download(url, dest, progress=print, label="", http=None):
    """Downloads to dest through a temporary file (so a broken download is never mistaken for a good one),
    in a helper thread: Stop works at once and a stalled connection is given up after STALL_S seconds."""
    import requests
    http = http or requests
    dest = Path(dest)
    part = _part_name(dest)

    def work(box):
        with http.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT_S) as r:
            r.raise_for_status()
            box["total"] = int(r.headers.get("content-length") or 0)
            box["moved"] = time.time()
            with open(part, "wb") as fh:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if box["abandon"]:
                        raise IOError("abandoned")
                    fh.write(chunk)
                    box["got"] += len(chunk)
                    box["moved"] = time.time()
        if box["total"] and part.stat().st_size != box["total"]:
            raise IOError(f"{dest.name} arrived incomplete")
        return True

    try:
        _background(work, f"downloading star index {dest.name}", progress, label)
        part.replace(dest)
    finally:
        try:
            part.unlink()
        except OSError:
            pass
    return dest


def _drive_has(path):
    """Checks for a file in Google Drive without risking a freeze (a stalled Drive answers nothing)."""
    try:
        return bool(_background(lambda box: Path(path).exists() and Path(path).stat().st_size > 0,
                                "checking your Drive", stall_s=20))
    except IOError:
        return False


def ensure(stage, ra_deg, dec_deg, folders, progress=print, label="", fetch=None, offline=False):
    """Makes sure the stage's files are on the fast local disk; returns their paths.
    folders: (local folder, Drive folder or None). A file found in Drive is copied to the local disk
    (seconds); a new download is also copied to Drive so it is never downloaded again.
    Session 27d: every copy and download can be stopped and gives up when it stalls; a file cut short
    (on the local disk or in Drive) is noticed and fetched again from the web."""
    local, drive = Path(folders[0]), (Path(folders[1]) if folders[1] else None)
    local.mkdir(parents=True, exist_ok=True)
    if drive is not None:
        try:
            _background(lambda box: drive.mkdir(parents=True, exist_ok=True), "opening your Drive", stall_s=20)
        except IOError:
            progress(f"{label}your Google Drive is not answering; the star index files will come from the web")
            drive = None
    fetch = fetch or download
    paths = []
    for url, name, mb in file_names(stage, ra_deg, dec_deg):
        dest = local / name
        if dest.exists() and not looks_whole(dest):
            dest.unlink()       # cut short earlier: fetch it again
        if not dest.exists() and offline:
            continue        # Session 44: only the files already on this computer; never a download during a solve
        if not dest.exists():
            got = False
            if drive is not None and _drive_has(drive / name):
                progress(f"{label}copying star index {name} from your Drive...")
                try:
                    copy_file(drive / name, dest, progress, label, f"copying star index {name} from your Drive")
                    got = looks_whole(dest)
                    if not got:
                        dest.unlink()
                        progress(f"{label}the copy of {name} in your Drive is incomplete; downloading it again...")
                except IOError as exc:
                    progress(f"{label}{' '.join(str(exc).split())[:90]}; downloading {name} from the web instead...")
                    drive = None    # Drive is stalling: do not wait on it again in this solve
            if not got:
                progress(f"{label}downloading star index {name} (about {mb:.0f} MB, once only)...")
                fetch(url, dest, progress, label)
                if drive is not None:
                    try:      # the Drive copy also goes through a temporary name, so it is never left half-written
                        copy_file(dest, drive / name, None, label, f"saving {name} to your Drive")
                    except Exception:
                        pass        # Drive full, stalled or not mounted: it will simply be downloaded again next time
        paths.append(dest)
    return paths


# ------------------------------------------------------------------------------------------- solving
def _engine():
    try:
        import astrometry   # noqa: F401
        return astrometry
    except ImportError:
        import subprocess
        import sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "astrometry"])
        import astrometry
        return astrometry


def _engine_job(job):
    """The engine itself (runs in a separate process, so a search that takes too long can be stopped)."""
    astrometry = _engine()
    with astrometry.Solver([Path(p) for p in job["paths"]]) as solver:
        sol = solver.solve(
            stars=job["stars"],
            size_hint=astrometry.SizeHint(lower_arcsec_per_pixel=job["lo"], upper_arcsec_per_pixel=job["hi"]),
            position_hint=(astrometry.PositionHint(ra_deg=job["ra"], dec_deg=job["dec"], radius_deg=job["rad"])
                           if job["rad"] > 0 else None),
            solution_parameters=astrometry.SolutionParameters(
                sip_order=1, logodds_callback=lambda logodds: astrometry.Action.STOP))
    if not sol.has_match():
        return {}
    m = sol.best_match()
    return dict(fields={k: [v[0], v[1]] for k, v in m.wcs_fields.items()}, logodds=float(m.logodds),
                matched=len(m.stars))


def _start_engine(xy, paths, ra_deg, dec_deg, hint_radius_deg, scale_range, nstars):
    """Starts one engine process; returns a handle for _poll_engine / _finish_engine / _kill_engine."""
    import json
    import subprocess
    import sys
    import tempfile
    _engine()   # installs the engine the first time
    job = dict(stars=[[float(x) + 1.0, float(y) + 1.0] for x, y in np.asarray(xy, float)[:nstars]],
               paths=[str(Path(p).resolve()) for p in paths], ra=float(ra_deg or 0.0) % 360.0, dec=float(dec_deg or 0.0),
               rad=float(hint_radius_deg), lo=float(scale_range[0]), hi=float(scale_range[1]))
    td = tempfile.TemporaryDirectory()
    inp, out = Path(td.name) / "job.json", Path(td.name) / "result.json"
    inp.write_text(json.dumps(job))
    # messages go to a file: a pipe that is not read while polling could fill and stall the engine
    errf = open(Path(td.name) / "err.txt", "w")
    proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), str(inp), str(out)],
                            stdout=subprocess.DEVNULL, stderr=errf, text=True)
    return dict(proc=proc, td=td, out=out, errf=errf, t=time.time())


def _kill_engine(h):
    proc = h["proc"]
    if proc.poll() is None:
        proc.kill()
        try:
            proc.wait(timeout=10)
        except Exception:
            pass        # Session 27e: never wait on a process that does not go away
    try:
        h["errf"].close()
    except Exception:
        pass


def _finish_engine(h):
    """(astropy WCS, logodds, matched) or None, for a finished engine process; cleans up."""
    import json
    from astropy.io import fits
    from astropy.wcs import WCS
    _kill_engine(h)
    try:
        err = (Path(h["td"].name) / "err.txt").read_text(errors="replace")
        if not h["out"].exists():
            raise RuntimeError("the engine stopped: " + " ".join((err or "").split())[-160:])
        res = json.loads(h["out"].read_text())
    finally:
        h["td"].cleanup()
    if not res:
        return None
    hdr = fits.Header()
    for k, (v, c) in res["fields"].items():
        hdr[k] = (v, c)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w = WCS(hdr, naxis=2)
    return w, res["logodds"], res["matched"]


def run_engine(xy, paths, ra_deg, dec_deg, hint_radius_deg, scale_range=(0.1, MAX_SCALE), limit_s=SOLVE_LIMIT_S,
               nstars=STARS):
    """Runs astrometry.net on the nstars brightest star positions xy (pixels, 0-based, brightest first).
    Returns (astropy WCS for 0-based pixels, logodds, number of matched stars) or None; TimeoutError when the
    search takes longer than limit_s (the search is then really stopped, not left running).
    The fit is a plain refined tangent-plane solution (sip_order 1): in tests, distortion terms fitted to the
    10 to 60 matched stars bent the picture's edges by up to 20 arcsec instead of correcting them.
    The WCS is in the FITS convention (pixels counted from 1, as the engine was given them), which is what
    astropy expects in a header: astropy's all_pix2world(x, y, 0) adds the 1 itself."""
    h = _start_engine(xy, paths, ra_deg, dec_deg, hint_radius_deg, scale_range, nstars)
    try:
        # Session 27c: polled every half second, so a Stop press ends the search at once
        while h["proc"].poll() is None:
            if time.time() - h["t"] > limit_s:
                raise TimeoutError(f"no match within {limit_s:.0f} s")
            tick()
            time.sleep(0.5)
    except BaseException:
        _kill_engine(h)
        h["td"].cleanup()
        raise
    return _finish_engine(h)


def order_stages(field_arcmin=None):
    """Stages to try: all of them in order, or (field size known) the ones meant for that size first."""
    if not field_arcmin:
        return list(STAGES)
    fit = [s for s in STAGES if s[2] <= field_arcmin <= s[3]]
    return fit + [s for s in STAGES if s not in fit]


# two passes: first every stage with the 50 brightest stars (a correct match is found in about a second, a
# hopeless search gives up quickly), then the downloaded stages again with 150 stars (crowded wide fields
# whose brightest stars are flattened in a JPG need more of them)
PASSES = ((60, 15), (200, 25))       # (stars, seconds per engine run); Session 42c: good stars match in seconds


def solve(xy, shape, ra_deg, dec_deg, folders, progress=print, field_arcmin=None, hint_radius_deg=None,
          fetch=None, limit_total_s=420, offline=False):
    """Tries the stages one by one until the image solves. Returns dict(wcs, logodds, matched, stage) or
    raises RuntimeError saying what was tried (with .engine_ran True when the engine really searched)."""
    if len(xy) < 8:
        raise RuntimeError(f"only {len(xy)} stars found in the image; the engine needs at least 8")
    t0 = time.time()
    tried, last_err, ready, ran = [], "", {}, False
    stages = order_stages(field_arcmin)
    longest = float(max(shape))
    for p, (nstars, lim) in enumerate(PASSES, 1):
        for n, stage in enumerate(stages, 1):
            if time.time() - t0 > limit_total_s:
                break
            label = f"local solve ({stage[0]}, step {n} of {len(stages)}" + (", second try" if p > 1 else "") + "): "
            if stage[0] not in ready:
                if p > 1:
                    continue
                try:
                    ready[stage[0]] = ensure(stage, ra_deg, dec_deg, folders, progress, label, fetch, offline)
                    if not ready[stage[0]]:
                        tried.append(stage[0] + " (no index files here)")
                        continue
                except Exception as exc:
                    last_err = f"download failed: {' '.join(str(exc).split())[:80]}"
                    progress(label + last_err)
                    tried.append(stage[0] + " (download failed)")
                    continue
            paths = ready[stage[0]]
            if not paths:
                continue
            progress(label + f"matching the {min(nstars, len(xy))} brightest stars against {len(paths)} index "
                             f"files (at most {lim} s)...")
            rad = hint_radius_deg if hint_radius_deg else (5.0 if stage[0] == "wide fields" else 2.0)
            # each stage only looks for pixel scales that give a field of the size it is meant for
            lo = 0.6 * stage[2] * 60.0 / longest
            hi = min(MAX_SCALE, 1.6 * stage[3] * 60.0 / longest)
            try:
                left = limit_total_s - (time.time() - t0)
                if left < 3:
                    break
                res = run_engine(xy, paths, ra_deg, dec_deg, rad, (lo, hi), min(lim, left), nstars)
                ran = True
            except TimeoutError as exc:
                ran, last_err = True, str(exc)
                tried.append(stage[0] + f" ({lim} s)")
                continue
            except Exception as exc:
                last_err = " ".join(str(exc).split())[:80]
                tried.append(stage[0] + " (error)")
                continue
            tried.append(stage[0])
            if res is not None:
                w, lo_, nm = res
                return dict(wcs=w, logodds=lo_, matched=nm, stage=stage[0], seconds=round(time.time() - t0, 1))
    exc = RuntimeError("no match in the local astrometry.net solve (tried " + ", ".join(tried) + ")"
                       + (f"; {last_err}" if last_err else ""))
    exc.engine_ran = ran
    raise exc


BLIND = ("whole-sky wide fields", [("4100", s) for s in range(8, 20)], 40, 1e9, 0.0)


def solve_blind(xy, shape, folders, progress=print, fetch=None):
    """Session 24: no rough position at all. Only wide fields (over about 40 arcmin) can be found this way,
    with the whole-sky Tycho-2 index files (about 230 MB, downloaded once). A small field needs a rough
    position: whole-sky index files for small fields would be tens of gigabytes."""
    if len(xy) < 8:
        raise RuntimeError(f"only {len(xy)} stars found in the image; the engine needs at least 8")
    label = "blind solve (no position given, wide fields only): "
    paths = ensure(BLIND, 0.0, 0.0, folders, progress, label, fetch)
    longest = float(max(shape))
    lo, hi = 0.6 * BLIND[2] * 60.0 / longest, MAX_SCALE
    for nstars, lim in ((40, 45), (80, 60)):
        progress(label + f"matching the {min(nstars, len(xy))} brightest stars against the whole sky (at most {lim} s)...")
        try:
            res = run_engine(xy, paths, None, None, -1.0, (lo, hi), lim, nstars)
        except TimeoutError:
            continue
        if res is not None:
            w, lo_, nm = res
            return dict(wcs=w, logodds=lo_, matched=nm, stage=BLIND[0])
    raise RuntimeError("no match on the whole sky (a blind solve only works for fields wider than about 40')")


# ------------------------------------------------------------------------------------------- whole sky (Session 32)
# All tiles of the sky for the field sizes amateurs use, downloaded once into a folder of your choice (on the PC:
# E:\Document aletheia\astrometry-index). With them any picture solves on this computer with no position at all,
# like the astrometry.net website. Groups are tried most common field size first.
SKY_GROUPS = (
    ("fields 15' to 1 deg", [("5200", 3), ("5200", 4)], 15, 60),
    ("fields 9' to 25'", [("5200", 2)], 9, 25),
    ("fields 30' to 2 deg", [("5200", 5), ("5200", 6)], 30, 120),
    ("fields over 1 deg", [("4100", s) for s in range(8, 20)], 60, 1e9),
    ("fields 5' to 14'", [("5200", 1)], 5, 14),
)
SKY_BATCH_MB = 1600       # index files given to one engine run (keeps memory use moderate)
SKY_RUN_S = 45            # one engine run on one batch (Session 42c: was 60)
SKY_TOTAL_S = 300         # everything, when the field size is unknown (Session 42c: was 900)


def sky_files(groups=SKY_GROUPS):
    """[(url, file name, approximate MB)] for every tile of every group."""
    out, seen = [], set()
    for _, files, _, _ in groups:
        for series, s in files:
            hps = [None] if NSIDE[series] == 0 else range(12 * 4 ** (NSIDE[series] - 1) if NSIDE[series] else 1)
            for hp in hps:
                url = URLS[series].format(s=s) if hp is None else URLS[series].format(s=s, hp=hp)
                name = url.rsplit("/", 1)[1]
                if name not in seen:
                    seen.add(name)
                    out.append((url, name, SIZE_MB.get((series, s), 10)))
    return out


def sky_status(folder, groups=SKY_GROUPS):
    """{group name: (files present, files needed)}"""
    folder = Path(folder)
    out = {}
    for g in groups:
        names = [n for _, n, _ in sky_files([g])]
        have = sum(1 for n in names if (folder / n).exists() and (folder / n).stat().st_size % 2880 == 0)
        out[g[0]] = (have, len(names))
    return out


def sky_ready(folder):
    return any(h for h, _n in sky_status(folder).values())


def _batches(paths, limit_mb=SKY_BATCH_MB):
    out, cur, size = [], [], 0.0
    for p in paths:
        mb = p.stat().st_size / 1e6
        if cur and size + mb > limit_mb:
            out.append(cur)
            cur, size = [], 0.0
        cur.append(p)
        size += mb
    if cur:
        out.append(cur)
    return out


def _sky_memory(path):
    import json
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return {}


def _sky_remember(path, key, group, width_arcmin):
    import json
    if not path:
        return
    try:
        data = _sky_memory(path)
        data[key] = dict(group=group, width=round(float(width_arcmin), 3))
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, indent=1))
    except Exception:
        pass


def _workers():
    import os
    n = os.cpu_count() or 2
    return max(2, min(4, n // 2))


def solve_sky(xy, shape, folder, progress=print, width_arcmin=None, limit_total_s=SKY_TOTAL_S, memory_file=None,
              workers=None, quick=False, skip=None, xy_alt=None):
    # quick (Session 44b): only the size solved last time and the wide fields (seconds); the error then carries
    # .tried_groups, which a later full call passes as skip so nothing is searched twice.
    """No position: the whole sky, group by group (only the group for the field size when it is known).
    Session 32c: faster. (1) A picture of the same size as one solved before starts with that field size and
    a tight scale range (one group, seconds). (2) The parts of a group are searched by several engine processes
    at once (half the processor cores, at most 4); the first match stops the others."""
    if len(xy) < 8:
        raise RuntimeError(f"only {len(xy)} stars found in the image; the engine needs at least 8")
    folder, longest, t0 = Path(folder), float(max(shape)), time.time()
    key = f"{shape[1]}x{shape[0]}"
    mem = _sky_memory(memory_file).get(key) if memory_file else None
    workers = workers or _workers()
    plan = []          # (label, group, lo, hi)
    by_name = {g[0]: g for g in SKY_GROUPS}

    def rng(w_am):
        return 0.85 * w_am * 60.0 / longest, 1.15 * w_am * 60.0 / longest

    if width_arcmin:
        fit = [g for g in SKY_GROUPS if g[2] * 0.8 <= width_arcmin <= g[3] * 1.25] or list(SKY_GROUPS)
        plan += [(g[0], g) + rng(width_arcmin) for g in fit]
    else:
        if mem and mem.get("group") in by_name:          # same picture size as before: that field first
            plan.append((by_name[mem["group"]][0] + " (as last time)", by_name[mem["group"]]) + rng(mem["width"]))
        # Session 40: wide fields first. Their index files are small, so a wide picture solves in seconds and a
        # narrow one loses only a few seconds here, instead of waiting for every narrow group first.
        order = sorted(SKY_GROUPS, key=lambda g: -g[3])   # Session 42c: widest first (smallest files, fastest)
        for g in order:
            plan.append((g[0], g, 0.6 * g[2] * 60.0 / longest, min(MAX_SCALE, 1.6 * g[3] * 60.0 / longest)))
    if quick:
        plan = [x for x in plan if "(as last time)" in x[0] or x[1][2] >= 60][:2]
    if skip:
        plan = [x for x in plan if (x[1][0], round(x[2], 4), round(x[3], 4)) not in skip]
    # Session 44b: one queue of (group, part) jobs, run several at a time across groups, so a wrong guess
    # (a remembered size that belongs to another picture of the same pixel size) no longer holds the right
    # group back; the first match stops everything
    done_groups, jobs, tried, ran = set(), [], [], False
    for label, g, lo, hi in plan:
        done_groups.add((g[0], round(lo, 4), round(hi, 4)))
        paths = [folder / n for _, n, _ in sky_files([g])]
        paths = [p for p in paths if p.exists() and p.stat().st_size % 2880 == 0]
        if not paths:
            tried.append(f"{label} (not downloaded)")
            continue
        run_s = 5 if "(as last time)" in label else (8 if g[2] >= 60 else SKY_RUN_S)
        tried.append(label)
        for batch in _batches(paths):
            jobs.append((label, g, lo, hi, batch, run_s, xy))
            if xy_alt is not None and len(xy_alt) >= 20:   # Session 44e: the bright-star list, same search
                jobs.append((label, g, lo, hi, batch, run_s, xy_alt))
    workers = max(workers, 2)
    progress(f"whole-sky solve on this computer: {len(jobs)} searches ({', '.join(t for t in tried[:4])}), "
             f"{workers} at a time...")
    waiting, running, timed_out = list(jobs), [], False
    try:
        while waiting or running:
            while waiting and len(running) < workers and time.time() - t0 < limit_total_s:
                job = waiting.pop(0)
                running.append((job, _start_engine(job[6], job[4], None, None, -1.0, (job[2], job[3]), 60)))
            if not running:
                timed_out = bool(waiting)
                break
            tick()
            time.sleep(0.25)
            for job, h in list(running):
                label, g, lo, hi, _b, run_s, _xy = job
                if h["proc"].poll() is not None:
                    running[:] = [x for x in running if x[1] is not h]
                    ran = True
                    try:
                        res = _finish_engine(h)
                    except Exception:
                        res = None
                    if res is not None:
                        w, lo_, nm = res
                        try:
                            from astropy.wcs.utils import proj_plane_pixel_scales
                            width = float(np.mean(proj_plane_pixel_scales(w))) * 3600 * longest / 60.0
                        except Exception:
                            width = 0.5 * (lo + hi) * longest / 60.0
                        _sky_remember(memory_file, key, g[0], width)
                        return dict(wcs=w, logodds=lo_, matched=nm, stage=f"whole sky, {g[0]}",
                                    seconds=round(time.time() - t0, 1))
                elif time.time() - h["t"] > run_s or time.time() - t0 > limit_total_s:
                    running[:] = [x for x in running if x[1] is not h]
                    _kill_engine(h)
                    h["td"].cleanup()
                    ran = True
            if time.time() - t0 > limit_total_s and not running:
                timed_out = True
                break
    finally:
        for _j, h in running:
            _kill_engine(h)
            h["td"].cleanup()
    if timed_out:
        tried.append("time up")
    exc = RuntimeError("no match on the whole sky with the index files on this computer (tried "
                       + ", ".join(tried) + ")")
    exc.engine_ran = ran
    exc.tried_groups = done_groups
    raise exc


if __name__ == "__main__":
    import json
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "sky-list":          # file list for the download script
        for url, name, mb in sky_files():
            print(f"{url}\t{name}\t{mb}")
    elif len(sys.argv) > 2 and sys.argv[1] == "sky-status":
        for k, (h, n) in sky_status(sys.argv[2]).items():
            print(f"  {k}: {h} of {n} files")
    else:                                                         # the engine's own process (see run_engine)
        _job = json.loads(Path(sys.argv[1]).read_text())
        Path(sys.argv[2]).write_text(json.dumps(_engine_job(_job)))
