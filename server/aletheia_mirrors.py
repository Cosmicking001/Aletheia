"""
aletheia_mirrors: automatic switch to official SIMBAD / VizieR mirrors when the main Strasbourg (CDS) site
is down (Session 31c).

SIMBAD and VizieR are run by CDS in Strasbourg, and other observatories keep official copies:
  SIMBAD: simbad.cds.unistra.fr (main), simbad.harvard.edu (USA), simbad.idia.ac.za (South Africa)
  VizieR: vizier.cds.unistra.fr (main), vizier.cfa.harvard.edu (USA), vizier.nao.ac.jp (Japan),
          vizier.idia.ac.za (South Africa), vizier.iucaa.ernet.in (India), vizier.china-vo.org (China)
  Survey cutouts (hips2fits): alasky.cds.unistra.fr and its second machine alaskybis.cds.unistra.fr

install() makes every SIMBAD, VizieR and hips2fits call in Aletheia (and in astroquery) use the chosen site.
choose() asks each site in turn (a few seconds each, all at once) and picks the first in the list that answers;
the choice is kept for 10 minutes in results/mirrors.json and checked again after that, in the background,
so a page never waits for it. Nothing about your data is sent: the probe asks each site for its own status page.
"""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SIMBAD = ["simbad.cds.unistra.fr", "simbad.harvard.edu", "simbad.idia.ac.za"]
VIZIER = ["vizier.cds.unistra.fr", "vizier.cfa.harvard.edu", "vizier.nao.ac.jp", "vizier.idia.ac.za",
          "vizier.iucaa.ernet.in", "vizier.china-vo.org"]
HIPS2FITS = ["https://alasky.cds.unistra.fr/hips-image-services/hips2fits",
             "https://alaskybis.cds.unistra.fr/hips-image-services/hips2fits"]
NAMES = {"cds.unistra.fr": "Strasbourg", "harvard.edu": "Harvard (USA)", "idia.ac.za": "IDIA (South Africa)",
         "nao.ac.jp": "NAOJ (Japan)", "iucaa": "IUCAA (India)", "china-vo": "China-VO", "alaskybis": "Strasbourg 2"}
PROBE_S = 6
KEEP_S = 600

STATE = dict(simbad=SIMBAD[0], vizier=VIZIER[0], hips2fits=HIPS2FITS[0], when=0.0, checked=False)
_lock = threading.Lock()
_FILE = None
_busy = False


def place(host):
    for k, v in NAMES.items():
        if k in host:
            return v
    return host


def _probe_url(kind, host):
    if kind == "simbad":
        return f"https://{host}/simbad/sim-tap/availability"
    if kind == "vizier":
        return f"https://{host}/viz-bin/votable?-source=II/328/allwise&-c=83.82-5.39&-c.rs=5&-out.max=1"   # a real query, not the front page
    return host.rsplit("/hips-image-services", 1)[0] + "/hips-image-services/hips2fits"


def _answers(kind, host, get=None):
    import requests
    try:
        r = (get or requests.get)(_probe_url(kind, host), timeout=PROBE_S)
        return getattr(r, "status_code", 0) == 200   # a Cloudflare challenge page (403) or a 5xx is not an answer
    except Exception:
        return False


def choose(get=None, progress=None):
    """Ask every site at once; keep the first in each list that answers. Returns STATE."""
    global _busy
    with ThreadPoolExecutor(max_workers=10) as pool:
        jobs = {(k, h): pool.submit(_answers, k, h, get)
                for k, hosts in (("simbad", SIMBAD), ("vizier", VIZIER), ("hips2fits", HIPS2FITS)) for h in hosts}
        ok = {key: f.result() for key, f in jobs.items()}
    with _lock:
        for kind, hosts in (("simbad", SIMBAD), ("vizier", VIZIER), ("hips2fits", HIPS2FITS)):
            alive = [h for h in hosts if ok[(kind, h)]]
            STATE[kind] = alive[0] if alive else hosts[0]
            STATE[kind + "_alive"] = alive
            STATE[kind + "_down"] = not alive
        STATE["when"], STATE["checked"] = time.time(), True
        _apply()
        _save()
        _busy = False
    if progress:
        progress(summary())
    return STATE


def _apply():
    """Point astroquery at the chosen sites (the shared SIMBAD object, new SIMBAD/VizieR objects, hips2fits)."""
    try:
        from astroquery import simbad as sm
        sm.conf.server = STATE["simbad"]
        try:
            sm.Simbad.server = STATE["simbad"]
        except Exception:
            pass
    except Exception:
        pass
    try:
        from astroquery import vizier as vz
        vz.conf.server = STATE["vizier"]
        try:
            vz.Vizier.VIZIER_SERVER = STATE["vizier"]
        except Exception:
            pass
    except Exception:
        pass
    try:
        from astroquery.hips2fits import hips2fits
        hips2fits.server = STATE["hips2fits"]
    except Exception:
        pass


def other_cutouts():
    """Session 48: point the survey cutouts at the other Strasbourg machine (used for a second try)."""
    STATE["hips2fits"] = next((h for h in HIPS2FITS if h != STATE["hips2fits"]), HIPS2FITS[0])
    _apply()


def _save():
    if _FILE is None:
        return
    try:
        tmp = Path(str(_FILE) + ".part")
        tmp.write_text(json.dumps(STATE))
        tmp.replace(_FILE)
    except Exception:
        pass


def _refresh_soon():
    """Check again in the background when the last check is older than 10 minutes."""
    global _busy
    if _busy or time.time() - STATE["when"] < KEEP_S:
        return
    _busy = True
    threading.Thread(target=lambda: _safe_choose(), daemon=True).start()


def _safe_choose():
    global _busy
    try:
        choose()
    except Exception:
        _busy = False


def install(base=None, wait=False):
    """Hook astroquery so every new SIMBAD or VizieR object uses the chosen site, load the last choice
    (results/mirrors.json), and check again now (wait=True) or in the background."""
    global _FILE
    if base is not None:
        _FILE = Path(base) / "results" / "mirrors.json"
        try:
            STATE.update(json.loads(_FILE.read_text()))
        except Exception:
            pass
    try:
        from astroquery.simbad.core import SimbadClass
        from astroquery.vizier.core import VizierClass
        if not getattr(SimbadClass, "_aletheia_mirrors", False):
            s_init, v_init = SimbadClass.__init__, VizierClass.__init__

            def simbad_init(self, *a, **k):
                s_init(self, *a, **k)
                _refresh_soon()
                if k.get("simbad_server") is None:
                    try:
                        self.server = STATE["simbad"]
                    except Exception:
                        pass

            def vizier_init(self, *a, **k):
                v_init(self, *a, **k)
                _refresh_soon()
                if "vizier_server" not in k:
                    self.VIZIER_SERVER = STATE["vizier"]

            ask = VizierClass.query_region

            def query_region(self, *a, **k):
                """Session 48: a VizieR site that fails one request (404, time-out) is followed by the next that answers."""
                try:
                    return ask(self, *a, **k)
                except Exception:
                    for host in [h for h in STATE.get("vizier_alive") or [] if h != self.VIZIER_SERVER][:2]:
                        try:
                            self.VIZIER_SERVER = host
                            return ask(self, *a, **k)
                        except Exception:
                            continue
                    raise

            SimbadClass.__init__, VizierClass.__init__ = simbad_init, vizier_init
            VizierClass.query_region = query_region
            SimbadClass._aletheia_mirrors = True
    except Exception:
        pass
    _apply()
    if wait:
        choose()
    else:
        _refresh_soon()
    return STATE


def summary():
    parts = []
    for kind, label in (("simbad", "SIMBAD"), ("vizier", "VizieR"), ("hips2fits", "survey cutouts")):
        host = STATE[kind]
        if STATE.get(kind + "_down"):
            parts.append(f"{label}: no site answered")
        elif "cds.unistra.fr" in host and "alaskybis" not in host:
            parts.append(f"{label}: Strasbourg (main)")
        else:
            parts.append(f"{label}: mirror {place(host)}")
    return "; ".join(parts)


def light():
    """(colour, label) for the header: green = main sites, amber = using a mirror, red = nothing answers."""
    if not STATE.get("checked"):
        return "#5A6066", "CDS"
    if any(STATE.get(k + "_down") for k in ("simbad", "vizier")):
        return "#E5484D", "CDS DOWN"
    if "cds.unistra.fr" not in STATE["simbad"] or "cds.unistra.fr" not in STATE["vizier"]:
        return "#EC8442", "CDS MIRROR"
    return "#8CC084", "CDS"
