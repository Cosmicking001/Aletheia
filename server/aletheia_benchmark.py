"""
aletheia_benchmark: how often Aletheia is right, measured on objects whose nature is already known (Session 30)

A fixed test set is drawn once (seed 30) and saved, so every run and every later version is judged on the
same objects:
  - true planetary nebulae from SIMBAD (object type PN, with a catalogued size), in three size groups
  - look-alikes: Sharpless and WISE H II regions, Green supernova remnants, Magakian reflection nebulae,
    galaxies near the Galactic plane, symbiotic stars
Each object is analysed the way a user's smudge would be: the centre is moved by up to 30% of its radius
and its size is given with an error of about 25% (as a measurement from a picture would be).

What is measured (pass marks fixed here, before any run):
  1. Known-object check: is a known PN recognised as already known? (missing one means a duplicate
     submission)                                                      pass: at least 95% recognised
  2. Scorecard on true PNe (blind to catalogues of PNe by design):
       called PN candidate                                            pass: at least 30%
       called something else                                          pass: at most 15%
       called something else decisively                               pass: at most 5%
  3. Scorecard on look-alikes, as a user would see it:
       called PN candidate (leaning or decisive)                      pass: at most 15%
       called PN candidate decisively                                 pass: at most 5%
     and "blinded" (the object's own catalogue label removed, as for a look-alike nobody catalogued):
     reported, not graded.
  4. Calibration: for each verdict (decisive / leaning / undetermined), how many test objects were real
     PNe. Saved to config/benchmark.json and shown under every scorecard.

Results are written object by object to Aletheia/results/benchmark/results_<SET>.jsonl, so a run can be
stopped at any moment and continued later; run(...) works for at most `minutes` per call.
Nothing is sent anywhere except the usual catalogue and survey requests.
"""
import json
import math
import threading
import time
from pathlib import Path

import numpy as np

SET_ID = "30a"
SEED = 30
PN_STRATA = [("compact", 0.0, 0.5, 40), ("small", 0.5, 2.0, 60), ("extended", 2.0, 10.0, 50)]  # diameter, arcmin
IMPOSTERS = [
    dict(key="sh2", cls="H II region", label="Sharpless H II regions", src="vizier", cat="VII/20",
         dmin=0.5, dmax=10.0, n=20),
    dict(key="wise", cls="H II region", label="WISE H II regions (known class)", src="vizier", cat="J/ApJS/212/1",
         dmin=0.5, dmax=5.0, n=20),
    dict(key="snr", cls="SNR", label="Green supernova remnants", src="vizier", cat="VII/297",
         dmin=0.5, dmax=20.0, n=20),
    dict(key="refl", cls="Reflection nebula", label="Magakian reflection nebulae", src="vizier", cat="J/A+A/399/141",
         dmin=0.3, dmax=10.0, n=15, default_d=1.5),
    dict(key="gal", cls="Galaxy", label="galaxies within 15 deg of the Galactic plane", src="simbad_gal",
         dmin=0.3, dmax=5.0, n=15),
    dict(key="sym", cls="Symbiotic star", label="symbiotic stars (compact look-alikes)", src="simbad_sym",
         dmin=0.0, dmax=99.0, n=10, default_d=0.2),
]
PASS = dict(known_recall_min=0.95, pn_right_min=0.30, pn_wrong_max=0.15, pn_dwrong_max=0.05,
            imp_pn_max=0.15, imp_dpn_max=0.05)
SHIFT_MAX = 0.30          # centre moved by up to this fraction of the radius
SIZE_SIGMA = 0.25         # size error (log-normal), clipped to x0.6 .. x1.6
OBJECT_LIMIT_S = 300      # one object is given up after this long
MAX_TRIES = 2
H_ALPHA_KEYS = ("iphas_ha", "iphas_r", "vphas_ha", "vphas_r", "shs_ha", "shs_sr")
# external galaxies whose own PNe are not what Aletheia is for (centre RA, Dec, radius in degrees)
EXCLUDE_ZONES = [(80.89, -69.76, 9.0), (13.19, -72.83, 4.0), (10.68, 41.27, 2.0), (23.46, 30.66, 1.0),
                 (283.76, -30.48, 5.0), (39.99, -34.45, 1.0)]

_lock = threading.Lock()


# ----------------------------------------------------------------------------- the test set
def _sep_deg(ra1, de1, ra2, de2):
    r1, d1, r2, d2 = map(np.radians, (ra1, de1, ra2, de2))
    c = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def _gal_b(ra, dec):
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    return SkyCoord(np.atleast_1d(ra) * u.deg, np.atleast_1d(dec) * u.deg).galactic.b.deg


def _excluded(ra, dec):
    return any(_sep_deg(ra, dec, a, d) < r for a, d, r in EXCLUDE_ZONES)


def _simbad_tap(adql, maxrec=20000):
    from astroquery.simbad import Simbad
    try:
        t = Simbad.query_tap(adql, maxrec=maxrec)
    except TypeError:
        t = Simbad.query_tap(adql)
    cols = {c.lower(): c for c in t.colnames}
    out = []
    for row in t:
        def g(k):
            try:
                v = float(row[cols[k]])
                return v if v == v else None
            except (KeyError, TypeError, ValueError):
                return None
        out.append(dict(name=" ".join(str(row[cols["main_id"]]).split()), ra=g("ra"), dec=g("dec"),
                        d=g("galdim_majaxis")))
    return [o for o in out if o["ra"] is not None and o["dec"] is not None]


def source_pn():
    return _simbad_tap("SELECT main_id, ra, dec, galdim_majaxis FROM basic WHERE otype = 'PN' AND galdim_majaxis > 0")


def source_simbad_sym():
    return _simbad_tap("SELECT main_id, ra, dec FROM basic WHERE otype = 'Sy*'")


def source_simbad_gal(rng):
    """Galaxies with a size, in 14 circles of 6 degrees spread along the Galactic plane (|b| < 15)."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    out = []
    for l in np.linspace(0, 360, 14, endpoint=False) + rng.uniform(0, 25):
        c = SkyCoord(l=l * u.deg, b=rng.uniform(-10, 10) * u.deg, frame="galactic").icrs
        try:
            out += _simbad_tap(f"SELECT TOP 400 main_id, ra, dec, galdim_majaxis FROM basic WHERE otype = 'G' AND "
                               f"galdim_majaxis >= 0.3 AND galdim_majaxis <= 5 AND CONTAINS(POINT('ICRS', ra, dec), "
                               f"CIRCLE('ICRS', {c.ra.deg:.4f}, {c.dec.deg:.4f}, 6)) = 1")
        except Exception:
            continue
    if not out:
        return []
    b = _gal_b([o["ra"] for o in out], [o["dec"] for o in out])
    return [o for o, bb in zip(out, b) if abs(bb) < 15]


def source_vizier(spec):
    """Rows of a VizieR catalogue: name, position, diameter (arcmin). WISE: only the 'known' class."""
    import aletheia_crossmatch as xm
    import aletheia_cspn as cs
    import aletheia_imposters as im
    import aletheia_ranking as rk
    tl = rk._all_rows(spec["cat"])
    t = tl[list(tl.keys())[0]]
    cls_col = next((c for c in t.colnames if c.lower() in ("cat", "class")), None) if spec["key"] == "wise" else None
    out = []
    for row in t:
        if cls_col is not None and not str(row[cls_col]).strip().upper().startswith("K"):
            continue
        ra, de, r = cs._float(row["_RAJ2000"]), cs._float(row["_DEJ2000"]), im._radius_arcmin(row, t)
        if ra is None or de is None:
            continue
        out.append(dict(name=xm._name_of(row, t), ra=ra, dec=de, d=(2 * r if r else None)))
    return out


def default_sources():
    return dict(pn=source_pn, vizier=source_vizier, simbad_gal=source_simbad_gal, simbad_sym=source_simbad_sym)


def _perturb(rng, o, d):
    """A user's position and size: centre off by up to 30% of the radius, size off by about 25%."""
    rad_deg = d / 2 / 60.0
    ang, f = rng.uniform(0, 2 * math.pi), rng.uniform(0, SHIFT_MAX)
    dra = f * rad_deg * math.sin(ang) / max(1e-6, math.cos(math.radians(o["dec"])))
    ddec = f * rad_deg * math.cos(ang)
    size = d * float(np.clip(math.exp(rng.normal(0, SIZE_SIGMA)), 0.6, 1.6))
    return (o["ra"] + dra) % 360.0, float(np.clip(o["dec"] + ddec, -90, 90)), size


def draw_set(sources=None, progress=print):
    """The frozen test set (list of dicts) and notes. Same seed, same catalogues -> same objects."""
    sources = sources or default_sources()
    rng = np.random.default_rng(SEED)
    notes, objs = [], []
    pns = [p for p in sources["pn"]() if p.get("d") and not _excluded(p["ra"], p["dec"])]
    notes.append(f"SIMBAD PNe with a size, outside the Magellanic Clouds and nearby galaxies: {len(pns)}")
    pn_ra = np.array([p["ra"] for p in pns])
    pn_de = np.array([p["dec"] for p in pns])
    for name, lo, hi, n in PN_STRATA:
        pool = [p for p in pns if lo < p["d"] <= hi]
        pick = rng.choice(len(pool), min(n, len(pool)), replace=False) if pool else []
        for i in pick:
            p = pool[int(i)]
            ra, de, size = _perturb(rng, p, p["d"])
            objs.append(dict(group="PN", cls="PN candidate", stratum=name, name=p["name"], ra=p["ra"], dec=p["dec"],
                             d=p["d"], ra_t=ra, dec_t=de, size_t=size))
        notes.append(f"PNe {name} ({lo}' to {hi}' across): {len(pick)} of {len(pool)}")
    for spec in IMPOSTERS:
        progress(f"  drawing {spec['label']}...")
        try:
            rows = sources[spec["src"]](spec) if spec["src"] == "vizier" else (
                sources[spec["src"]](rng) if spec["src"] == "simbad_gal" else sources[spec["src"]]())
        except Exception as exc:
            notes.append(f"{spec['label']}: could not be read ({' '.join(str(exc).split())[:80]}); left out")
            continue
        pool, dirty = [], 0
        for o in rows:
            d = o.get("d") or spec.get("default_d")
            if d is None or not (spec["dmin"] <= d <= spec["dmax"]) or _excluded(o["ra"], o["dec"]):
                continue
            # a look-alike entry where a real PN sits is a catalogue mistake, not a look-alike
            if len(pn_ra) and _sep_deg(o["ra"], o["dec"], pn_ra, pn_de).min() * 60 < max(2.0, d / 2):
                dirty += 1
                continue
            pool.append(dict(o, d=d, assumed=o.get("d") is None))
        pick = rng.choice(len(pool), min(spec["n"], len(pool)), replace=False) if pool else []
        for i in pick:
            o = pool[int(i)]
            ra, de, size = _perturb(rng, o, o["d"])
            objs.append(dict(group="imposter", cls=spec["cls"], stratum=spec["key"], name=o["name"], ra=o["ra"],
                             dec=o["dec"], d=o["d"], ra_t=ra, dec_t=de, size_t=size, size_assumed=o["assumed"]))
        notes.append(f"{spec['label']}: {len(pick)} of {len(pool)} (left out {dirty} where a known PN sits)")
    for i, o in enumerate(objs):
        o["id"] = f"{SET_ID}-{i:03d}"
        o["half"] = "check" if rng.uniform() < 0.5 else "tune"   # for later rule changes: tune on one half only
    return objs, notes


def load_or_draw(folder, sources=None, progress=print):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / f"set_{SET_ID}.json"
    if f.exists():
        d = json.loads(f.read_text())
        return d["objects"], d["notes"]
    objs, notes = draw_set(sources, progress)
    tmp = f.with_suffix(".part")
    tmp.write_text(json.dumps(dict(set=SET_ID, seed=SEED, drawn=time.strftime("%Y-%m-%d %H:%M"),
                                   objects=objs, notes=notes), indent=1))
    tmp.replace(f)
    return objs, notes


# ----------------------------------------------------------------------------- one object
def blinded(result, cls):
    """The same evidence without the object's own catalogue label (as for a look-alike nobody catalogued)."""
    kind = {"Galaxy": "External galaxy"}.get(cls, cls)
    r = dict(result)
    imp = dict(result["imposters"])
    imp["flags"] = [f for f in imp.get("flags", [])
                    if not (f["kind"] == kind and f["relation"] in ("inside", "at position", "overlaps"))]
    r["imposters"] = imp
    return r


def _card_short(card):
    return dict(best=card["best"], status=card["status"], lead=card["lead"],
                lines=[f"{l['pts']:+d} {l['cls']} [{l['source']}]" for l in card["lines"]])


def analyse_one(o, ctx):
    """Everything for one test object, as a plain dict for the results file."""
    import aletheia_app as app
    import aletheia_crossmatch as xm
    import aletheia_panels as pn
    import aletheia_scorecard as sc
    t0 = time.time()
    r = app.analyse(f"{o['ra_t']} {o['dec_t']}", o["size_t"], [])
    t_cat = time.time() - t0
    fov = pn.field_of_view(o["size_t"])
    covered = pn.covering_ids(r["coord"], fov / 120.0)
    todo = [x for x in ctx["registry"] if x["key"] in H_ALPHA_KEYS and x.get("hips_id")
            and (covered is None or x["hips_id"] in covered)]
    panel = pn.fetch_panel_parallel(r["coord"], fov, todo, 400, None, 6) if todo else {}
    diffs = pn.difference_images(panel)
    card = sc.build_scorecard(r, panel, diffs, fov)
    rec = dict(id=o["id"], ok=True, seconds=round(time.time() - t0, 1), catalogue_seconds=round(t_cat, 1),
               known=r["known"].get("verdict", ""), galaxies=bool(r["known"].get("galaxies")),
               imposters_checked=not r["imposters"].get("not_checked"),
               halpha=sorted(k for k, p in panel.items() if p.get("status") == "ok"),
               card=_card_short(card))
    if o["group"] == "imposter":
        rec["card_blind"] = _card_short(sc.build_scorecard(blinded(r, o["cls"]), panel, diffs, fov))
    if ctx.get("library"):
        try:
            k = xm.check_known(r["coord"], o["size_t"], [], None, None, offline=True)
            rec["known_offline"] = k.get("verdict", "")
        except Exception as exc:
            rec["known_offline"] = "error: " + " ".join(str(exc).split())[:60]
    return rec


# ----------------------------------------------------------------------------- the run
def read_results(path):
    recs = {}
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue   # a line cut short by an interrupted write
            old = recs.get(d["id"])
            if old is None or not old.get("ok"):
                d["tries"] = (old or {}).get("tries", 0) + 1
                recs[d["id"]] = d
    return recs


def _append(path, rec):
    with _lock:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
            fh.flush()


def run(base, minutes=45, workers=3, sources=None, analyse=None, progress=print, ctx=None):
    """Works through the test set for at most `minutes`, a few objects at a time; every finished object is
    saved at once. Returns (summary, done, total). Call again to continue where it stopped."""
    folder = Path(base) / "results" / "benchmark"
    objs, notes = load_or_draw(folder, sources, progress)
    path = folder / f"results_{SET_ID}.jsonl"
    recs = read_results(path)
    todo = [o for o in objs if not recs.get(o["id"], {}).get("ok") and recs.get(o["id"], {}).get("tries", 0) < MAX_TRIES]
    progress(f"Benchmark set {SET_ID}: {len(objs)} objects; {len(objs) - len(todo)} already done or given up; "
             f"{len(todo)} to go (this run stops after {minutes} min; run again to continue)")
    if ctx is None:
        ctx = {}
        if analyse is None:
            import aletheia_panels as pn
            ctx["registry"] = pn.resolve_surveys()
            try:
                import aletheia_library as lib
                ctx["library"] = lib.has("known")
            except Exception:
                ctx["library"] = False
    fn = analyse or analyse_one
    t0, deadline = time.time(), time.time() + 60 * minutes
    live, done_now, last = {}, 0, 0.0

    def start(o):
        box = dict(o=o, t=time.time())

        def go():
            try:
                box["rec"] = fn(o, ctx)
            except BaseException as exc:   # noqa: BLE001 (recorded below)
                box["rec"] = dict(id=o["id"], ok=False, error=" ".join(str(exc).split())[:120] or type(exc).__name__)
        box["th"] = threading.Thread(target=go, daemon=True)
        box["th"].start()
        live[o["id"]] = box

    queue = list(todo)
    try:
        while queue or live:
            while queue and len(live) < workers and time.time() < deadline:
                start(queue.pop(0))
            if not live:
                break
            time.sleep(0.25)
            for oid, box in list(live.items()):
                if "rec" in box:
                    _append(path, box["rec"])
                    done_now += 1
                    del live[oid]
                elif time.time() - box["t"] > OBJECT_LIMIT_S:   # never wait for ever on one object
                    _append(path, dict(id=oid, ok=False, error=f"no answer within {OBJECT_LIMIT_S} s"))
                    done_now += 1
                    del live[oid]
            if time.time() - last > 30:
                last = time.time()
                progress(f"  {done_now} finished this run, {len(queue)} waiting, {len(live)} working, "
                         f"{(time.time() - t0) / 60:.1f} min")
            if time.time() >= deadline:
                queue = []   # time is up: finish the objects already started (each limited) and stop
    except KeyboardInterrupt:
        progress(f"Stopped. {done_now} objects finished in this run are saved; run again to continue.")
    recs = read_results(path)
    summary = summarise(objs, recs, notes)
    complete = sum(1 for o in objs if recs.get(o["id"], {}).get("ok") or recs.get(o["id"], {}).get("tries", 0) >= MAX_TRIES)
    summary["complete"] = complete == len(objs)
    write_outputs(base, summary)
    progress(f"Run ended after {(time.time() - t0) / 60:.1f} min: {complete} of {len(objs)} objects done"
             + ("" if summary["complete"] else "; run the benchmark again to continue"))
    return summary, complete, len(objs)


# ----------------------------------------------------------------------------- the numbers
def wilson(k, n, z=1.96):
    if not n:
        return (None, None)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def _rate(k, n):
    lo, hi = wilson(k, n)
    return dict(k=k, n=n, p=(k / n if n else None), lo=lo, hi=hi)


def bucket(card):
    if not card["best"]:
        return "undetermined"
    side = "PN candidate" if card["best"] == "PN candidate" else "other"
    return f"{card['status']} {side}"


BUCKETS = ["decisive PN candidate", "leaning PN candidate", "undetermined", "leaning other", "decisive other"]


def summarise(objs, recs, notes=()):
    """All benchmark numbers from the saved results."""
    s = dict(set=SET_ID, notes=list(notes), pass_marks=PASS, when=time.strftime("%Y-%m-%d %H:%M"))
    ok = [(o, recs[o["id"]]) for o in objs if recs.get(o["id"], {}).get("ok")]
    failed = [(o, recs[o["id"]]) for o in objs if o["id"] in recs and not recs[o["id"]].get("ok")]
    s["counts"] = dict(total=len(objs), finished=len(ok), failed=len(failed),
                       failed_examples=[f"{o['name']}: {r.get('error', '')}" for o, r in failed[:8]])
    # objects that turned out to lie inside another galaxy are outside Aletheia's purpose
    ok = [(o, r) for o, r in ok if not (o["group"] == "PN" and r.get("galaxies"))]
    pns = [(o, r) for o, r in ok if o["group"] == "PN"]
    imps = [(o, r) for o, r in ok if o["group"] == "imposter"]
    # 1. known-object check
    caught = [r["known"] in ("KNOWN PN", "KNOWN CANDIDATE") for o, r in pns]
    s["known"] = _rate(sum(caught), len(pns))
    s["known_missed"] = [f"{o['name']} ({o['d']:.2f}'): {r['known']}" for (o, r), c in zip(pns, caught) if not c][:20]
    s["known_not_checked"] = sum(r["known"].startswith("NOT CHECKED") for o, r in pns)
    off = [(r["known"], r["known_offline"]) for o, r in ok if "known_offline" in r and not r["known"].startswith("NOT")]
    s["offline_agree"] = _rate(sum(a == b for a, b in off), len(off))
    # 2. true PNe
    def pn_rates(rows):
        right = sum(r["card"]["best"] == "PN candidate" for o, r in rows)
        wrong = sum(r["card"]["best"] not in (None, "PN candidate") for o, r in rows)
        dwrong = sum(r["card"]["best"] not in (None, "PN candidate") and r["card"]["status"] == "decisive"
                     for o, r in rows)
        return dict(right=_rate(right, len(rows)), wrong=_rate(wrong, len(rows)), dwrong=_rate(dwrong, len(rows)))
    s["pn"] = pn_rates(pns)
    s["pn_by_size"] = {name: pn_rates([(o, r) for o, r in pns if o["stratum"] == name]) for name, *_ in PN_STRATA}
    s["pn_wrong_examples"] = [f"{o['name']} ({o['stratum']}): {r['card']['best']} ({r['card']['status']}); "
                              + "; ".join(r["card"]["lines"][:3])
                              for o, r in pns if r["card"]["best"] not in (None, "PN candidate")][:15]
    # 3. look-alikes
    def imp_rates(rows, key):
        pn_any = sum(r[key]["best"] == "PN candidate" for o, r in rows)
        pn_dec = sum(r[key]["best"] == "PN candidate" and r[key]["status"] == "decisive" for o, r in rows)
        right = sum(r[key]["best"] == o["cls"] for o, r in rows)
        return dict(pn=_rate(pn_any, len(rows)), dpn=_rate(pn_dec, len(rows)), right=_rate(right, len(rows)))
    s["imp"] = imp_rates(imps, "card")
    s["imp_blind"] = imp_rates([(o, r) for o, r in imps if "card_blind" in r], "card_blind")
    s["imp_by_kind"] = {spec["key"]: dict(label=spec["label"], **imp_rates([(o, r) for o, r in imps
                                                                           if o["stratum"] == spec["key"]], "card"),
                                          blind=imp_rates([(o, r) for o, r in imps if o["stratum"] == spec["key"]
                                                           and "card_blind" in r], "card_blind"))
                        for spec in IMPOSTERS}
    s["imp_pn_examples"] = [f"{o['name']} ({o['cls']}): {r['card']['status']}; " + "; ".join(r["card"]["lines"][:3])
                            for o, r in imps if r["card"]["best"] == "PN candidate"][:15]
    s["imp_known_pn"] = sum(r["known"] == "KNOWN PN" for o, r in imps)
    # 4. calibration: what each verdict meant on the test objects (look-alikes blinded, the harder case)
    cal = {}
    for b in BUCKETS:
        n_pn = sum(bucket(r["card"]) == b for o, r in pns)
        n_imp = sum(bucket(r.get("card_blind", r["card"])) == b for o, r in imps)
        cal[b] = dict(pn=n_pn, imp=n_imp, n=n_pn + n_imp, frac_pn=(n_pn / (n_pn + n_imp) if n_pn + n_imp else None))
    s["calibration"] = cal
    # which evidence carried the verdicts
    ev = {}
    for o, r in ok:
        for line in set(l.split(" [")[0] + " [" + l.split(" [")[-1] for l in r["card"]["lines"]):
            g = "PN" if o["group"] == "PN" else "look-alike"
            ev.setdefault(line, {"PN": 0, "look-alike": 0})[g] += 1
    s["evidence"] = dict(sorted(ev.items(), key=lambda kv: -sum(kv[1].values()))[:20])
    secs = [r["seconds"] for o, r in ok]
    s["seconds"] = dict(median=(float(np.median(secs)) if secs else None),
                        p90=(float(np.percentile(secs, 90)) if secs else None))
    # pass / fail against the marks fixed beforehand (only judged when there are enough objects)
    def judge(rate, mark, at_least):
        if not rate["n"] or rate["n"] < 20:
            return "too few"
        return "PASS" if (rate["p"] >= mark if at_least else rate["p"] <= mark) else "FAIL"
    s["verdicts"] = {
        "Known PNe recognised as known": judge(s["known"], PASS["known_recall_min"], True),
        "True PNe called PN candidate": judge(s["pn"]["right"], PASS["pn_right_min"], True),
        "True PNe called something else": judge(s["pn"]["wrong"], PASS["pn_wrong_max"], False),
        "True PNe called something else decisively": judge(s["pn"]["dwrong"], PASS["pn_dwrong_max"], False),
        "Look-alikes called PN candidate": judge(s["imp"]["pn"], PASS["imp_pn_max"], False),
        "Look-alikes called PN candidate decisively": judge(s["imp"]["dpn"], PASS["imp_dpn_max"], False),
    }
    return s


def _pct(r):
    if not r or r.get("p") is None:
        return "n/a"
    return f"{100 * r['p']:.0f}% ({r['k']} of {r['n']}; 95% range {100 * r['lo']:.0f} to {100 * r['hi']:.0f}%)"


def report_text(s):
    L = [f"# Aletheia benchmark, set {s['set']} ({s['when']})", ""]
    c = s["counts"]
    L += [f"Objects: {c['finished']} of {c['total']} finished, {c['failed']} failed or out of time"
          + ("" if s.get("complete") else " (benchmark NOT complete yet: run it again to continue)"), ""]
    L += ["## Result against the pass marks fixed before the run", ""]
    L += [f"- {k}: {v}" for k, v in s["verdicts"].items()] + [""]
    L += ["## 1. Known-object check (is a known PN recognised as already known?)", "",
          f"- Recognised: {_pct(s['known'])}; pass mark {100 * PASS['known_recall_min']:.0f}%",
          f"- Not checked because a service did not answer: {s['known_not_checked']}",
          f"- Local sky library gives the same verdict as the online check: {_pct(s['offline_agree'])}"]
    if s["known_missed"]:
        L += ["- Missed (these would have looked new):"] + [f"  - {m}" for m in s["known_missed"]]
    L += ["", "## 2. True PNe (the scorecard is blind to PN catalogues, as for a new object)", "",
          f"- Called PN candidate: {_pct(s['pn']['right'])}; pass mark at least {100 * PASS['pn_right_min']:.0f}%",
          f"- Called something else: {_pct(s['pn']['wrong'])}; pass mark at most {100 * PASS['pn_wrong_max']:.0f}%",
          f"- Called something else decisively: {_pct(s['pn']['dwrong'])}; pass mark at most "
          f"{100 * PASS['pn_dwrong_max']:.0f}%", "- By size:"]
    for name, lo, hi, _ in PN_STRATA:
        g = s["pn_by_size"][name]
        L.append(f"  - {name} ({lo}' to {hi}'): PN candidate {_pct(g['right'])}; something else {_pct(g['wrong'])}")
    if s["pn_wrong_examples"]:
        L += ["- Called something else:"] + [f"  - {m}" for m in s["pn_wrong_examples"]]
    L += ["", "## 3. Look-alikes", "",
          f"- Called PN candidate, as you would see it: {_pct(s['imp']['pn'])}; pass mark at most "
          f"{100 * PASS['imp_pn_max']:.0f}%",
          f"- Called PN candidate decisively: {_pct(s['imp']['dpn'])}; pass mark at most {100 * PASS['imp_dpn_max']:.0f}%",
          f"- Given their right class: {_pct(s['imp']['right'])}",
          f"- Blinded (own catalogue label removed, as for an uncatalogued look-alike): called PN candidate "
          f"{_pct(s['imp_blind']['pn'])}, decisively {_pct(s['imp_blind']['dpn'])} (reported, not graded)",
          f"- Look-alike entries that the known-object check called a KNOWN PN: {s['imp_known_pn']}", "- By kind:"]
    for k, g in s["imp_by_kind"].items():
        L.append(f"  - {g['label']}: right class {_pct(g['right'])}; called PN candidate {_pct(g['pn'])}; "
                 f"blinded {_pct(g['blind']['pn'])}")
    if s["imp_pn_examples"]:
        L += ["- Look-alikes called PN candidate:"] + [f"  - {m}" for m in s["imp_pn_examples"]]
    L += ["", "## 4. What each verdict meant on the test objects (look-alikes blinded)", "",
          "| Verdict | True PNe | Look-alikes | Share that were PNe |", "|---|---|---|---|"]
    for b, v in s["calibration"].items():
        L.append(f"| {b} | {v['pn']} | {v['imp']} | " + (f"{100 * v['frac_pn']:.0f}%" if v["frac_pn"] is not None
                                                          else "n/a") + " |")
    L += ["", "The share depends on the mix of the test set (more PNe than look-alikes); it is not the chance that a "
          "new smudge is a PN.", "", "## Evidence that fired (objects)", ""]
    L += [f"- {k}: true PNe {v['PN']}, look-alikes {v['look-alike']}" for k, v in s["evidence"].items()]
    sec = s["seconds"]
    if sec["median"] is not None:
        L += ["", f"Time per object: median {sec['median']:.0f} s, 90% within {sec['p90']:.0f} s"]
    L += ["", "## How the set was drawn", ""] + [f"- {n}" for n in s["notes"]]
    L += ["", "## Limits", "",
          "- The true PNe are catalogued, mostly well-studied objects; new discoveries are usually fainter, so "
          "the PN rates here are probably better than on real new candidates.",
          "- Look-alike sizes come from their catalogues (reflection nebulae without a size and symbiotic stars "
          "use an assumed size).",
          "- Survey images are those online for each position; an object outside IPHAS, VPHAS+ and SHS has no "
          "H-alpha test."]
    L += ["", "All verdicts are candidate assessments; a benchmark on catalogued objects measures the method, "
          "not any single new object."]
    return "\n".join(L)


def screen_summary(s):
    """The short version kept in config/benchmark.json for the scorecard on screen."""
    return dict(set=s["set"], when=s["when"], complete=bool(s.get("complete")), n_pn=s["pn"]["right"]["n"],
                n_imp=s["imp"]["pn"]["n"], known=s["known"], pn_right=s["pn"]["right"], imp_pn=s["imp"]["pn"],
                calibration=s["calibration"], verdicts=s["verdicts"])


def write_outputs(base, s):
    base = Path(base)
    folder = base / "results" / "benchmark"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"report_{SET_ID}.md").write_text(report_text(s), encoding="utf-8")
    (folder / f"summary_{SET_ID}.json").write_text(json.dumps(s, indent=1, default=str))
    (base / "config").mkdir(parents=True, exist_ok=True)
    (base / "config" / "benchmark.json").write_text(json.dumps(screen_summary(s), indent=1, default=str))
    try:
        figure_png(s, folder / f"benchmark_{SET_ID}.png")
    except Exception:
        pass


def figure_png(s, path):
    """One picture: the verdicts on true PNe and on look-alikes, side by side."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = ["#E8A33D", "#B07A2A", "#5F656B", "#7C8FA0", "#A9BCCB"]
    fig, ax = plt.subplots(figsize=(8, 2.8), dpi=130)
    fig.patch.set_facecolor("#0F1113")
    ax.set_facecolor("#0F1113")
    rows = [("True PNe", [s["calibration"][b]["pn"] for b in BUCKETS]),
            ("Look-alikes (blinded)", [s["calibration"][b]["imp"] for b in BUCKETS])]
    for y, (lab, vals) in enumerate(rows):
        tot, left = max(1, sum(vals)), 0.0
        for v, c, b in zip(vals, cols, BUCKETS):
            w = v / tot
            ax.barh(y, w, left=left, color=c, edgecolor="#0F1113", height=0.6, label=b if y == 0 else None)
            if w > 0.06:
                ax.text(left + w / 2, y, f"{100 * w:.0f}%", ha="center", va="center", color="#0A0B0C", fontsize=8)
            left += w
    ax.set_yticks([0, 1])
    ax.set_yticklabels([r[0] for r in rows], color="#E6E2D8")
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.legend(ncol=3, fontsize=7, frameon=False, labelcolor="#A3A8AE", loc="upper center", bbox_to_anchor=(0.5, -0.05))
    ax.set_title(f"Aletheia benchmark {s['set']}: scorecard verdicts", color="#E6E2D8", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


# ----------------------------------------------------------------------------- the Colab cell
def colab(base=None, minutes=45, workers=3):
    """Run after the main Aletheia cell: one batch of the benchmark (at most `minutes`), then the report on
    screen. Run it again until it says the benchmark is complete."""
    import aletheia_scorecard as sc
    if base is None:
        d = Path("/content/drive/MyDrive/Aletheia")
        base = d if d.exists() else Path.cwd() / "Aletheia"
    print("ALETHEIA SESSION 30: benchmark on known PNe and look-alikes")
    print("=" * 60)
    print("Progress every 30 s. You can stop it at any time (Runtime > Interrupt execution):")
    print("every finished object is already saved, and the next run continues from there.\n")
    s, done, total = run(base, minutes=minutes, workers=workers)
    sc.load_benchmark(base)   # the scorecard on screen now shows the measured numbers
    text = report_text(s)
    try:
        from IPython.display import Image, Markdown, display
        display(Markdown(text))
        png = Path(base) / "results" / "benchmark" / f"benchmark_{SET_ID}.png"
        if png.exists():
            display(Image(filename=str(png)))
    except Exception:
        pass
    print("\n" + "*" * 60)
    print(text)
    print("*" * 60)
    print("DONE. Copy everything between the two lines of stars and paste it to Claude."
          if s.get("complete") else
          f"{done} of {total} done. Run this cell again to continue (it picks up where it stopped).")
    return s
