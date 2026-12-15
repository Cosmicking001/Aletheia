"""
aletheia_astrobin: a slow nightly sweep of AstroBin for narrowband images (Session 36)

Private research use, at the pace agreed with AstroBin by the user: a few dozen pages a night, never more than
HARD_MAX in a day, one request every DELAY_S seconds, a clear name in every request, and it stops at once if the
site says "slow down" or "no". It reads public image pages only.

What it keeps:
- for every image: its link, title, photographer, filters, position if shown, and whether the photographer
  allows downloads;
- the picture itself ONLY when the photographer allows downloads. Otherwise only the link is listed, for you to
  look at and ask the photographer;
- each downloaded image goes into Aletheia/uploads (named astrobin_...) with its credit already filled in (image_credits.json).

Before it runs, Aletheia/config/astrobin_permission.txt must say who at AstroBin agreed and when.

The page formats are read with patterns kept in config/astrobin.json, so they can be adjusted without new code
after "test connection" (probe) has saved sample pages.
"""
import datetime as dt
import json
import re
import time
from pathlib import Path
from urllib.parse import quote_plus

AGENT = "Aletheia research tool (slow requests, as agreed with AstroBin)"
DAILY_DEFAULT = 40
HARD_MAX = 100          # never more pages than this in one day, whatever the settings say
DELAY_S = 15.0          # seconds between requests
NARROWBAND = {          # words that mark an image as narrowband in its title, filters or description
    "Ha": [r"\bH[- ]?a(lpha)?\b", r"H[- ]?α", r"\bHα\b"],
    "OIII": [r"\bO[- ]?III\b", r"\bO3\b", r"\[O ?III\]"],
    "SII": [r"\bS[- ]?II\b", r"\bS2\b"],
    "HOO": [r"\bHOO\b", r"\bHaO3\b", r"\bHa-?OIII\b", r"\bHOO\b"],
    "SHO": [r"\bSHO\b", r"\bHSO\b"],
    "HaLRGB": [r"\bHa-?L?RGB\b", r"\bL?RGB-?Ha\b"],
}
DEFAULTS = {
    # search pages: {q} is the search text. The probe saves what these return so they can be corrected.
    "search_urls": ["https://www.astrobin.com/search/?q={q}&d=i&t=all"],
    "search_terms": ["{constellation} Ha", "{constellation} OIII", "{constellation} HOO", "{constellation} SHO",
                     "{constellation} HaLRGB", "{constellation} narrowband"],
    "image_page": "https://app.astrobin.com/i/{hash}",
    # patterns that find image ids in a search page
    "id_patterns": [r"app\.astrobin\.com/i/([a-z0-9]{6})\b", r'href="/i/([a-z0-9]{6})"', r'href="/([a-z0-9]{6})/"',
                    r"astrobin\.com/([a-z0-9]{6})/"],
    # what on an image page says downloads are allowed
    "download_yes": [r"\bDownload\b[^<]{0,40}(original|full|HD|resolution)", r'"downloadLimitation"\s*:\s*"EVERYBODY"',
                     r'"download_limitation"\s*:\s*0'],
    "download_url": [r'"(https://cdn\.astrobin\.com/[^"]+?\.(?:jpg|jpeg|png|tif|tiff))"'],
    "hour": 1,                       # nightly sweep start, local time
    "min_hours": 7.0,                # deep images only: total integration at least this many hours
    "max_bortle": 5,                 # skip images that state a sky brighter than this (unknown sky is kept)
    "areas": [],                     # constellations swept in turn, e.g. ["Cassiopeia", "Cepheus"]
}
NOT_IDS = {"search", "forum", "images", "groups", "explor", "api", "users"}


# ----------------------------------------------------------------- settings and bookkeeping
def _dir(base):
    d = Path(base) / "results" / "astrobin"
    d.mkdir(parents=True, exist_ok=True)
    return d


def settings(base):
    cfg = dict(DEFAULTS)
    p = Path(base) / "config" / "astrobin.json"
    try:
        cfg.update(json.loads(p.read_text(encoding="utf-8")))
    except Exception:
        pass
    cfg["daily"] = max(1, min(int(cfg.get("daily", DAILY_DEFAULT)), HARD_MAX))
    return cfg


def permission(base):
    """The note of who at AstroBin agreed and when. Empty means the sweep does not run."""
    p = Path(base) / "config" / "astrobin_permission.txt"
    try:
        return p.read_text(encoding="utf-8").strip()
    except Exception:
        return ""


def set_permission(base, text):
    p = Path(base) / "config" / "astrobin_permission.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text((text or "").strip() + "\n", encoding="utf-8")


def state(base):
    try:
        return json.loads((_dir(base) / "state.json").read_text(encoding="utf-8"))
    except Exception:
        return {"day": "", "used": 0, "seen": {}, "queue": [], "stopped": ""}


def save_state(base, st):
    p = _dir(base) / "state.json"
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(st, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


class Budget:
    """Counts every request against today's allowance and keeps the pace."""

    def __init__(self, base, cfg, get=None):
        self.base, self.cfg, self.st = base, cfg, state(base)
        today = dt.date.today().isoformat()
        if self.st.get("day") != today:
            self.st.update(day=today, used=0, stopped="")
        self.last = 0.0
        if get is None:
            import requests
            s = requests.Session()
            s.headers["User-Agent"] = AGENT
            get = lambda url: s.get(url, timeout=60)
        self._get = get

    def left(self):
        return self.cfg["daily"] - self.st["used"] if not self.st.get("stopped") else 0

    def get(self, url):
        if self.left() <= 0:
            raise StopIteration("today's allowance is used")
        wait = DELAY_S - (time.time() - self.last)
        if wait > 0:
            time.sleep(wait)
        self.last = time.time()
        self.st["used"] += 1
        r = self._get(url)
        code = getattr(r, "status_code", 200)
        if code in (403, 429, 503):   # the site says no or slow down: stop for today
            self.st["stopped"] = f"AstroBin answered {code} at {dt.datetime.now():%H:%M}; stopped for today"
            save_state(self.base, self.st)
            raise StopIteration(self.st["stopped"])
        if code >= 400:
            raise RuntimeError(f"HTTP {code}")
        return r


# ----------------------------------------------------------------- reading pages
def find_ids(html, cfg):
    out = []
    for pat in cfg["id_patterns"]:
        for h in re.findall(pat, html):
            if h not in out and h not in NOT_IDS and not h.isdigit():
                out.append(h)
    return out


def _meta(html, prop):
    m = re.search(rf'<meta[^>]+(?:property|name)="{re.escape(prop)}"[^>]+content="([^"]*)"', html) or \
        re.search(rf'<meta[^>]+content="([^"]*)"[^>]+(?:property|name)="{re.escape(prop)}"', html)
    return _unescape(m.group(1)) if m else ""


def _unescape(t):
    import html as _h
    return _h.unescape(t or "").strip()


def _text(html):
    t = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.S | re.I)
    return _unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t)))


def narrowband_tags(text):
    return [k for k, pats in NARROWBAND.items() if any(re.search(p, text, re.I) for p in pats)]


def read_image_page(html, url, cfg):
    """What an image page tells us. Everything not found stays empty (we never guess)."""
    text = _text(html)
    title = _meta(html, "og:title") or (re.search(r"<title>([^<]*)</title>", html, re.I) or [None, ""])[1]
    who = ""
    m = re.search(r'"(?:userDisplayName|user_display_name|photographer)"\s*:\s*"([^"]+)"', html) or \
        re.search(r"\bby ([A-Z][^|<\n]{1,60}?)\s*(?:\||-|<|$)", _unescape(title or ""))
    if m:
        who = _unescape(m.group(1))
    ra = re.search(r"RA[^0-9]{0,12}(\d{1,2}h\s?\d{1,2}m\s?\d{1,2}(?:[.,]\d+)?s?(?:\.\d+)?)", text)
    dec = re.search(r"DEC?[^0-9+\-−]{0,12}([+\-−]?\d{1,2}°\s?\d{1,2}′\s?\d{1,2}(?:[.,]\d+)?″?(?:\.\d+)?)", text, re.I)
    allowed = any(re.search(p, html, re.I) for p in cfg["download_yes"])
    dl = ""
    if allowed:
        for p in cfg["download_url"]:
            m = re.search(p, html)
            if m:
                dl = m.group(1)
                break
    hours = 0.0
    for m in re.finditer(r"(?:Integration|Totals?|Total exposure|Total integration)[^0-9]{0,25}(\d+(?:[.,]\d+)?)\s*h"
                         r"(?:\s*(\d+)\s*(?:m|′|'|min))?", text, re.I):
        hours = max(hours, float(m.group(1).replace(",", ".")) + (int(m.group(2)) / 60.0 if m.group(2) else 0.0))
    bortle = re.search(r"Bortle[^0-9]{0,12}(\d)", text, re.I)
    return dict(url=url, title=_unescape(title)[:200], photographer=who, hours=round(hours, 2),
                bortle=int(bortle.group(1)) if bortle else None,
                tags=narrowband_tags(f"{title} {text[:6000]}"),
                ra=ra.group(1) if ra else "", dec=dec.group(1) if dec else "",
                download_allowed=bool(allowed and dl), download_url=dl,
                image=_meta(html, "og:image"))


# ----------------------------------------------------------------- the two actions
def probe(base, constellation="Cassiopeia", get=None, out_dir=None):
    """Test connection: one search page and one image page, saved raw so the reader can be checked.
    Uses 2 requests of today's allowance."""
    if not permission(base):
        return "Not run: fill in who at AstroBin agreed, and when (Options > AstroBin sweep)."
    cfg = settings(base)
    b = Budget(base, cfg, get)
    out = Path(out_dir) if out_dir else _dir(base)
    out.mkdir(parents=True, exist_ok=True)
    notes = []
    try:
        url = cfg["search_urls"][0].format(q=quote_plus(f"{constellation} Ha OIII"))
        r = b.get(url)
        (out / "probe_search.html").write_text(r.text, encoding="utf-8")
        ids = find_ids(r.text, cfg)
        notes.append(f"search page: {len(r.text) // 1024} KB, {len(ids)} image ids found")
        if ids:
            iurl = cfg["image_page"].format(hash=ids[0])
            r2 = b.get(iurl)
            (out / "probe_image.html").write_text(r2.text, encoding="utf-8")
            info = read_image_page(r2.text, iurl, cfg)
            notes.append(f"image page {ids[0]}: title '{info['title'][:60]}', photographer "
                         f"'{info['photographer'] or 'not found'}', tags {', '.join(info['tags']) or 'none'}, "
                         f"downloads {'allowed' if info['download_allowed'] else 'not allowed or not found'}")
    except StopIteration as e:
        notes.append(str(e))
    except Exception as e:
        notes.append(f"failed: {type(e).__name__}: {e}")
    save_state(base, b.st)
    return ". ".join(notes) + f". Saved in {out}."


def parse_area(text):
    """Session 38: one search area, either a constellation ("Cassiopeia") or a position with a search size
    ("01 16 44 +60 00 52 1deg", "19.18 +60.01 1", "M31 2"). Size in degrees, or with ' for arcminutes;
    1 degree when left out. Returns dict(kind, label, constellation, coord, radius_deg)."""
    from astropy.coordinates import SkyCoord, get_constellation
    t = (text or "").strip()
    if not t:
        raise ValueError("empty area")
    names = _constellations()
    if t.lower() in names:
        n = names[t.lower()]
        return dict(kind="constellation", label=n, constellation=n, coord=None, radius_deg=None)
    radius = 1.0
    m = re.search(r"[\s,;]+(\d+(?:\.\d+)?)\s*(deg|°|d|arcmin|'|′|m)?\s*$", t, re.I)
    body = t
    if m:
        try_body = t[: m.start()].strip()
        unit = (m.group(2) or "deg").lower()
        val = float(m.group(1))
        # only a size if what is left is still a full position (two numbers at least, or a name)
        if len(re.findall(r"[\d.]+", try_body)) >= 2 or (try_body and not re.search(r"\d", try_body[:1])):
            body = try_body
            radius = val / 60.0 if unit in ("arcmin", "'", "′", "m") else val
    import aletheia_coords as ac
    try:
        c = ac.parse_position(body)
    except Exception:
        c = SkyCoord.from_name(body)            # an object name, e.g. M31 (online)
    radius = max(0.05, min(radius, 10.0))
    con = get_constellation(c)
    return dict(kind="position", label=f"{c.to_string('hmsdms', precision=0)} within {radius:g} deg ({con})",
                constellation=con, coord=c, radius_deg=radius)


def _constellations():
    from astropy.coordinates import get_constellation  # noqa: F401 (keeps astropy's table loaded)
    import astropy.coordinates as acs
    import os
    path = os.path.join(os.path.dirname(acs.__file__), "data", "constellation_names.dat")
    out = {}
    try:
        for line in open(path, encoding="utf-8"):
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                out[parts[1].lower()] = parts[1]
                out[parts[0].lower()] = parts[1]
    except Exception:
        pass
    return out


def sweep(base, constellation, progress=print, get=None, download=None, check=None):
    """One night's sweep: search pages for narrowband images of the constellation, then image pages, until the
    day's allowance is used. Returns a short summary. Downloads only images whose photographer allows it."""
    if not permission(base):
        return "Not run: fill in who at AstroBin agreed, and when (Options > AstroBin sweep)."
    try:
        area = parse_area(constellation)
    except Exception as exc:
        return f"Area not understood: {constellation} ({type(exc).__name__}). Use a constellation, or RA Dec size."
    label, constellation = area["label"], area["constellation"]
    cfg = settings(base)
    b = Budget(base, cfg, get)
    seen = b.st.setdefault("seen", {})
    found, new = [], []
    try:
        for term in cfg["search_terms"]:
            if b.left() <= max(5, cfg["daily"] // 3):   # keep most of the allowance for image pages
                break
            q = term.format(constellation=constellation)
            r = b.get(cfg["search_urls"][0].format(q=quote_plus(q)))
            ids = [h for h in find_ids(r.text, cfg) if h not in seen and h not in found]
            found += ids
            progress(f"AstroBin: '{q}' gave {len(ids)} new images ({b.left()} requests left today)")
        for h in found:
            if b.left() <= 0:
                break
            url = cfg["image_page"].format(hash=h)
            info = read_image_page(b.get(url).text, url, cfg)
            info.update(id=h, constellation=constellation, area=label, checked=dt.date.today().isoformat(),
                        status="link only")
            if area["kind"] == "position" and info["tags"]:   # keep only images that reach the chosen area
                try:
                    import aletheia_coords as ac
                    pc = ac.parse_position(f"{info['ra']} {info['dec']}".replace("′", "'").replace("″", '"'))
                    info["sep_deg"] = round(float(pc.separation(area["coord"]).deg), 2)
                    if info["sep_deg"] > area["radius_deg"] + float(cfg.get("image_halfwidth_deg", 0.6)):
                        info["status"] = f"outside the area ({info['sep_deg']:.1f} deg from its centre)"
                        info["tags_seen"], info["tags"] = info["tags"], []
                except Exception:
                    info["status"] = "position not on the page, kept"
            if info["tags"] and info["hours"] < float(cfg.get("min_hours", 0)):   # deep images only
                info["status"] = (f"skipped: {info['hours']:.1f} h integration (under {cfg['min_hours']:g} h)"
                                  if info["hours"] else "skipped: integration time not stated")
                info["tags_seen"], info["tags"] = info["tags"], []
            elif info["tags"] and info["bortle"] and info["bortle"] > int(cfg.get("max_bortle", 9)):
                info["status"] = f"skipped: Bortle {info['bortle']} sky"
                info["tags_seen"], info["tags"] = info["tags"], []
            if info["tags"] and info["download_allowed"] and download is not None:
                try:
                    if b.left() <= 0:
                        raise StopIteration("today's allowance is used")
                    b.st["used"] += 1          # the download counts as a request too
                    info["file"] = download(info)
                    info["status"] = "downloaded"
                except Exception as e:
                    info["status"] = f"download failed ({type(e).__name__})"
            elif info["tags"] and not info["download_allowed"]:
                info["status"] = "link only: downloads switched off, ask the photographer"
                if info.get("ra") and info.get("dec"):   # what is already known in its field, from the position only
                    try:
                        known = field_known(info["ra"], info["dec"])
                        info["field_known"] = len([k for k in known if k["source"]])
                        info["status"] = f"link only, {info['field_known']} catalogued objects in the field"
                        d = Path(base) / "results" / "sweep" / dt.date.today().isoformat()
                        d.mkdir(parents=True, exist_ok=True)
                        with (d / "fields_to_look_at.txt").open("a", encoding="utf-8") as fh:
                            fh.write("\n".join(field_note_lines(info, known)) + "\n\n")
                    except Exception:
                        pass
            elif not info["tags"] and not info.get("tags_seen"):
                info["status"] = "not narrowband, skipped"
            seen[h] = info["status"]
            if info["tags"]:
                if info.get("file") and check is not None:
                    try:
                        rec = check(info)
                        info["flagged"] = len(rec.get("flagged") or [])
                        info["status"] += f", checked: {info['flagged']} flagged" if rec.get("status") == "checked" \
                            else f", {rec.get('status')}"
                    except Exception as e:
                        info["status"] += f", check failed ({type(e).__name__})"
                b.st.setdefault("queue", []).append({k: v for k, v in info.items() if k != "file"})
                new.append(info)
            progress(f"AstroBin: {h} {info['title'][:50]} [{', '.join(info['tags']) or '-'}] {info['status']}")
    except StopIteration as e:
        progress(f"AstroBin: {e}")
    save_state(base, b.st)
    dl = sum(1 for i in new if i["status"] == "downloaded")
    return (f"{label}: {len(new)} narrowband images found today, {dl} downloaded (allowed by their "
            f"photographers), {len(new) - dl} listed as links. {b.st['used']} of {cfg['daily']} requests used.")


def downloader(base, budget_get=None):
    """Saves an allowed image into uploads/astrobin and fills in its credit."""
    import aletheia_credits as cr

    def run(info):
        import requests
        folder = Path(base) / "uploads"   # the image list shows this folder
        folder.mkdir(parents=True, exist_ok=True)
        ext = Path(info["download_url"].split("?")[0]).suffix or ".jpg"
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", info["title"])[:50].strip("_") or info["id"]
        dest = folder / f"astrobin_{info['id']}_{safe}{ext}"
        time.sleep(DELAY_S)
        r = (budget_get or (lambda u: requests.get(u, timeout=120, headers={"User-Agent": AGENT})))(
            info["download_url"])
        dest.write_bytes(r.content)
        cr.put(base, dest.name, photographer=info["photographer"], link=info["url"],
               permission="Download allowed on AstroBin")
        return str(dest)
    return run


def queue_html(base, limit=60):
    """The list for the screen: newest first, with links (Session 39: hours added)."""
    import html as _h
    q = list(reversed(state(base).get("queue", [])))[:limit]
    if not q:
        return ("<div class='al-empty'>No AstroBin images yet. Click Send to Aletheia on an AstroBin page and "
                "paste here.</div>")
    rows = "".join(
        f"<tr><td><a href='{_h.escape(i.get('url', ''))}' target='_blank' rel='noopener'>"
        f"{_h.escape((i.get('title') or i.get('id', ''))[:48])}</a></td>"
        f"<td>{_h.escape(i.get('photographer') or '?')}</td><td>{', '.join(i.get('tags') or [])}</td>"
        f"<td>{(str(round(i['hours'], 1)) + ' h') if i.get('hours') else ''}</td>"
        f"<td>{_h.escape(i.get('status', ''))}</td></tr>" for i in q)
    return ("<table class='al-table ws-abq'><tr><th>Image</th><th>Photographer</th><th>Filters</th><th>Hours</th>"
            f"<th>Status</th></tr>{rows}</table>")


def ask_drafts(base, day=None):
    """Draft messages, one per photographer, for deep narrowband images whose downloads are off. You send them
    yourself on AstroBin. Written to results/sweep/<day>/ask_photographers.txt and returned."""
    st = state(base)
    day = day or dt.date.today().isoformat()
    by = {}
    for i in st.get("queue", []):
        if i.get("checked") == day and i["status"].startswith("link only"):
            by.setdefault(i.get("photographer") or "(photographer not found)", []).append(i)
    out = []
    for who, items in by.items():
        links = "\n".join(f"  - {i['title'][:70]} ({', '.join(i['tags'])}, {i.get('hours', 0):.0f} h): {i['url']}"
                          for i in items)
        out.append(f"To: {who}\n\nHello {who.split()[0] if who[0] != '(' else ''},\n\nYour deep narrowband "
                   f"image{'s' if len(items) > 1 else ''} below caught our eye while we search for new planetary "
                   f"nebula candidates:\n{links}\n\nWould you allow us to download "
                   f"{'them' if len(items) > 1 else 'it'} for this research only? Nothing is published or shared, "
                   "and if anything new turns up you will be credited as the photographer and included in the report "
                   "and any designation.\n\nThank you and clear skies.\n" + "-" * 60)
    if out:
        d = Path(base) / "results" / "sweep" / day
        d.mkdir(parents=True, exist_ok=True)
        (d / "ask_photographers.txt").write_text("\n\n".join(out), encoding="utf-8")
    return out


def field_known(ra_text, dec_text, radius_deg=0.6):
    """Session 37c: every catalogued nebula in an image's field, from its position on the page only (no pixels):
    your HASH copy, planetarynebulae.net, and SIMBAD nebulae (online, else the local sky library). So when you
    open the image, anything you see that is NOT on this list is worth a closer look."""
    import aletheia_coords as ac
    import aletheia_crossmatch as xm
    import aletheia_upload as up
    c = ac.parse_position(f"{ra_text} {dec_text}".replace("′", "'").replace("″", '"'))
    out = []
    for e in xm.EXTRA:
        sep = c.separation(e["coord"]).deg
        if sep <= radius_deg:
            out.append(dict(name=e["name"], kind=e.get("status") or "listed", source=e["source"], sep_arcmin=sep * 60,
                            pa=float(c.position_angle(e["coord"]).deg)))
    try:
        try:
            rows = up._simbad_field(c, radius_deg)
        except Exception:
            rows = up.library_field(c, radius_deg)
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        for n, t, ra, dec in rows:
            o = SkyCoord(ra * u.deg, dec * u.deg)
            out.append(dict(name=n, kind=up.FIELD_TYPES.get(t, t), source="SIMBAD",
                            sep_arcmin=c.separation(o).arcmin, pa=float(c.position_angle(o).deg)))
    except Exception:
        out.append(dict(name="(SIMBAD not reached)", kind="", source="", sep_arcmin=0, pa=0))
    out.sort(key=lambda o: o["sep_arcmin"])
    return out


def field_note_lines(info, known):
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    L = [f"{info['title'][:80]}", f"  {info['url']}  ({info.get('photographer') or '?'}, "
         f"{', '.join(info['tags'])}, {info.get('hours', 0):.0f} h)", f"  Centre RA {info['ra']} Dec {info['dec']}",
         "  Catalogued in this field (anything else you see is not catalogued here):"]
    for k in known[:40]:
        L.append(f"    {k['name']:28s} {k['kind'][:28]:28s} {k['sep_arcmin']:5.1f}' {dirs[int(((k['pa'] + 22.5) % 360) // 45)]}"
                 f" of centre  [{k['source']}]")
    if not known:
        L.append("    nothing catalogued")
    return L
