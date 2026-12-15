"""
aletheia_abclip: AstroBin images you look at yourself, checked automatically (Session 39)

AstroBin protects its search and pages against automated tools, so Aletheia never fetches anything from
AstroBin itself. Instead:

1. "Send to Aletheia" bookmark: while YOU browse AstroBin, one click on an image page copies what the page
   shows (title, photographer, position, field size, filters, total integration, Bortle, download button) to
   the clipboard; on a search page it copies the image links. You paste it into Aletheia (Options > AstroBin).
2. The queue keeps every image with its link and credit, and lists what is already catalogued in its field
   (HASH, planetarynebulae.net, SIMBAD) from the page position, so anything else you see is uncatalogued.
3. Inbox: an image you download from AstroBin (where the photographer allows it) or one a photographer sends
   you goes into E:\\Document aletheia\\AstroBin inbox. Aletheia notices it, solves it, runs the smudge finder
   and every check (aletheia_sweep.check_image), fills in the credit from the queue and files it in the day's
   folder.
"""
import datetime as dt
import json
import re
import threading
import time
from pathlib import Path

import aletheia_astrobin as ab

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".fit", ".fits", ".fts", ".xisf"}

BOOKMARKLET = (
    "javascript:(()=>{try{const T=document.body.innerText;"
    "const m=location.pathname.match(/\\/i\\/([a-z0-9]+)/);"
    "const ids=[...new Map([...document.querySelectorAll('a[href*=\"/i/\"]')].map(a=>{const k=(a.getAttribute('href')"
    ".match(/\\/i\\/([a-z0-9]+)/)||[])[1];const im=a.querySelector('img');return[k,(a.title||(im&&im.alt)||a.innerText"
    "||'').trim().slice(0,120)]}).filter(x=>x[0])).entries()].map(([id,label])=>({id,label}));"
    "const u=[...document.querySelectorAll('a[href*=\"/u/\"]')].map(a=>a.innerText.trim()).filter(Boolean);"
    "const dl=[...document.querySelectorAll('a,button')].some(e=>/^\\s*download/i.test(e.innerText||''));"
    "const o={aletheia:1,url:location.href.split('?')[0],id:m?m[1]:null,title:document.title.replace(/ - AstroBin$/,''),"
    "photographer:m?(u[0]||''):'',download:m?dl:null,text:m?T.slice(0,15000):'',ids:m?[]:ids};"
    "navigator.clipboard.writeText(JSON.stringify(o)).then(()=>alert('Copied for Aletheia: '+(m?'this image':ids.length+"
    "' images')+'. Now paste it in Aletheia (Options, AstroBin).'),()=>prompt('Copy this for Aletheia:',JSON.stringify(o)))"
    "}catch(e){alert('Aletheia: '+e)}})()")


# ----------------------------------------------------------------- reading what the bookmark copied
def _num(x):
    return float(x.replace(",", "."))


def read_page_text(t):
    """What an AstroBin image page shows (its visible text, as of Dec 2026)."""
    out = {}
    # position line, e.g. "5h 21m · +8° 25′" (RA h m [s], Dec d m)
    m = re.search(r"(\d{1,2})h\s*(\d{1,2})m(?:\s*(\d{1,2}(?:\.\d+)?)s)?\s*[·•,]\s*([+\-−]?\d{1,2})°\s*(\d{1,2})′?", t)
    if m:
        out["ra"] = f"{int(m.group(1)):02d}h{int(m.group(2)):02d}m{float(m.group(3) or 0):04.1f}s"
        out["dec"] = f"{m.group(4).replace('−', '-')}d{int(m.group(5)):02d}m00s"
    m = re.search(r"(\d+(?:\.\d+)?)°\s*[×x]\s*(\d+(?:\.\d+)?)°", t)
    if m:
        out["field_deg"] = (_num(m.group(1)), _num(m.group(2)))
    m = re.search(r"(\d+(?:\.\d+)?)″\s*/\s*px", t)
    if m:
        out["scale"] = _num(m.group(1))
    m = re.search(r"BORTLE\s*\n?\s*(\d)", t, re.I)
    if m:
        out["bortle"] = int(m.group(1))
    hours = 0.0
    m = re.search(r"Totals[\s\S]{0,40}?(\d+)h(?:\s*(\d+)m)?", t)
    if m:
        hours = int(m.group(1)) + (int(m.group(2)) / 60 if m.group(2) else 0)
    else:
        for h, mm in re.findall(r"\b(\d+)h\s*(\d+)?m?\b", t[t.find("Integration"):] if "Integration" in t else ""):
            hours = max(hours, int(h) + (int(mm) / 60 if mm else 0))
    out["hours"] = round(hours, 2)
    seg = t[t.find("Integration"):t.find("Description")] if "Integration" in t else t[:4000]
    out["tags"] = ab.narrowband_tags(seg + " " + t[:300])
    if "Narrowband" in t[:1500] and not out["tags"]:
        out["tags"] = ["narrowband"]
    return out


def parse_clip(text):
    """Pasted text: one or more bookmark copies (JSON), or plain AstroBin links. Returns a list of items."""
    items = []
    dec = json.JSONDecoder()
    s, i = text or "", 0
    spans = []
    while True:
        j = s.find('{"aletheia"', i)
        if j < 0:
            break
        try:
            o, end = dec.raw_decode(s, j)
        except ValueError:
            break
        i = end
        spans.append((j, end))
        if o.get("id"):
            it = dict(id=o["id"], url=f"https://app.astrobin.com/i/{o['id']}", title=o.get("title", ""),
                      photographer=o.get("photographer", ""), download_allowed=bool(o.get("download")))
            it.update(read_page_text(o.get("text", "")))
            items.append(it)
        for x in o.get("ids", []):
            items.append(dict(id=x["id"], url=f"https://app.astrobin.com/i/{x['id']}", title=x.get("label", ""),
                              photographer="", tags=[], hours=0.0, partial=True))
    rest = s
    for a, b in reversed(spans):
        rest = rest[:a] + " " + rest[b:]
    for h in re.findall(r"astrobin\.com/(?:i/)?([a-z0-9]{6})\b", rest):
        if h not in ab.NOT_IDS and all(h != it["id"] for it in items):
            items.append(dict(id=h, url=f"https://app.astrobin.com/i/{h}", title="", photographer="", tags=[],
                              hours=0.0, partial=True))
    return items


def add(base, items, min_hours=None):
    """Adds pasted items to the queue (newer details replace older). Returns a short summary."""
    st = ab.state(base)
    cfg = ab.settings(base)
    min_h = float(cfg.get("min_hours", 7) if min_hours is None else min_hours)
    q = {i["id"]: i for i in st.get("queue", []) if i.get("id")}
    added = full = 0
    for it in items:
        old = q.get(it["id"], {})
        if it.get("partial") and old and not old.get("partial"):
            continue                                    # keep the details we already have
        it = dict(old, **{k: v for k, v in it.items() if v not in ("", None, [])})
        it["checked"] = dt.date.today().isoformat()
        if it.get("partial"):
            it["status"] = "link only: open it and press the bookmark for its details"
        else:
            full += 1
            notes = []
            if it.get("hours", 0) < min_h:
                notes.append(f"{it.get('hours', 0):.1f} h (under {min_h:g} h)")
            if it.get("bortle") and it["bortle"] > int(cfg.get("max_bortle", 9)):
                notes.append(f"Bortle {it['bortle']}")
            if not it.get("tags"):
                notes.append("not narrowband")
            it["status"] = ("below your limits: " + ", ".join(notes)) if notes else \
                ("download allowed: put the file in the AstroBin inbox" if it.get("download_allowed")
                 else "downloads off: look at it, ask the photographer if needed")
            if it.get("ra") and not notes:
                try:
                    r = max(0.3, 0.6 * max(it.get("field_deg") or (0.5, 0.5)))
                    known = ab.field_known(it["ra"], it["dec"], r)
                    it["field_known"] = len([k for k in known if k["source"]])
                    it["status"] += f" · {it['field_known']} catalogued objects in its field"
                    d = Path(base) / "results" / "sweep" / it["checked"]
                    d.mkdir(parents=True, exist_ok=True)
                    with (d / "fields_to_look_at.txt").open("a", encoding="utf-8") as fh:
                        fh.write("\n".join(ab.field_note_lines(it, known)) + "\n\n")
                except Exception:
                    pass
        if it["id"] not in q:
            added += 1
        q[it["id"]] = it
    st["queue"] = list(q.values())
    ab.save_state(base, st)
    return f"{len(items)} images read ({full} with details), {added} new in the queue."


# ----------------------------------------------------------------- the inbox
def inbox_dir(base):
    cfg = ab.settings(base)
    if cfg.get("inbox"):
        return Path(cfg["inbox"])
    home = Path("/mnt/e/Document aletheia")
    return (home if home.exists() else Path(base)) / "AstroBin inbox"


def _match(queue, path):
    """The queue item a downloaded file belongs to: its id in the file name, else the most title words."""
    name = Path(path).stem.lower()
    for it in queue:
        if it.get("id") and it["id"] in name:
            return it
    words = set(re.findall(r"[a-z0-9]{3,}", name))
    best, score = None, 0
    for it in queue:
        w = set(re.findall(r"[a-z0-9]{3,}", (it.get("title") or "").lower()))
        s = len(words & w)
        if s > score and s >= 2:
            best, score = it, s
    return best


def _match_position(queue, ra, dec):
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    import aletheia_coords as ac
    c = SkyCoord(ra * u.deg, dec * u.deg)
    best, bsep = None, 99
    for it in queue:
        if not it.get("ra"):
            continue
        try:
            sep = c.separation(ac.parse_position(f"{it['ra']} {it['dec']}")).deg
        except Exception:
            continue
        if sep < bsep:
            best, bsep = it, sep
    return best if bsep < 0.3 else None


def check_inbox(base, solve, registry, progress=print, reports_dir=None):
    """Checks every new file in the inbox. Returns a short summary."""
    import aletheia_credits as cr
    import aletheia_sweep as swp
    folder = inbox_dir(base)
    folder.mkdir(parents=True, exist_ok=True)
    st = ab.state(base)
    done = st.setdefault("inbox_done", {})
    queue = st.get("queue", [])
    new = [p for p in sorted(folder.iterdir()) if p.suffix.lower() in IMAGE_EXT
           and done.get(p.name) != int(p.stat().st_mtime)]
    flagged = 0
    for p in new:
        # wait until the file has finished copying
        size = -1
        while size != p.stat().st_size:
            size = p.stat().st_size
            time.sleep(2)
        it = _match(queue, p) or {}
        meta = dict(id=it.get("id") or re.sub(r"[^A-Za-z0-9_-]+", "_", p.stem)[:40], link=it.get("url", ""),
                    title=it.get("title") or p.stem, photographer=it.get("photographer", ""),
                    tags=it.get("tags", []), ra=it.get("ra"), dec=it.get("dec"))
        progress(f"Inbox: checking {p.name}")
        rec = swp.check_image(base, p, meta, solve, registry, progress=progress)
        if not it and rec.get("ra") is not None:                # matched after the solve, by position
            it = _match_position(queue, rec["ra"], rec["dec"]) or {}
            if it:
                rec.update(link=it.get("url", ""), photographer=it.get("photographer", ""), tags=it.get("tags", []),
                           title=it.get("title") or rec.get("title"))
                f = swp._day_dir(base) / rec["id"]
                (f / "result.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=str),
                                               encoding="utf-8")
                (f / "summary.txt").write_text("\n".join(swp.summary_lines(rec)), encoding="utf-8")
        if rec.get("photographer") or rec.get("link"):
            cr.put(base, p.name, photographer=rec.get("photographer", ""), link=rec.get("link", ""),
                   permission="Download allowed on AstroBin")
        if it:
            it["status"] = f"checked: {len(rec.get('flagged') or [])} flagged" if rec.get("status") == "checked" \
                else rec.get("status", "")
        flagged += len(rec.get("flagged") or [])
        done[p.name] = int(p.stat().st_mtime)
        ab.save_state(base, st)
    if new:
        n, rows = swp.finish_day(base, reports_dir)
    return (f"{len(new)} new images checked, {flagged} potential objects of interest. Day list in Reports/Sweep."
            if new else f"No new images in {folder}.")


def watch(base, solve, registry, say, reports, every_s=60):
    """Checks the inbox every minute while Aletheia runs (auto-check on)."""
    busy = {"on": False}

    def loop():
        while True:
            time.sleep(every_s)
            try:
                if not ab.settings(base).get("inbox_auto", True) or busy["on"]:
                    continue
                folder = inbox_dir(base)
                st = ab.state(base)
                done = st.get("inbox_done", {})
                if folder.exists() and any(p.suffix.lower() in IMAGE_EXT and done.get(p.name) != int(p.stat().st_mtime)
                                           for p in folder.iterdir()):
                    busy["on"] = True
                    try:
                        say(check_inbox(base, solve, registry, progress=say, reports_dir=reports()))
                    finally:
                        busy["on"] = False
            except Exception as exc:
                say(f"Inbox check stopped: {type(exc).__name__}: {exc}")
    th = threading.Thread(target=loop, daemon=True)
    th.start()
    return th, busy


def bookmark_page():
    import html as _h
    return ("<!doctype html><meta charset='utf-8'><title>Send to Aletheia</title>"
            "<style>body{font:15px 'Segoe UI',sans-serif;background:#1a1b1d;color:#e6e6e6;margin:40px;max-width:640px}"
            "a.bm{display:inline-block;padding:10px 18px;background:#e2a23b;color:#1c1405;border-radius:8px;"
            "font-weight:600;text-decoration:none}</style><h2>Send to Aletheia</h2>"
            "<p>Drag this button to your browser's bookmarks bar (press Ctrl+Shift+B if the bar is hidden):</p>"
            f"<p><a class='bm' href=\"{_h.escape(BOOKMARKLET)}\">Send to Aletheia</a></p>"
            "<p>On an AstroBin image page, click it once: the details are copied. On a search page it copies the "
            "image links. Then paste into Aletheia, Options, AstroBin, and press Add.</p>")
