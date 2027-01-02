"""
aletheia_record: the discovery record (Session 54)

A diary that Aletheia keeps by itself and never rewrites: every search of a picture with all its finds, every check of a
find, and every judgement you give. Entries are chained with SHA-256 (see verify_record.py), so a later change shows.

record_search(base, sol, finds, info, ...) -> run number (finds get q["rid"])
record_check(base, run, find, facts) / record_mark(base, run, find, judgement)
state(base) -> the whole record put together for reading; view_html, pdf, bundle
"""
import csv
import datetime as dt
import hashlib
import html
import json
import os
import platform
import shutil
import threading
from pathlib import Path

import verify_record as vr

VERSION = "Session 55"
SOURCE = "https://github.com/Cosmicking001/Aletheia"
LOCK = threading.RLock()
JUDGE = {"promising": "Promising candidate", "known": "Known object", "false": "False alarm", "unsure": "Unsure"}
KEEP = ("px", "py", "diameter_arcsec", "grade", "score", "wide", "snr", "roundness", "alone", "clumps", "leak", "fall", "peaked",
        "pale", "embedded", "crowd", "light", "colour", "shell", "star_inside", "rgb")
GRADES = {"A": "clear round glow", "B": "fairly clear round glow", "C": "weak or doubtful"}


def folder(base):
    return Path(base) / "results" / "discovery_record"


def book(base):
    return folder(base) / "record.jsonl"


def code_print():
    """Fingerprint of the program files, so it is known exactly which version made a find."""
    h = hashlib.sha256()
    for f in sorted(Path(__file__).parent.glob("*.py")):
        h.update(f.name.encode() + b"\0" + hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).digest())
    return h.hexdigest()


CODE = code_print()


def _clean(v):
    """Plain JSON values: numpy numbers become numbers, not-a-number becomes null."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float):
        return round(v, 6) if v == v and abs(v) != float("inf") else None
    return v if isinstance(v, (str, int, bool, type(None))) else str(v)


def append(base, kind, **fields):
    """Writes one entry at the end, on disk before this returns. Nothing already written is ever touched."""
    path = book(base)
    path.parent.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc)
    with LOCK, open(path, "a+b") as f:
        try:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)
        except ImportError:
            pass
        last, no = vr.START, 0
        f.seek(0)
        raw = f.read()
        for line in reversed(raw.split(b"\n")):
            fp, _t, body = line.partition(b"\t")
            try:
                no, last = int(json.loads(body.decode("utf-8"))["no"]), fp.decode("ascii")
                break
            except Exception:
                continue
        entry = dict(no=no + 1, prev=last, utc=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                     local=now.astimezone().strftime("%Y-%m-%d %H:%M %z"), kind=kind, **_clean(fields))
        body = json.dumps(entry, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        f.seek(0, 2)
        f.write((b"\n" if raw and not raw.endswith(b"\n") else b"") + hashlib.sha256(body).hexdigest().encode() + b"\t" + body + b"\n")
        f.flush()
        os.fsync(f.fileno())
    return entry


def rid(run, n):
    return f"A{int(run):04d}-{int(n):02d}"


def jname(ra, dec):
    """Position name J065228.70+024910.4 cut (not rounded) the usual way."""
    import math
    t = math.floor((ra % 360) / 15 * 360000 + 1e-6)
    d = math.floor(abs(dec) * 36000 + 1e-6)
    return (f"J{t // 360000:02d}{t // 6000 % 60:02d}{t // 100 % 60:02d}.{t % 100:02d}"
            f"{'-' if dec < 0 else '+'}{d // 36000:02d}{d // 600 % 60:02d}{d // 10 % 60:02d}.{d % 10}")


def file_print(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ writing
def record_search(base, sol, finds, info, seconds=None, palette="", pointed=(), known=(), lists="", credit="", hint="", jpeg=None):
    """One search of one picture. The same picture, program and palette again is not written twice: its first entry, with
    its first date, stays the one that counts."""
    import base64
    path = Path(sol["path"])
    pic = file_print(path)
    with LOCK:
        entries, _bad = vr.check(book(base))
        for e in reversed(entries):
            if e["kind"] == "search" and e["picture"]["sha256"] == pic and e["software"]["code"] == CODE and e["settings"]["palette_by_hand"] == palette:
                old = {(round(q["px"]), round(q["py"])): q["n"] for q in e["finds"]}
                if all(old.get((round(q["px"]), round(q["py"]))) == q["n"] for q in finds):
                    for q in finds:
                        q["rid"] = rid(e["run"], q["n"])
                    return e["run"]
        run = 1 + max([e["run"] for e in entries if e["kind"] == "search"], default=0)
        here = folder(base) / "pictures" / f"A{run:04d}"
        here.mkdir(parents=True, exist_ok=True)
        files = {}

        def keep(name, b64):
            data = base64.b64decode(b64)
            (here / name).write_bytes(data)
            files[name] = hashlib.sha256(data).hexdigest()
        if jpeg:
            keep("picture.jpg", jpeg)
        rows = []
        for q in finds:
            row = {k: q.get(k) for k in KEEP}
            row.update(n=q["n"], ra=q["ra"], dec=q["dec"], x=q["x"], y=q["y"], known=q.get("known"), inside=q.get("inside"))
            if q["grade"] in "AB" and q.get("lens"):
                keep(f"find_{q['n']:02d}.jpg", q["lens"])
                row["close_up_width_arcsec"] = q.get("span")
            rows.append(row)
        import numpy
        import scipy
        c = info["colours"]
        H, W = sol["disp"].shape
        import aletheia_shells as sh
        append(base, "search", run=run, picture=dict(name=path.name, sha256=pic, bytes=path.stat().st_size, credit=credit),
               solution=dict(ra=sol["centre"].ra.deg, dec=sol["centre"].dec.deg, scale_arcsec_per_px=float(sol["scale"]) / int(sol["factor"]),
                             width_arcmin=sol["width_arcmin"], height_arcmin=sol["height_arcmin"], up_position_angle_deg=sol.get("pa_up"),
                             method=str(sol.get("method", "")), check=str((sol.get("check") or {}).get("note", ""))[:200], hint=hint),
               software=dict(name="Aletheia", version=VERSION, source=SOURCE, code=CODE, python=platform.python_version(),
                             numpy=numpy.__version__, scipy=scipy.__version__),
               settings=dict(sizes_arcsec=list(sh.SIZES_ARCSEC), smallest_arcsec=info.get("smallest"), star_width_arcsec=info.get("star_width"),
                             palette=c["palette"], palette_by_hand=palette, palette_sure=c.get("sure"), crowded=bool(info.get("crowded"))),
               pointed_before=[dict(ra=a, dec=d) for a, d in pointed], seconds=seconds,
               lists_in_field=dict(source=lists, objects=[dict(name=o.get("plain") or o["name"], kind=o["kind"], ra=o.get("ra"), dec=o.get("dec"),
                                                                        radius_arcmin=o.get("radius")) for o in list(known)[:60]]),
               shown=dict(width=W, height=H, scale_arcsec_per_px=float(sol["scale"])), files=files, finds=rows)
    for q in finds:
        q["rid"] = rid(run, q["n"])
    return run


def facts(result, level):
    """The outcome of a full check (aletheia_app.analyse) in a few plain fields. level: known_level(known)."""
    import aletheia_crossmatch as xm
    k, c = result["known"], result["coord"]
    near = sorted((k.get("inside") or []) + (k.get("nearby") or []), key=lambda f: f["sep_arcmin"])[:6]
    stars = (result.get("cspn") or {}).get("stars") or []
    star = next((s for s in stars if s.get("teff")), stars[0] if stars else None)
    im = result.get("imposters") or {}
    return dict(ra=c.ra.deg, dec=c.dec.deg, size_arcmin=result.get("size"), level=level[0], words=level[1], line=level[2],
                verdict=str(k.get("verdict")), online=not (k.get("offline") or str(k.get("verdict", "")).startswith("NOT CHECKED")),
                offline_reason=k.get("offline_reason"), search_radius_arcmin=result.get("search"),
                nearest=[dict(name=f["name"], source=f["source"], category=f["category"], sep_arcmin=f["sep_arcmin"]) for f in near],
                around=[dict(name=o["name"], kind=o["kind"], sep_arcmin=o["sep_arcmin"]) for o in (k.get("around") or [])[:6]],
                around_checked=k.get("around") is not None, concerns=[b for _a, b in xm.concerns(k, k.get("size_arcmin"))],
                imposter=str(im.get("primary", "")), seen_in_picture=k.get("seen"),
                central_stars=len(stars), best_star=dict(source=star.get("source"), sep_arcsec=star.get("sep"), teff=star.get("teff"),
                                                         catalogue=star.get("catalogue") or star.get("origin")) if star else None)


def record_check(base, run, n, fact):
    return append(base, "check", run=run, find=n, **fact)


def record_surveys(base, run, finds):
    """What other telescopes show at the finds of one search: one entry for all of them, and only when something is new."""
    with LOCK:
        s = state(base)
        new = []
        for q in finds:
            f = s["finds"].get(s["same"].get((run, q["n"])))
            last = f["surveys"][-1] if f and f["surveys"] else None
            ai = q.get("ai") and {k: q["ai"][k] for k in ("score", "words", "why", "shares", "pictures", "gas") if q["ai"].get(k) not in (None, [])}
            if last is None or last["words"] != q["seen"]["words"] or (ai and last.get("ai") != ai):
                new.append(dict(n=q["n"], words=q["seen"]["words"], level=q["seen"]["level"],
                                surveys=[{k: r.get(k) for k in ("name", "result", "sigma", "steep", "spread", "expected") if r.get(k) is not None} for r in q["seen"]["rows"]], **(dict(ai=ai) if ai else {})))
        return append(base, "surveys", run=run, finds=new) if new else None


def record_mark(base, run, n, judgement):
    if judgement not in JUDGE:
        raise ValueError("unknown judgement")
    return append(base, "judgement", run=int(run), find=int(n), judgement=judgement)


# ------------------------------------------------------------------------------------------------ reading
def state(base):
    """Everything put together: runs, finds with their checks and judgements, the chain's health and the counts. The same glow
    found again in the same picture (after an update, or with another palette) is one find: its first entry and first date
    count, the later ones are in its history. same[(run, n)] leads from any number to that first find."""
    import math
    entries, bad = vr.check(book(base))
    runs, finds, same, by_picture = {}, {}, {}, {}
    for e in entries:
        if e["kind"] == "search":
            runs[e["run"]] = e
            here = by_picture.setdefault(e["picture"]["sha256"], [])
            old = list(here)
            for q in e["finds"]:
                key = (e["run"], q["n"])
                far = lambda f: math.hypot(f["px"] - q["px"], f["py"] - q["py"]) * e["solution"]["scale_arcsec_per_px"] / (.5 * max(f["diameter_arcsec"], q["diameter_arcsec"]))
                twin = min(old, key=far, default=None)
                if twin is not None and far(twin) < 1:
                    twin["again"].append(dict(q, entry=e, id=rid(*key)))
                    same[key] = (twin["run"], twin["n"])
                    continue
                finds[key] = dict(q, run=e["run"], id=rid(*key), entry=e, checks=[], marks=[], again=[], surveys=[])
                same[key] = key
                here.append(finds[key])
        elif e["kind"] == "surveys":
            for q in e["finds"]:
                if (e["run"], q["n"]) in same:
                    finds[same[(e["run"], q["n"])]]["surveys"].append(dict(q, utc=e["utc"]))
        elif (e.get("run"), e.get("find")) in same:
            finds[same[(e["run"], e["find"])]]["checks" if e["kind"] == "check" else "marks"].append(e)
    good = [f for f in finds.values() if f["grade"] in "AB"]
    last = lambda f: f["marks"][-1]["judgement"] if f["marks"] else None
    counts = dict(pictures=len({e["picture"]["sha256"] for e in runs.values()}), good=len(good), weak=len(finds) - len(good),
                  checked=sum(bool(f["checks"]) for f in finds.values()), **{j: sum(last(f) == j for f in finds.values()) for j in JUDGE})
    return dict(entries=entries, problems=bad, runs=runs, finds=finds, same=same, counts=counts,
                seal=vr.seal_code(entries[-1]["hash"]) if entries else "", until=entries[-1]["utc"] if entries else "")


def when(utc):
    return dt.datetime.strptime(utc, "%Y-%m-%dT%H:%M:%SZ").strftime("%d %b %Y, %H:%M UTC")


def size_words(d):
    return f'{d:.0f}"' if d < 100 else f"{d / 60:.1f}'"


def status(f):
    """(words, level) in one line: the newest full check, or what the lists in the field said."""
    if f["checks"]:
        c = f["checks"][-1]
        return (c["words"] if c["level"] != "known" else c["line"]), c["level"]
    if f.get("known"):
        return f"{f['known']}", "known"
    if f.get("inside"):
        return f"Inside {f['inside']}", "known"
    return "Not checked in full yet", "none"


def view_html(base, uid, here=None, everything=False):
    """The Record view: the health of the record, the counts, and the finds. here: run number of the picture on screen."""
    import aletheia_shells as sh
    s, e_ = state(base), html.escape
    c = s["counts"]
    rows = [f for f in s["finds"].values() if f["grade"] in "AB" or f["checks"] or f["marks"]]
    mine = [f for f in rows if here in [f["run"]] + [a["entry"]["run"] for a in f["again"]]]
    scope = rows if everything or not here else mine
    scope.sort(key=lambda f: (-f["run"], f["n"]))
    total, scope = len(scope), scope[:250]
    if s["problems"]:
        head = f"<h4 class='bad'>Record damaged: {len(s['problems'])} problem{'s' if len(s['problems']) > 1 else ''}</h4><p>{e_('. '.join(s['problems'][:3]))}. Everything before the first problem is still good.</p>"
    elif s["entries"]:
        head = f"<h4>Record intact</h4><p>All {len(s['entries'])} entries are as they were written. Checked just now.</p>"
    else:
        head = "<h4>The record is empty</h4><p>It starts by itself with the next picture you solve.</p>"
    judged = sum(c[j] for j in JUDGE)
    num = "".join(f"<div><b>{v}</b><span>{t}</span></div>" for v, t in (
        (c["pictures"], "pictures searched"), (c["good"], "finds graded A or B"), (c["checked"], "checked in full"),
        (c["promising"], "promising"), (c["known"], "known objects"), (c["false"], "false alarms")))

    def row(f):
        words, lev = status(f)
        ra, dec = sh._hms(f["ra"], f["dec"])
        mark = f["marks"][-1]["judgement"] if f["marks"] else ""
        opts = "".join(f"<option value='{k}'{' selected' if k == mark else ''}>{v}</option>" for k, v in (("", "Not judged"),) + tuple(JUDGE.items()))
        return (f"<tr><td><b>{f['id']}</b><span>{when(f['entry']['utc'])[:-4]}</span></td><td><b class='g{f['grade']}'>{f['grade']}</b><span>{size_words(f['diameter_arcsec'])}</span></td>"
                f"<td class='m'>{ra}<span class='m'>{dec}</span></td><td class='w'><i class='l-{lev}'></i>{e_(words)}{"<span>" + e_(f["surveys"][-1]["words"]) + "</span>" if f["surveys"] else ""}<span class='fn' title='{html.escape(f["entry"]["picture"]["name"], quote=True)}'>{e_(f['entry']['picture']['name'])}</span></td>"
                f"<td><select data-r='{f['run']}' data-n='{f['n']}' aria-label='Your judgement of {f['id']}'>{opts}</select></td>"
                f"<td><button class='rd-p' data-r='{f['run']}' data-n='{f['n']}'>PDF</button></td></tr>")
    body = "".join(row(f) for f in scope)
    table = (f"<table><thead><tr><th>Find (UTC)</th><th>Grade</th><th>J2000</th><th>Checked</th><th>Your judgement</th><th></th></tr></thead><tbody>{body}</tbody></table>"
             if scope else "<p class='rd-e'>No finds graded A or B here yet.</p>")
    more = f"<p class='rd-e'>The newest 250 of {total} are shown. The saved folder holds all of them.</p>" if total > 250 else ""
    return f"""<div id="rd{uid}" class="rd"><div class="rd-h"><div class="rd-s">{head}</div>
<div class="rd-k" title="Send this code to someone you trust. It proves that everything recorded so far existed on that day."><span>Seal code now</span><b>{s['seal'] or '-'}</b></div></div>
<div class="rd-n">{num}</div>
<div class="rd-b"><div class="rd-seg"><button data-a="0" class="{'' if everything or not here else 'on'}"{'' if here else ' disabled'}>This picture</button><button data-a="1" class="{'on' if everything or not here else ''}">All pictures</button></div>
<button class="rd-x">Save for a professional</button></div>
<div class="rd-t">{table}{more}</div></div>
<script>(() => {{ const r = document.getElementById("rd{uid}"); if (!r) return; const call = (n, a) => window.aletheiaBridge ? window.aletheiaBridge(n, a) : Promise.reject();
r.addEventListener("click", (e) => {{ const b = e.target.closest("button"); if (!b) return;
  if (b.classList.contains("rd-p")) {{ b.disabled = true; setTimeout(() => {{ b.disabled = false; }}, 4000); call("aletheia.record", ["pdf", +b.dataset.r, +b.dataset.n]); }}
  else if (b.classList.contains("rd-x")) {{ b.disabled = true; setTimeout(() => {{ b.disabled = false; }}, 6000); call("aletheia.record", ["bundle", 0, 0]); }}
  else if (b.dataset.a) call("aletheia.record", ["scope", +b.dataset.a, 0]); }});
r.addEventListener("change", (e) => {{ const s = e.target.closest("select"); if (s && s.value) call("aletheia.record", ["mark:" + s.value, +s.dataset.r, +s.dataset.n]); }}); }})();</script>"""


CSS = """
.rd { display:flex; flex-direction:column; gap:10px; height:calc(100vh - 226px); min-height:320px; font-size:13px; line-height:1.45; color:var(--ink,#E6E2D8); } .rd h4 { font-size:15px; font-weight:600; line-height:1.3 !important; margin:0 0 2px; color:#8FE0A4; } .rd h4.bad { color:#FF8A7A; } .rd p { margin:0; color:#A3A8AE; font-size:12px; }
.rd-h { display:flex; justify-content:space-between; gap:20px; align-items:flex-start; } .rd-s { min-width:0; } .rd-k { flex:none; text-align:right; } .rd-k span { display:block; font-size:12px; color:#A3A8AE; } .rd-k b { font:500 13px "Aletheia Mono",monospace; color:#F1F3F5; user-select:all; }
.rd-n { display:flex; gap:4px 18px; flex-wrap:wrap; } .rd-n b { font-size:15px; font-weight:600; margin-right:6px; color:#F1F3F5; } .rd-n div { white-space:nowrap; } .rd-n span { font-size:12px; color:#A3A8AE; }
.rd-b { display:flex; justify-content:space-between; gap:12px; align-items:center; } .rd-seg { display:flex; gap:6px; } .aletheia.ws .rd button { height:28px !important; padding:0 13px !important; font-size:12px !important; margin:0; width:auto !important; } .aletheia.ws.ws.ws .ws-body .rd-seg button.on { background:linear-gradient(180deg,#F4F6F8,#C9CED5) !important; color:#15171A !important; }
.rd button[disabled] { opacity:.45; pointer-events:none; }
.rd-t { flex:1 1 auto; min-height:0; overflow:auto; } .aletheia.ws .rd table { width:100%; border-collapse:collapse; margin:0; table-layout:auto; } .aletheia.ws .rd table th, .aletheia.ws .rd table td { text-align:left !important; } .rd th { position:sticky; top:0; z-index:1; background:#0B0B0C; text-align:left; font-weight:500; font-size:12px; color:#A3A8AE; padding:6px 10px 6px 0; }
.rd td { padding:7px 10px 7px 0; border-top:1px solid rgba(255,255,255,.08); vertical-align:top; font-size:13px; white-space:nowrap; } .rd td span { display:block; font-size:12px; color:#A3A8AE; } .rd td.m, .rd td span.m { font-family:"Aletheia Mono",monospace; font-size:12px; color:#E9ECEF; } .rd td b { font-weight:600; }
.rd td.w { white-space:normal; min-width:130px; max-width:150px; } .rd td span.fn { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; } .rd td i { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:7px; background:#8A9098; } .rd i.l-known { background:#F06A78; } .rd i.l-maybe { background:#F0B45A; } .rd i.l-new { background:#6FD98C; }
.aletheia.ws .rd select { background:#15171A !important; color:inherit; border:1px solid #33383E; border-radius:8px; padding:4px 2px 4px 6px !important; font-family:inherit !important; font-size:12px !important; width:112px !important; } .rd-e { padding:16px 0; }
.aletheia.ws.night .rd, .aletheia.ws.night .rd * { color:#D9534D !important; } .aletheia.ws.night .rd i { background:#B2433E; } .aletheia.ws.night .rd th { background:#0B0303; } .aletheia.ws.night .rd select, .aletheia.ws.night .rd-seg button.on { background:#1F0909 !important; }
"""


# ------------------------------------------------------------------------------------------------ for other people
def sky_words(ra, dec):
    import astropy.units as u
    from astropy.coordinates import SkyCoord, get_constellation
    c = SkyCoord(ra * u.deg, dec * u.deg)
    return c, f"{c.galactic.l.deg:.4f}, {c.galactic.b.deg:+.4f}", str(get_constellation(c))


def ai_words(a):
    """Aletheia Eye's opinion in one line, for the history and the PDF."""
    return a["words"] + (f", score {a['score']} of 100" if a.get("score") is not None else "") + (" (" + "; ".join(a["why"]) + ")" if a.get("why") else "")


def history(f):
    """[(time, sentence)]: what happened to this find, oldest first, from the entries alone."""
    e = f["entry"]
    import math
    d = [(3600 * math.hypot(((p["ra"] - f["ra"] + 180) % 360 - 180) * math.cos(math.radians(f["dec"])), p["dec"] - f["dec"])) for p in e["pointed_before"]]
    first = ("No position had been clicked or circled in this picture before the search." if not d else
             f"{len(d)} position{'s' if len(d) > 1 else ''} had been clicked or circled in this picture before; the nearest is {size_words(min(d))} from this find.")
    out = [(e["utc"], f"Found by Aletheia's automatic search of the whole picture, as number {f['n']} of {len(e['finds'])}. The search is given the picture, its scale and the palette, and no position. {first}")]
    for c in f["checks"]:
        t = f"Full check: {c['words']}. {c['line']}." + ("" if c["online"] else " The online catalogues did not answer: only local lists were used.")
        rest = [w for w in c["concerns"] if w != c["line"]]
        if rest:
            t += " Cautions: " + "; ".join(rest) + "."
        if not c["around_checked"]:
            t += " The search for remnants and H II regions nearby did not finish."
        b = c.get("best_star")
        t += f" Stars considered as central star: {c['central_stars']}" + (f"; foremost {b['source']}, {b['sep_arcsec']:.1f}\" from the centre" if b and b.get("sep_arcsec") is not None else "") + "."
        out.append((c["utc"], t.replace("..", ".")))
    say = {"seen": "seen", "star": "a star", "trace": "faint trace", "missing": "missing", "none": "not seen", "no data": "no data there", "no answer": "no answer"}
    for v in f["surveys"]:
        each = "; ".join(f"{r['name']} {say.get(r['result'], r['result'])}" + (f" ({r['sigma']:g} sigma)" if r.get("sigma") is not None else "") for r in v["surveys"] if r.get("name"))
        out.append((v["utc"], f"Looked for in other surveys: {v['words']}." + (f" {each}." if each else "")))
        if v.get("ai"):
            out.append((v["utc"], ai_words(v["ai"]) + "."))
    for a in f["again"]:
        out.append((a["entry"]["utc"], f"Found again by the automatic search ({a['entry']['software']['version']}, as {a['id']}), grade {a['grade']}."))
    for m in f["marks"]:
        out.append((m["utc"], f"Judged by the user: {JUDGE[m['judgement']].lower()}."))
    return sorted(out, key=lambda t: t[0])


LIMITS = ("This record shows what Aletheia found, when, in which file and with which program version. It is not a confirmation: every find is a "
          "candidate until a spectrum or an independent image and an expert say otherwise. Times come from the computer's own clock; a seal code "
          "received by another person fixes the date independently, and is also the only way to notice that the newest entries were cut off. Colours in a processed picture only suggest a spectral line.")


def pdf(base, run, n, out_dir):
    """One find as a PDF that stands on its own. Returns the path."""
    import textwrap

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from PIL import Image

    import aletheia_shells as sh
    s = state(base)
    f = s["finds"][s["same"][(int(run), int(n))]]
    run, n = f["run"], f["n"]
    e = f["entry"]
    here = folder(base) / "pictures" / f"A{int(run):04d}"
    ra, dec = sh._hms(f["ra"], f["dec"])
    c, gal, con = sky_words(f["ra"], f["dec"])
    words, _lev = status(f)
    mark = f["marks"][-1] if f["marks"] else None
    sol, sw, st = e["solution"], e["software"], e["settings"]
    d = f["diameter_arcsec"]
    out = Path(out_dir) / f"Discovery record {f['id']}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    ink, soft = "#15181C", "#5A626B"
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}), PdfPages(out) as doc:
        pages = []

        def page():
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(.07, .955, f"Discovery record {f['id']}", fontsize=15, weight="bold", color=ink)
            fig.text(.07, .937, f"Aletheia {jname(f['ra'], f['dec'])}   Unconfirmed candidate record", fontsize=9, color=soft)
            fig.add_artist(plt.Line2D([.07, .93], [.927, .927], color="#C9CED4", lw=.8))
            pages.append(fig)
            return fig
        fig = page()
        y = .905

        def head(t):
            nonlocal fig, y
            if y < .15:
                fig, y = page(), .905
            y -= .008
            fig.text(.07, y, t, fontsize=10, weight="bold", color=ink)
            y -= .019

        def line(k, v, mono=False):
            nonlocal fig, y
            for i, w in enumerate(textwrap.wrap(str(v), 66 if mono else 84) or ["-"]):
                if y < .075:
                    fig, y = page(), .905
                if i == 0:
                    fig.text(.07, y, k, fontsize=8, color=soft)
                fig.text(.26, y, w, fontsize=8, color=ink, family="DejaVu Sans Mono" if mono else "DejaVu Sans")
                y -= .0155
        # pictures, as they are (top of the picture is up)
        top = y
        for i, (name, title) in enumerate((("picture.jpg", "The whole picture"), (f"find_{f['n']:02d}.jpg", "The find, from the full-size picture"))):
            p = here / name
            ax = fig.add_axes([.07 + i * .44, top - .30, .42, .29])
            ax.set_axis_off()
            if p.exists():
                im = Image.open(p).convert("RGB")
                W, H = im.size
                if max(W, H) > 1400:
                    im.thumbnail((1400, 1400))
                ax.imshow(im, extent=(0, W, H, 0), interpolation="bilinear")
                if i == 0:
                    k = W / e["shown"]["width"]
                    r = max(.62 * d / e["shown"]["scale_arcsec_per_px"] * k, W / 60)
                    ax.add_patch(plt.Circle(((f["x"] + .5) * k, (f["y"] + .5) * k), r, fill=False, ec="#FFD24A", lw=1.3))
                elif f.get("close_up_width_arcsec"):
                    ax.add_patch(plt.Circle((W / 2, H / 2), .62 * d / f["close_up_width_arcsec"] * W, fill=False, ec="#FFD24A", lw=.9))
                    title += f", {size_words(f['close_up_width_arcsec'])} across"
            else:
                ax.text(.5, .5, "No picture kept for this grade", ha="center", va="center", fontsize=8, color=soft, transform=ax.transAxes)
            fig.text(.07 + i * .44, top - .315, title, fontsize=8, color=soft)
        y = top - .335
        pa = sol.get("up_position_angle_deg")
        head("Position")
        line("RA, Dec (J2000)", f"{ra}   {dec}", True)
        line("Degrees", f"{f['ra']:.5f}   {f['dec']:+.5f}", True)
        line("Galactic l, b", f"{gal}   ({con})")
        line("Precision", f"One pixel is {sol['scale_arcsec_per_px']:.2f}\" on the sky. The position is the middle of the glow as the search marked it, not a fitted centre.")
        line("Picture top points to", f"position angle {pa:.1f} degrees (north through east)" if pa is not None else "not recorded")
        head("What was seen")
        line("Size", f"about {size_words(d)} (nearest of the searched sizes)")
        line("Light", (f["light"] or "not named") + f", read from the picture's {st['palette']} colours" + (" (palette set by hand)" if st["palette_by_hand"] else ""))
        line("Grade", f"{f['grade']}: {GRADES[f['grade']]}. Score {f['score']:.2f} of 1. The grade says how clear the glow is, not what it is.")
        line("Measured", f"{f['snr']:.0f} times the sky noise; {f['wide']:.0f} sigma more light than the stars there can give; roundness {f['roundness']:.2f}; "
             f"{f['alone']:.0f} times its neighbourhood" + (f"; {f['clumps']:.1f} times other clumps nearby" if f.get("clumps") else ""))
        line("Shape", ", ".join([t for t, v in (("brighter rim", f["shell"]), ("star near the middle", f["star_inside"])) if v]) or "no rim or central star stood out")
        head("Status")
        line("Catalogues", words)
        line("Other telescopes", f["surveys"][-1]["words"] if f["surveys"] else "not looked at yet")
        if f["surveys"] and f["surveys"][-1].get("ai"):
            line("Aletheia Eye", ai_words(f["surveys"][-1]["ai"]))
        line("Judgement", f"{JUDGE[mark['judgement']]} ({when(mark['utc'])})" if mark else "not judged yet")
        head("History")
        for t, w in history(f):
            line(when(t), w)
        head("The picture")
        line("File", e["picture"]["name"])
        if e["picture"].get("credit"):
            line("Credit", e["picture"]["credit"])
        line("SHA-256", e["picture"]["sha256"], True)
        line("Field", f"{sol['width_arcmin']:.1f}' x {sol['height_arcmin']:.1f}', plate solution: {sol['method']}")
        if f["surveys"]:
            import aletheia_seen
            line("Survey credits", aletheia_seen.CREDIT)
        head("The program")
        line("Version", f"Aletheia {sw['version']}, {sw['source']}")
        line("Code SHA-256", sw["code"], True)
        line("Libraries", f"Python {sw['python']}, numpy {sw['numpy']}, scipy {sw['scipy']}")
        head("Is this record genuine?")
        line("Record", f"Entry {e['no']} of {len(s['entries'])}. " + ("The whole record was intact when this page was made." if not s["problems"] else "PROBLEMS FOUND: " + "; ".join(s["problems"][:3])))
        line("Entry SHA-256", e["hash"], True)
        line("Seal code", f"{s['seal']}   (up to {when(s['until'])})", True)
        line("To check it", "Run verify_record.py on record.jsonl, both in the saved folder. It needs only Python and no internet.")
        line("Limits", LIMITS)
        for i, g in enumerate(pages, 1):
            g.text(.07, .035, f"{f['id']}   page {i} of {len(pages)}   made {dt.datetime.now(dt.timezone.utc):%d %b %Y, %H:%M} UTC", fontsize=7, color=soft)
            doc.savefig(g)
            plt.close(g)
        doc.infodict()["Title"] = f"Aletheia discovery record {f['id']}"
    return out


README = """ALETHEIA DISCOVERY RECORD

What is in this folder
  finds.csv            every find, one per row (a glow found again is one row). Opens in Excel, TOPCAT or any text editor.
  record.jsonl         the record itself: every search, check and judgement, in the order they happened.
  verify_record.py     checks that nothing in record.jsonl was changed.  python verify_record.py record.jsonl
  pictures/            the picture shown and a close-up of each find graded A or B. Their SHA-256 is in the record.

Seal code when this was saved: {seal}   ({until})

Grades say how clear a round glow is, not what it is: A clear, B fairly clear, C weak or doubtful.

{limits}

Pictures belong to their photographers, named in the "credit" column. Ask them before publishing.
"""


def write_csv(s, path):
    import aletheia_shells as sh
    cols = ("id", "found_utc", "picture", "credit", "ra_deg", "dec_deg", "ra_hms", "dec_dms", "diameter_arcsec", "light", "grade", "score", "snr",
            "roundness", "matched_in_field", "last_check_utc", "last_check", "online_catalogues_answered", "cautions", "other_surveys", "ai_score", "judgement", "times_found", "picture_sha256", "code_sha256", "entry_sha256")
    safe = lambda v: "'" + v if isinstance(v, str) and v[:1] in ("=", "@") else v       # a name that a spreadsheet would run as a formula
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for f in s["finds"].values():
            e, c = f["entry"], f["checks"][-1] if f["checks"] else None
            ra, dec = sh._hms(f["ra"], f["dec"])
            w.writerow([safe(v) for v in (f["id"], e["utc"], e["picture"]["name"], e["picture"].get("credit", ""), f"{f['ra']:.6f}", f"{f['dec']:.6f}", ra, dec,
                                          f["diameter_arcsec"], f["light"], f["grade"], f["score"], f["snr"], f["roundness"], f.get("known") or (f"inside {f['inside']}" if f.get("inside") else ""),
                                          c["utc"] if c else "", f"{c['words']}. {c['line']}" if c else "", ("yes" if c["online"] else "no") if c else "", "; ".join(c["concerns"]) if c else "", f["surveys"][-1]["words"] if f["surveys"] else "", (f["surveys"][-1].get("ai") or {}).get("score", "") if f["surveys"] else "",
                                          JUDGE[f["marks"][-1]["judgement"]] if f["marks"] else "", 1 + len(f["again"]), e["picture"]["sha256"], e["software"]["code"], e["hash"])])


def bundle(base, out_dir):
    """Everything a professional needs, in one ZIP. Returns the path."""
    import tempfile
    import zipfile
    with LOCK:
        s = state(base)
        if not s["entries"]:
            raise ValueError("the record is still empty")
        out = Path(out_dir) / "Aletheia discovery record.zip"
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as t:
            write_csv(s, Path(t) / "finds.csv")
            with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr("READ ME.txt", README.format(seal=s["seal"], until=when(s["until"]), limits=LIMITS).replace("\n", "\r\n"))
                z.write(Path(t) / "finds.csv", "finds.csv")
                z.write(book(base), "record.jsonl")
                z.write(Path(__file__).with_name("verify_record.py"), "verify_record.py")
                for p in sorted((folder(base) / "pictures").rglob("*.jpg")):
                    z.write(p, p.relative_to(folder(base)).as_posix(), zipfile.ZIP_STORED)
    return out


def backup(base, reports):
    """A second copy of the record in the reports folder. An older copy is only ever replaced by a longer one."""
    if reports is None or not book(base).exists():
        return
    d = Path(reports) / "Discovery record"
    d.mkdir(parents=True, exist_ok=True)
    t = d / "record.jsonl"
    if not t.exists() or t.stat().st_size < book(base).stat().st_size:
        shutil.copyfile(book(base), t)
