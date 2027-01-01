"""
aletheia_dossier: the discovery dossier and submission pack (Session 23).

One zip with everything a candidate submission needs, prepared from the analysis on screen:
  00_READ_ME_FIRST.txt   what is in the pack, and a checklist (what is done, what is still missing)
  dossier.txt            the candidate's facts in one place: position, designation, size, catalogue checks,
                         imposter flags, central star candidates, evidence scorecard, surveys used
  candidate.csv          one row with the usual fields for a catalogue entry
  email_pascal.txt       a draft email for planetarynebulae.net (Pascal Le Du)
  email_hash.txt         a draft email for the HASH team (Prof. Quentin Parker)
  report PDF and the survey images with markers
Nothing is sent: the drafts are for you to read, change and send yourself. Every text calls the object a
candidate; nothing here claims a confirmed planetary nebula.
"""
import csv
import datetime as dt
import json
from pathlib import Path

SETTINGS_FILE = "dossier.json"
DEFAULTS = dict(discoverers="", name="", email="", telescope="", notes="")


def load_settings(base):
    try:
        data = json.loads((Path(base) / "config" / SETTINGS_FILE).read_text(encoding="utf-8"))
        return dict(DEFAULTS, **{k: str(v) for k, v in data.items() if k in DEFAULTS})
    except Exception:
        return dict(DEFAULTS)


def save_settings(base, settings):
    f = Path(base) / "config" / SETTINGS_FILE
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({k: str(settings.get(k, "")).strip() for k in DEFAULTS}, indent=1), encoding="utf-8")


def _size(result, circle, measure=None):
    """(diameter in arcmin or None, where it came from). A measurement on your image (Session 24) comes first."""
    if measure:
        return float(measure["major10"]) / 60.0, "a measurement on your image (major axis, 10% of peak)"
    if circle:
        return 2.0 * float(circle[2]), "the circle you drew on your image"
    if result.get("size"):
        return float(result["size"]), "the size you typed"
    return None, ""


def _fmt_size(d):
    if d is None:
        return "not measured"
    return f"{d:.2f} arcmin ({d * 60:.0f} arcsec)" if d < 1 else f"{d:.2f} arcmin"


def blockers(result):
    """Session 49: the reasons this object must not be reported yet ([] when it may be)."""
    import aletheia_crossmatch as xm
    k = result["known"]
    if k["verdict"] != "NO MATCH":
        return [k["verdict"]]
    if k.get("is_object"):
        return [f"this is {k['is_object']['name']}, a known {k['is_object']['kind']}"]
    return [b for _a, b in xm.concerns(k, k.get("size_arcmin"))]


def checklist(result, settings, circle, surveys_ok, has_user_image, measure=None):
    """[(done True/False/None, text)]: None means 'advice', not a requirement."""
    k = result["known"]
    why = blockers(result)
    unknown = k["verdict"] == "NO MATCH" and not why
    d, _ = _size(result, circle, measure)
    stars = (result.get("cspn") or {}).get("stars") or []
    return [
        (unknown, "Known object check: nothing catalogued at this position" if unknown else
         "Not ready to report: " + "; ".join(why or [k["verdict"]]) + ". No emails were drafted"),
        (bool(surveys_ok), f"Survey images: {len(surveys_ok)} saved" if surveys_ok else "Survey images: none saved"),
        (d is not None, "Size measured (" + _fmt_size(d) + ")" if d is not None else
         "Size: not measured. Click the nebula on your image and press Measure the nebula (or type the size), "
         "then make the pack again"),
        (bool(settings.get("discoverers")), "Discoverers named" if settings.get("discoverers") else
         "Discoverers: empty. Fill in the names, then make the pack again"),
        (has_user_image, "Your own image is in the report" if has_user_image else
         "Your own image: not included (plate solve it under Your image to add it)"),
        (None, f"{len(stars)} central star candidates listed" if stars else "No central star candidate found nearby"),
        (None, "A deep image (several hours, H-alpha and OIII) and a spectrum are what turn a candidate into a "
               "confirmed object: ask an imaging partner if you have not yet"),
    ]


def dossier_lines(result, card_lines, star_lines, summary, settings, circle, surveys_ok, user_image_name=None,
                  measure=None, visibility=None):
    d = result["desc"]
    size, src = _size(result, circle, measure)
    now = dt.datetime.now(dt.timezone.utc)
    out = [f"DISCOVERY DOSSIER: candidate at {d['pn_g']}",
           "=" * 60,
           f"Prepared {now:%Y-%m-%d %H:%M} UTC with Aletheia (candidate assessment, not a confirmation)",
           ""]
    if settings.get("name"):
        out.append(f"Proposed name:     {settings['name']} (to be agreed with the catalogue)")
    out += [f"Position (J2000):  RA {d['ra_hms']}  Dec {d['dec_dms']}",
            f"                   RA {d['ra_deg']:.5f} deg  Dec {d['dec_deg']:+.5f} deg",
            f"Galactic:          l {d['l_deg']:.3f}  b {d['b_deg']:+.3f}",
            f"Designation:       {d['pn_g']} (position based, in the usual PN G form)",
            f"Constellation:     {d['constellation']}",
            f"Apparent size:     {_fmt_size(size)}" + (f", from {src}" if src else ""),
            f"Discoverers:       {settings.get('discoverers') or '(not filled in)'}"]
    if settings.get("telescope"):
        out.append(f"Discovery image:   {settings['telescope']}")
    if user_image_name:
        out.append(f"Discovery image:   {user_image_name} (plate solved, shown in the report)")
    if settings.get("image_credit"):   # Session 35: the photographer is always named
        out.append(f"Image credit:      {settings['image_credit']}")
    if measure:
        import aletheia_measure as me
        out += ["", "MEASURED ON YOUR IMAGE", "-" * 60] + me.text_lines(measure)
    if visibility:
        out += ["", "YOUR IMAGE AGAINST THE SURVEYS (contrast inside the object, stars covered, sky noise units)",
                "-" * 60] + [f"{lab:24s} {c:+7.2f}  {v}" for lab, c, v in visibility if c == c]
    out += ["", "CATALOGUE AND IMPOSTER CHECKS", "-" * 60] + list(summary)
    out += ["", "CENTRAL STAR CANDIDATES (Gaia DR3, ranked)", "-" * 60] + (list(star_lines) or ["none found"])
    out += [""] + [l for l in card_lines if l.strip()]
    out += ["", "SURVEY IMAGES IN THIS PACK", "-" * 60] + ([", ".join(surveys_ok)] if surveys_ok else ["none"])
    if settings.get("notes"):
        out += ["", "NOTES", "-" * 60, settings["notes"]]
    out += ["", "This dossier describes a candidate. Its nature needs deeper imaging and spectroscopy to confirm."]
    return out


def candidate_row(result, settings, circle, measure=None):
    d = result["desc"]
    size, _ = _size(result, circle, measure)
    return {"name": settings.get("name", ""), "pn_g": d["pn_g"], "ra_hms": d["ra_hms"], "dec_dms": d["dec_dms"],
            "ra_deg": f"{d['ra_deg']:.6f}", "dec_deg": f"{d['dec_deg']:+.6f}",
            "l_deg": f"{d['l_deg']:.4f}", "b_deg": f"{d['b_deg']:+.4f}",
            "size_arcmin": f"{size:.2f}" if size is not None else "", "constellation": d["constellation"],
            "discoverers": settings.get("discoverers", ""), "status": "candidate",
            "major_arcsec": f"{measure['major10']:.1f}" if measure else "",
            "minor_arcsec": f"{measure['minor10']:.1f}" if measure else "",
            "pa_deg": f"{measure['pa']:.0f}" if measure else "",
            "measured_ra_deg": f"{measure['ra']:.6f}" if measure else "",
            "measured_dec_deg": f"{measure['dec']:+.6f}" if measure else "",
            "known_check": result["known"]["verdict"], "date": f"{dt.date.today():%Y-%m-%d}"}


PHRASES = {"PN candidate": "a planetary nebula", "H II region": "an H II region", "SNR": "a supernova remnant",
           "Reflection nebula": "a reflection nebula", "Galaxy": "a galaxy",
           "Young stellar object": "a young stellar object", "Nova shell": "a nova shell"}


def _phrase(best):
    return PHRASES.get(best, "the class '" + str(best) + "'")


def _sign_off(settings):
    who = settings.get("discoverers") or "[your name]"
    lines = ["", "With kind regards,", who.split(",")[0].strip() if who else "[your name]"]
    if settings.get("email"):
        lines.append(settings["email"])
    return lines


def _size_text(result, circle, measure):
    if measure:
        return (f"{measure['major10']:.0f}\" x {measure['minor10']:.0f}\", major axis at PA {measure['pa']:.0f} deg "
                "(measured on our image)")
    return _fmt_size(_size(result, circle)[0])


def _survey_sentence(visibility):
    """One sentence for the emails: where the object is and is not seen."""
    if not visibility:
        return ""
    seen = [lab for lab, c, v in visibility if v == "clearly visible" and lab != "Your image"]
    faint = [lab for lab, c, v in visibility if v == "faint" and lab != "Your image"]
    no = [lab for lab, c, v in visibility if v == "not seen" and lab != "Your image"]
    parts = []
    if seen:
        parts.append("it is visible in " + ", ".join(seen))
    if faint:
        parts.append("faintly in " + ", ".join(faint))
    if no:
        parts.append("not seen in " + ", ".join(no))
    return (" Compared with the survey images, " + "; ".join(parts) + ".") if parts else ""


def email_pascal(result, settings, circle, card_best=None, measure=None, visibility=None):
    d = result["desc"]
    name = settings.get("name") or "a new candidate"
    lines = [f"Subject: New planetary nebula candidate at {d['pn_g']} for planetarynebulae.net",
             "",
             "Dear Pascal,",
             "",
             f"I hope you are well. I would like to submit {name} for your list of planetary nebula candidates. "
             "I could not find it in SIMBAD, HASH or your list, so I believe it has not been reported before.",
             "",
             f"Position (J2000): RA {d['ra_hms']}, Dec {d['dec_dms']}",
             f"Designation: {d['pn_g']}",
             f"Apparent size: {_size_text(result, circle, measure)}",
             f"Constellation: {d['constellation']}",
             f"Discoverers: {settings.get('discoverers') or '[names]'}"]
    if settings.get("telescope"):
        lines.append(f"Discovery image: {settings['telescope']}")
    if settings.get("image_credit"):
        lines.append(settings["image_credit"].replace("Image: ", "Image credit: ", 1))
    lines += ["",
              "I attach a short report with survey images of the field, the catalogue checks and a list of "
              "possible central stars from Gaia DR3." + _survey_sentence(visibility)
              + (f" Our first assessment leans towards {_phrase(card_best)}, but we treat it as a candidate "
                 "only." if card_best
                 else " We treat it as a candidate only."),
              "",
              "If you think it deserves a place in your list, I would be grateful for your opinion, and for any "
              "advice on deeper imaging or spectroscopy."] + _sign_off(settings)
    if result["known"]["verdict"] != "NO MATCH":
        lines = ["[CHECK BEFORE SENDING: the known object check found "
                 f"'{result['known']['verdict']}' at this position. See dossier.txt.]", ""] + lines
    return lines


def email_hash(result, settings, circle, measure=None):
    d = result["desc"]
    lines = [f"Subject: Possible new planetary nebula candidate at {d['pn_g']}",
             "",
             "Dear Professor Parker,",
             "",
             "I hope this message finds you well. Our small amateur team has found a faint nebula that we could not "
             "match to any entry in HASH, SIMBAD or planetarynebulae.net, and we would be grateful for your view on "
             "whether it may be a planetary nebula candidate.",
             "",
             f"Position (J2000): RA {d['ra_hms']}, Dec {d['dec_dms']} ({d['pn_g']})",
             f"Apparent size: {_size_text(result, circle, measure)}",
             f"Discoverers: {settings.get('discoverers') or '[names]'}"] + \
            ([settings["image_credit"].replace("Image: ", "Image credit: ", 1)] if settings.get("image_credit") else []) + [
             "",
             "The attached report shows the survey images, our catalogue checks, the possible central stars from "
             "Gaia DR3 and a cautious evidence scorecard. We do not have a spectrum yet. If the object looks "
             "promising to you, we would welcome any suggestion for follow-up observations.",
             "",
             "Thank you for your time."] + _sign_off(settings)
    if result["known"]["verdict"] != "NO MATCH":
        lines = ["[CHECK BEFORE SENDING: the known object check found "
                 f"'{result['known']['verdict']}' at this position. See dossier.txt.]", ""] + lines
    return lines


def write_pack(folder, result, card_lines, star_lines, summary, settings, circle=None, surveys_ok=(),
               user_image_name=None, card_best=None, report_name=None, measure=None, visibility=None):
    """Writes the text files of the pack into folder. Returns the checklist."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    surveys_ok = list(surveys_ok)
    checks = checklist(result, settings, circle, surveys_ok, bool(user_image_name), measure)
    w = lambda name, lines: (folder / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    w("dossier.txt", dossier_lines(result, card_lines, star_lines, summary, settings, circle, surveys_ok,
                                   user_image_name, measure, visibility))
    row = candidate_row(result, settings, circle, measure)
    with open(folder / "candidate.csv", "w", newline="", encoding="utf-8") as fh:
        cw = csv.DictWriter(fh, fieldnames=list(row))
        cw.writeheader()
        cw.writerow(row)
    why = blockers(result)
    if not why:                       # Session 49: emails are only drafted for an object that passed every check
        w("email_pascal.txt", email_pascal(result, settings, circle, card_best, measure, visibility))
        w("email_hash.txt", email_hash(result, settings, circle, measure))
    mark = {True: "[done]   ", False: "[to do]  ", None: "[note]   "}
    w("00_READ_ME_FIRST.txt",
      [f"Submission pack for the candidate at {result['desc']['pn_g']}", "",
       "Checklist:"] + [mark[ok] + t for ok, t in checks] +
      ["", "In this pack:",
       "  dossier.txt        all the facts about the candidate in one place",
       "  candidate.csv      one row for a catalogue entry",
       *(["  email_pascal.txt   draft email for planetarynebulae.net",
          "  email_hash.txt     draft email for the HASH team"] if not why else
         ["  (no draft emails: " + "; ".join(why) + ")"]),
       f"  {report_name or 'report PDF'}" + " " * max(1, 19 - len(report_name or 'report PDF')) + "the candidate report",
       "  survey_images/     survey cutouts with markers (PNG) and data files (FITS)",
       "", "Nothing has been sent." + ("" if why else " Read the drafts, change what you like, attach the report and send them yourself.")])
    return checks
