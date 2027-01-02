"""
Discovery record test (Session 54): what is written stays written. Every kind of tampering must be noticed, a cut-off line
must not lose the rest, and the files for other people must be complete and true to the record.

    python3 tests/record.py
"""
import base64
import csv
import io
import json
import subprocess
import sys
import tempfile
import threading
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import aletheia_record as rec  # noqa: E402
import verify_record as vr  # noqa: E402
from astropy.coordinates import SkyCoord  # noqa: E402
from PIL import Image  # noqa: E402

fails = []


def check(ok, what):
    print(("  ok    " if ok else "  FAIL  ") + what)
    if not ok:
        fails.append(what)


def jpg(w=300, h=200):
    b = io.BytesIO()
    Image.fromarray(np.random.default_rng(1).integers(0, 90, (h, w, 3), np.uint8)).save(b, "JPEG")
    return base64.b64encode(b.getvalue()).decode()


def find(n, grade, px):
    return dict(n=n, grade=grade, px=px, py=40.0, x=px / 2, y=20.0, ra=103.1 + n / 100, dec=-0.004 * n, diameter_arcsec=21.0, score=.91, wide=np.float32(9), snr=20.0,
                roundness=.8, alone=7.0, clumps=5.2, leak=.1, fall=1.1, peaked=.9, pale=.1, embedded=0, crowd=0, light="[O III]", colour="teal", shell=True,
                star_inside=False, rgb=[1.0, 2.0, float("nan")], known=None, inside=None, lens=jpg(200, 200), span=70.0)


base = Path(tempfile.mkdtemp())
pic = base / "my <b>picture.jpg"
pic.write_bytes(b"the picture")
sol = dict(path=str(pic), disp=np.zeros((200, 300)), centre=SkyCoord(103.1, 0, unit="deg"), scale=4.0, factor=2, width_arcmin=20.0, height_arcmin=13.3, pa_up=12.5,
           method="test", check={})
info = dict(colours=dict(palette="HOO", sure=.9), smallest=8.0, star_width=3.0)
two = lambda: [find(1, "A", 50.0), find(2, "C", 90.0)]
r1 = rec.record_search(base, sol, two(), info, pointed=[(103.11, 0.0)], credit="=Somebody")
check(rec.record_search(base, sol, two(), info) == r1 and len(vr.check(rec.book(base))[0]) == 1, "the same search again is not written twice")
check(rec.record_search(base, sol, two()[:1] + [find(2, "B", 120.0)], info, palette="SHO") == r1 + 1, "another palette is a new search")
fact = dict(words="Near SNR X", line="SNR X is 9' away", level="maybe", online=False, concerns=["SNR X is 9' away"], around_checked=True, central_stars=2,
            best_star=dict(source="123", sep_arcsec=2.0))
rec.record_check(base, r1, 1, fact)
rec.record_mark(base, r1, 1, "promising")
rec.record_mark(base, r1, 1, "false")
try:
    rec.record_mark(base, r1, 1, "<script>")
    check(False, "an unknown judgement is refused")
except ValueError:
    check(True, "an unknown judgement is refused")
ts = [threading.Thread(target=rec.record_mark, args=(base, r1, 2, "unsure")) for _ in range(12)]
[t.start() for t in ts]
[t.join() for t in ts]
s = rec.state(base)
check(len(s["entries"]) == 17 and not s["problems"], f"17 entries, intact, also when many are written at once ({len(s['entries'])}, {s['problems']})")
check(s["counts"]["false"] == 1 and s["counts"]["promising"] == 0 and len(s["finds"][(r1, 1)]["marks"]) == 2, "the newest judgement counts, the older one is kept")
good = rec.book(base).read_bytes()
lines = good.splitlines(keepends=True)


def harmed(data, what):
    rec.book(base).write_bytes(data)
    check(bool(vr.check(rec.book(base))[1]), what + " is noticed")


harmed(good.replace(b'"diameter_arcsec":21.0', b'"diameter_arcsec":22.0', 1), "a changed size")
harmed(b"".join(lines[:3] + lines[4:]), "a removed entry")
harmed(b"".join(lines[:2] + [lines[3], lines[2]] + lines[4:]), "two entries swapped")
harmed(b"".join(lines[1:]), "a removed first entry")
import hashlib  # noqa: E402
body = lines[1].split(b"\t")[1].rstrip(b"\n").replace(b"SHO", b"HOO", 1)
harmed(b"".join([lines[0], hashlib.sha256(body).hexdigest().encode() + b"\t" + body + b"\n"] + lines[2:]), "a change with a new fingerprint")
rec.book(base).write_bytes(good)
code = vr.seal_code(vr.check(rec.book(base))[0][2]["hash"])
run = lambda *a: subprocess.run([sys.executable, "-I", rec.__file__.replace("aletheia_record", "verify_record"), str(rec.book(base)), *a], capture_output=True, text=True)
check(run(code).returncode == 0 and "belongs to entry 3" in run(code).stdout, "an older seal code is found again by the checking program")
check(run("0000-0000-0000-0000").returncode == 1, "a wrong seal code is refused")
rec.book(base).write_bytes(good + lines[0][:90])                       # the power went out while writing
rec.record_mark(base, r1, 2, "known")
e, bad = vr.check(rec.book(base))
check(len(e) == 18 and len(bad) == 1 and "cannot be read" in bad[0], f"a line cut off by a power failure loses nothing else ({bad})")
rec.book(base).write_bytes(good)
page = rec.view_html(base, 1, r1)
check("Record intact" in page and "<b>picture" not in page, "the view shows the record, and file names cannot add code")
z = zipfile.ZipFile(rec.bundle(base, base / "out"))
check({"READ ME.txt", "finds.csv", "record.jsonl", "verify_record.py"} <= set(z.namelist()) and z.read("record.jsonl") == good, "the ZIP holds the unchanged record and the checking program")
rows = list(csv.DictReader(io.StringIO(z.read("finds.csv").decode("utf-8-sig"))))
check(len(rows) == 3 and rows[0]["matched_in_field"] == "" and rows[0]["times_found"] == "2" and rows[0]["judgement"] == "False alarm" and rows[0]["credit"].startswith("'="), "finds.csv has every find, with judgement and credit")
first = s["finds"][(r1, 1)]["entry"]
check(all(hashlib.sha256(z.read(f"pictures/A{r1:04d}/{n}")).hexdigest() == h for n, h in first["files"].items()) and len(first["files"]) >= 1, "the kept pictures match their fingerprints")
seen = [dict(n=1, seen=dict(words="Seen in 2 other surveys: A and B", level="real", rows=[dict(name="A", result="seen", sigma=9.0), dict(name="B", result="star", sigma=7.0, steep=5.0)]))]
check(rec.record_surveys(base, r1 + 1, seen) is not None and rec.record_surveys(base, r1, seen) is None, "the survey check is written once")
s2 = rec.state(base)
check("Looked for in other surveys: Seen in 2" in str(rec.history(s2["finds"][(r1, 1)])) and not s2["problems"], "the survey check is in the history of the find")
p = rec.pdf(base, r1, 1, base / "out")
check(p.stat().st_size > 15000, f"the PDF is made ({p.stat().st_size // 1000} kB)")
check(s["same"][(r1 + 1, 1)] == (r1, 1) and "Found again" in str(rec.history(s["finds"][(r1, 1)])), "the same glow found again is one find with its first date")
check("had been clicked" in rec.history(s["finds"][(r1, 1)])[0][1], "it says that a place was clicked before")
check(rec.jname(103.1195833, 2.8195556) == "J065228.69+024910.4" and rec.jname(0, -.5) == "J000000.00-003000.0", "position names " + rec.jname(103.1195833, 2.8195556))
if len(sys.argv) > 1:
    import shutil
    shutil.copy(p, sys.argv[1])
print("PASSED" if not fails else f"{len(fails)} FAILED")
sys.exit(bool(fails))
