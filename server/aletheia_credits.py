"""
aletheia_credits: who took each image (Session 35)

Every image you work on can carry its photographer, a link to the original and whether they agreed to its
use. Saved in Aletheia/data/image_credits.json (private, never in the code repository). The candidate report,
the submission pack and the draft emails name the photographer, so the credit and the designation go to the
right people.
"""
import json
from pathlib import Path

FILE = ("data", "image_credits.json")
PERMISSION = ["Your own image", "Photographer agreed", "Download allowed on AstroBin", "Asked, waiting", "Not asked yet"]


def _path(base):
    return Path(base).joinpath(*FILE)


def load_all(base):
    try:
        return json.loads(_path(base).read_text(encoding="utf-8"))
    except Exception:
        return {}


def get(base, image_name):
    return load_all(base).get(Path(str(image_name or "")).name) or {}


def put(base, image_name, **fields):
    name = Path(str(image_name or "")).name
    if not name:
        return
    allc = load_all(base)
    rec = {k: (v or "").strip() for k, v in fields.items()}
    if any(rec.values()):
        allc[name] = rec
    else:
        allc.pop(name, None)
    p = _path(base)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(allc, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def line(rec):
    """One credit line, e.g. 'Image: Manuel Jiménez (astrobin.com/abc), used with permission'."""
    if not rec or not (rec.get("photographer") or rec.get("link")):
        return ""
    who = rec.get("photographer") or "photographer not named"
    out = f"Image: {who}"
    if rec.get("link"):
        out += f" ({rec['link']})"
    perm = rec.get("permission", "")
    if perm == "Photographer agreed":
        out += ", used with permission"
    elif perm == "Download allowed on AstroBin":
        out += ", downloads allowed by the photographer on AstroBin"
    elif perm == "Your own image":
        out += ", own image"
    elif perm:
        out += f", permission: {perm.lower()}"
    return out
