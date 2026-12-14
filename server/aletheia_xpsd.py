"""
aletheia_xpsd: reads PixInsight's star databases (XPSD files: Gaia DR2, EDR3, DR3, DR3/SP, APASS DR9, DR10)
straight from your disk, offline (Session 32).

Why: the Gaia archive, VizieR and SIMBAD are websites that can be slow or down. PixInsight users already
have the whole of Gaia on disk, in PixInsight's own XPSD format. This module searches those files directly,
so every Gaia lookup in Aletheia (central stars, plate-solve checks, field stars) works offline in seconds.

How the files are laid out (from PixInsight's open-source PCL library, files StarDatabaseFile.h/.cpp,
GaiaDatabaseFile.h, APASSDatabaseFile.h, Compression.cpp; PCL 2.8, 2024):
  * 16-byte signature "XPSD0100" + length of an XML header; the header gives the magnitude range of the file,
    the compression codec (lz4-hc, lz4, zlib or zstd, usually with byte shuffling), and six quadtree indexes
    (four equirectangular bands around the equator, two azimuthal caps at the poles).
  * Each quadtree node is 48 bytes: x0, y0, x1, y1 (projected degrees) + either four child indexes or, for a
    leaf, the offset and sizes of one compressed block of stars.
  * A Gaia star is 32 bytes: dx, dy (uint32, units of 1/500 mas from the node corner), parallax, pmra, pmdec
    (float32), G, BP, RP (uint16, 0.001 mag - 1.5), dra (int16, 1/100 mas RA correction), flags (uint32).
  * The full catalogue is split by MAGNITUDE (file 01 holds every star brighter than about G 16.6, file 16
    the faintest), not by sky area, so a search reads every file whose magnitude range is wanted.
Ported to Python for Aletheia under the PixInsight Class Library License (BSD-like); see NOTICE below.

NOTICE (PixInsight Class Library License, condition 4):
    "This product is based on software from the PixInsight project, developed by Pleiades Astrophoto and its
     contributors (https://pixinsight.com/)."
    Copyright (c) 2003-2024, Pleiades Astrophoto S.L. All Rights Reserved. The XPSD format, the database
    files and the names "PixInsight" and "Pleiades Astrophoto" belong to Pleiades Astrophoto; Aletheia only
    reads files you have downloaded with your own PixInsight licence. Gaia data: ESA/Gaia/DPAC.
"""
import math
import os
import re
import struct
import threading
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

SIGNATURE = b"XPSD0100"
NODE = np.dtype([("x0", "<f8"), ("y0", "<f8"), ("x1", "<f8"), ("y1", "<f8"),
                 ("a", "<u4"), ("b", "<u4"), ("c", "<u4"), ("d", "<u4")])       # 48 bytes
GAIA_STAR = np.dtype([("dx", "<u4"), ("dy", "<u4"), ("parx", "<f4"), ("pmra", "<f4"), ("pmdec", "<f4"),
                      ("g", "<u2"), ("bp", "<u2"), ("rp", "<u2"), ("dra", "<i2"), ("flags", "<u4")])  # 32 bytes
APASS9_STAR = np.dtype([("dx", "<u4"), ("dy", "<u4")] + [(k, "<u2") for k in
                       ("V", "B", "g", "r", "i", "eV", "eB", "eg", "er", "ei")] + [("dra", "<i2"), ("flags", "<u2")])
APASS10_STAR = np.dtype([("dx", "<u4"), ("dy", "<u4")] + [(k, "<u2") for k in
                        ("V", "B", "g", "r", "i", "z", "eV", "eB", "eg", "er", "ei", "ez")] +
                        [("dra", "<i2"), ("flags", "<u2")])
assert NODE.itemsize == 48 and GAIA_STAR.itemsize == 32 and APASS9_STAR.itemsize == 32

# Gaia flags (GaiaDatabaseFile.h): data availability and quality tiers
NO_PM, NO_BP, NO_RP = 0x1, 0x2, 0x4
GOLD_PARX, SILVER_PARX, BRONZE_PARX = 0x00080000, 0x00800000, 0x08000000
BPRP_EXCESS, BPRP_EXCESS_HIGH = 0x10000008, 0x20000000
# parallax standard error by tier (mas): gold < 0.13, silver 0.13-0.86, bronze 0.86-1.38, none = larger
PARX_ERR = {"gold": (0.0, 0.13), "silver": (0.13, 0.86), "bronze": (0.86, 1.38), "poor": (1.38, None)}
RELEASE_ORDER = {"GaiaDR2": 1, "GaiaEDR3": 2, "GaiaDR3": 3, "GaiaDR4": 4}   # newer is better
SPECTRUM_IDS = ("GaiaDR3SP", "GaiaDR4SP")


# ----------------------------------------------------------------------------- spherical helpers (as in PCL)
def _vec(lon, lat):
    lo, la = math.radians(lon), math.radians(lat)
    cl = math.cos(la)
    return (cl * math.cos(lo), cl * math.sin(lo), math.sin(la))


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _norm(a):
    return math.sqrt(_dot(a, a))


def _angle(a, b):
    return math.atan2(_norm(_cross(a, b)), _dot(a, b))


def _signed_angle(a, b, axis):
    c = _cross(a, b)
    n = _norm(axis) or 1.0
    return math.atan2(_dot(c, axis) / n, _dot(a, b))


def _distance(lon1, lat1, lon2, lat2):
    return _angle(_vec(lon1, lat1), _vec(lon2, lat2))


def _cross_track(lon, lat, lon1, lat1, lon2, lat2):
    if lon == lon1 and lat == lat1:
        return 0.0
    p = _vec(lon, lat)
    c = _cross(_vec(lon1, lat1), _vec(lon2, lat2))
    # PCL returns the signed value (angle - 90 deg), which is negative on one side of the edge and so lets
    # far-away nodes through (correct results, but hundreds of needless block reads). The distance from a
    # great circle is the absolute value.
    return abs(_angle(c, p) - math.pi / 2)


def _within_extent(lon, lat, lon1, lat1, lon2, lat2):
    if lon1 == lon2 and lat1 == lat2:
        return lon == lon1 and lat == lat1
    n0, n1, n2 = _vec(lon, lat), _vec(lon1, lat1), _vec(lon2, lat2)
    if _dot(_sub(n0, n1), _sub(n2, n1)) >= 0 and _dot(_sub(n0, n2), _sub(n1, n2)) >= 0:
        return _dot(n0, n1) >= 0 and _dot(n0, n2) >= 0
    return False


def _in_region(lon, lat, corners):
    p = _vec(lon, lat)
    v = [_sub(p, _vec(a, b)) for a, b in corners]
    total = sum(_signed_angle(v[i], v[(i + 1) % 4], p) for i in range(4))
    return abs(total) > math.pi


def separation_deg(ra1, dec1, ra2, dec2):
    """Angular distance (deg), vectorised over ra2/dec2 arrays."""
    r1, d1, r2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    s = np.sin((d2 - d1) / 2) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(s, 0, 1))))


# ----------------------------------------------------------------------------- one quadtree
class _Tree:
    EQ, TEQ, AZ = "Equirectangular", "TransverseEquirectangular", "AzimuthalEquidistant"

    def __init__(self, parent, projection, center_ra, center_dec, root, count):
        self.parent, self.projection = parent, projection
        self.cra, self.cdec = center_ra, center_dec
        self.root, self.count = root, count
        self._nodes = None

    @property
    def nodes(self):
        if self._nodes is None:
            self._nodes = self.parent._read_nodes(self.root, self.count)
        return self._nodes

    def unproject(self, x, y):
        """Scalar or numpy arrays, degrees -> (ra, dec) degrees."""
        if self.projection == self.AZ:
            xr, yr = np.radians(x), np.radians(y)
            ra = np.degrees(np.arctan2(xr, yr))
            ra = np.where(ra < 0, ra + 360, ra)
            dec = np.degrees(np.arcsin(np.cos(np.sqrt(xr * xr + yr * yr))))
            return ra, (-dec if self.cdec < 0 else dec)
        if self.projection == self.TEQ:
            sx, cx = np.sin(np.radians(x)), np.cos(np.radians(x))
            sy, cy = np.sin(np.radians(y + 90)), np.cos(np.radians(y + 90))
            ra = np.degrees(np.arctan2(sx, cx * cy))
            ra = np.where(ra < 0, ra + 360, ra)
            dec = np.degrees(np.arcsin(sy * cx))
            return ra, (-dec if self.cdec < 0 else dec)
        return x + self.cra, y

    def _corners(self, n):
        out = []
        for x, y in ((n["x0"], n["y0"]), (n["x1"], n["y0"]), (n["x1"], n["y1"]), (n["x0"], n["y1"])):
            ra, dec = self.unproject(float(x), float(y))
            out.append((float(ra), float(dec)))
        return out

    def _intersects(self, ra, dec, r_rad, n):
        c = self._corners(n)
        if _in_region(ra, dec, c):
            return True
        if any(_distance(ra, dec, a, b) < r_rad for a, b in c):
            return True
        for i in range(4):
            (a1, b1), (a2, b2) = c[i], c[(i + 1) % 4]
            if _within_extent(ra, dec, a1, b1, a2, b2) and _cross_track(ra, dec, a1, b1, a2, b2) < r_rad:
                return True
        return False

    def leaves(self, ra, dec, radius_deg):
        """Leaf nodes whose area touches the search circle."""
        nodes, r_rad, out, stack = self.nodes, math.radians(radius_deg), [], [0]
        while stack:
            i = stack.pop()
            n = nodes[i]
            if not self._intersects(ra, dec, r_rad, n):
                continue
            off_flag = int(n["a"]) | (int(n["b"]) << 32)
            if off_flag >> 63:                                  # leaf
                out.append((n, off_flag & 0x7FFFFFFFFFFFFFFF, int(n["c"]), int(n["d"])))
            else:
                stack.extend(int(k) for k in (n["d"], n["c"], n["b"], n["a"]) if k != 0)
        return out


# ----------------------------------------------------------------------------- one XPSD file
class XPSDFile:
    def __init__(self, path):
        self.path = str(path)
        with open(self.path, "rb") as f:
            sig = f.read(16)
            if sig[:4] != b"XPSD":
                raise ValueError(f"not an XPSD file: {self.path}")
            if sig[:8] != SIGNATURE:
                raise ValueError(f"unsupported XPSD version {sig[4:8]!r}: {self.path}")
            hlen = struct.unpack("<I", sig[8:12])[0]
            text = f.read(hlen).decode("utf-8", "replace")
        text = re.sub(r'\sxmlns(:\w+)?="[^"]*"', "", text)          # drop namespaces for simple parsing
        text = re.sub(r'\sxsi:\w+="[^"]*"', "", text)
        root = ET.fromstring(text)
        meta = root.find("Metadata")
        self.identifier = (meta.findtext("DatabaseIdentifier") or "").strip() if meta is not None else ""
        self.version = (meta.findtext("DatabaseVersion") or "").strip() if meta is not None else ""
        self.title = (meta.findtext("Title") or "").strip() if meta is not None else ""
        data = root.find("Data")
        lo, hi = (float(v) for v in data.get("magnitudeRange").split(","))
        self.mag_lo, self.mag_hi = lo, hi
        self.data_pos = int(data.get("position"))
        codec = (data.get("compression") or "").lower()
        self.shuffle = codec.endswith("+sh")
        self.codec = codec.replace("+sh", "")
        self.item_size = int(data.get("itemSize") or 1)
        self.parameters = dict(kv.split("=", 1) for kv in (data.get("parameters") or "").split(",") if "=" in kv)
        stats = root.find("Statistics")
        self.total = int(stats.get("totalSources")) if stats is not None and stats.get("totalSources") else None
        self.trees = [_Tree(self, t.get("projection"), *(float(v) for v in t.get("center").split(",")),
                            int(t.get("rootPosition")), int(t.get("nodeCount"))) for t in root.findall("Tree")]
        self._fh, self._lock = None, threading.Lock()

    def _file(self):
        if self._fh is None:
            self._fh = open(self.path, "rb")
        return self._fh

    def _read_nodes(self, pos, count):
        """The index is opened as a memory map, so only the nodes a search visits are read from disk
        (a whole index is about 16 MB per file; a small search touches a few kilobytes of it)."""
        try:
            return np.memmap(self.path, dtype=NODE, mode="r", offset=pos, shape=(count,))
        except (OSError, ValueError):
            with self._lock:
                f = self._file()
                f.seek(pos)
                raw = f.read(count * NODE.itemsize)
            return np.frombuffer(raw, dtype=NODE)

    def _read_block(self, offset, size, csize):
        with self._lock:
            f = self._file()
            f.seek(self.data_pos + offset)
            raw = f.read(csize)
        if csize == size:                      # stored uncompressed (PCL does not unshuffle these)
            return raw
        if self.codec in ("lz4", "lz4-hc"):
            import lz4.block
            out = lz4.block.decompress(raw, uncompressed_size=size)
        elif self.codec == "zlib":
            import zlib
            out = zlib.decompress(raw)
        elif self.codec == "zstd":
            import zstandard
            out = zstandard.ZstdDecompressor().decompress(raw, max_output_size=size)
        else:
            raise ValueError(f"unknown XPSD compression '{self.codec}'")
        if self.shuffle and self.item_size > 1:
            n = size // self.item_size
            body = np.frombuffer(out, np.uint8, n * self.item_size).reshape(self.item_size, n).T.reshape(-1)
            out = body.tobytes() + out[n * self.item_size:]
        return out

    def blocks(self, ra, dec, radius_deg):
        """(tree, node, decompressed bytes) for every leaf touching the circle."""
        for t in self.trees:
            for node, off, size, csize in t.leaves(ra, dec, radius_deg):
                yield t, node, self._read_block(off, size, csize)

    def close(self):
        if self._fh is not None:
            self._fh.close()
            self._fh = None


# ----------------------------------------------------------------------------- decoding
def _positions(tree, node, dx, dy, dra, scale_mas, dra_scale):
    x = float(node["x0"]) + dx.astype(np.float64) / 3600.0 / 1000.0 / scale_mas
    y = float(node["y0"]) + dy.astype(np.float64) / 3600.0 / 1000.0 / scale_mas
    ra, dec = tree.unproject(x, y)
    ra = np.asarray(ra, np.float64) + dra.astype(np.float64) / 3600.0 / 1000.0 / dra_scale
    ra = np.mod(ra, 360.0)
    return ra, np.asarray(dec, np.float64)


def decode_gaia(f, tree, node, raw):
    """Gaia stars of one block as a dict of numpy arrays (missing values = NaN)."""
    if f.identifier in SPECTRUM_IDS:
        bits = int(f.parameters.get("spectrumBits", 8))
        count = int(f.parameters.get("spectrumCount", 0))
        item = 41 - 1 + (bits >> 3) * (count + (count & 1))
    else:
        item = 32
    n = len(raw) // item
    if n == 0:
        return None
    base = np.frombuffer(raw, np.uint8, n * item).reshape(n, item)[:, :32].copy().view(GAIA_STAR).reshape(n)
    ra, dec = _positions(tree, node, base["dx"], base["dy"], base["dra"], 500.0, 100.0)
    flags = base["flags"].astype(np.uint32)
    g = base["g"] * 0.001 - 1.5
    bp = np.where(flags & NO_BP, np.nan, base["bp"] * 0.001 - 1.5)
    rp = np.where(flags & NO_RP, np.nan, base["rp"] * 0.001 - 1.5)
    nopm = (flags & NO_PM) != 0
    plx = np.where(nopm, np.nan, base["parx"].astype(np.float64))
    pmra = np.where(nopm, np.nan, base["pmra"].astype(np.float64))
    pmdec = np.where(nopm, np.nan, base["pmdec"].astype(np.float64))
    return dict(ra=ra, dec=dec, g=g.astype(np.float64), bp=bp, rp=rp, plx=plx, pmra=pmra, pmdec=pmdec, flags=flags)


def decode_apass(f, tree, node, raw):
    dt = APASS10_STAR if f.identifier == "APASSDR10" else APASS9_STAR
    n = len(raw) // dt.itemsize
    if n == 0:
        return None
    s = np.frombuffer(raw, dt, n)
    ra, dec = _positions(tree, node, s["dx"], s["dy"], s["dra"], 1.0, 10.0)
    out = dict(ra=ra, dec=dec, flags=s["flags"].astype(np.uint32))
    for k in ("V", "B", "g", "r", "i", "z"):
        if k in dt.names:
            m = s[k] * 0.001 - 1.5
            out[k] = np.where(s[k] == 0, np.nan, m)
            e = s["e" + k] * 0.001
            out["e" + k] = np.where(s[k] == 0, np.nan, e)
    return out


def _concat(parts):
    parts = [p for p in parts if p]
    if not parts:
        return {}
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def _cut(d, ra, dec, radius_deg, key=None, lo=None, hi=None):
    if not d:
        return d
    keep = separation_deg(ra, dec, d["ra"], d["dec"]) <= radius_deg
    if key is not None:
        v = d[key]
        if lo is not None:
            keep &= v >= lo
        if hi is not None:
            keep &= v <= hi
    return {k: v[keep] for k, v in d.items()}


# ----------------------------------------------------------------------------- the catalogue on disk
class LocalCatalogues:
    """All XPSD files in one or more folders. Picks the best complete Gaia release automatically."""

    def __init__(self, folders):
        self.files, self.problems = [], []
        for folder in folders:
            p = Path(folder)
            if not p.is_dir():
                continue
            for path in sorted(p.glob("*.xpsd")):
                try:
                    self.files.append(XPSDFile(path))
                except Exception as exc:
                    self.problems.append(f"{path.name}: {exc}")
        self.gaia_release, self.gaia_files = self._choose_gaia()
        self.apass_files = sorted((f for f in self.files if f.identifier.startswith("APASS")),
                                  key=lambda f: f.identifier, reverse=True)[:1]   # DR10 over DR9
        self.spectra_files = [f for f in self.files if f.identifier in SPECTRUM_IDS]

    def _choose_gaia(self):
        """The release whose files reach the faintest stars without gaps; newest wins a tie."""
        best, best_key = None, None
        for rel in RELEASE_ORDER:
            fs = sorted((f for f in self.files if f.identifier == rel), key=lambda f: f.mag_lo)
            if not fs:
                continue
            reach = fs[0].mag_lo
            for f in fs:
                if f.mag_lo > reach + 0.02:          # a missing part: stars between are not available
                    break
                reach = max(reach, f.mag_hi)
            key = (round(reach, 1), RELEASE_ORDER[rel])
            if best_key is None or key > best_key:
                best, best_key = (rel, [f for f in fs if f.mag_lo <= reach], reach), key
        if best is None:
            return None, []
        self.gaia_limit = best[2]
        return best[0], best[1]

    @property
    def has_gaia(self):
        return bool(self.gaia_files)

    def describe(self):
        if not self.has_gaia:
            return "no Gaia files found"
        name = self.gaia_release.replace("Gaia", "Gaia ")
        return f"{name}, {len(self.gaia_files)} files, stars to G {self.gaia_limit:.1f} (your PixInsight files)"

    def gaia(self, ra, dec, radius_deg, g_max=None, g_min=None):
        """All Gaia stars within radius_deg of (ra, dec), optionally limited in G."""
        parts = []
        for f in self.gaia_files:
            if g_max is not None and f.mag_lo > g_max:
                continue
            if g_min is not None and f.mag_hi < g_min:
                continue
            for tree, node, raw in f.blocks(ra, dec, radius_deg):
                parts.append(decode_gaia(f, tree, node, raw))
        return _cut(_concat(parts), ra, dec, radius_deg, "g", g_min, g_max)

    def spectrum(self, ra, dec, radius_deg=1.5 / 3600):
        """Gaia BP/RP sampled mean spectrum of the nearest star with one (DR3/SP files: G < about 13.5 for the
        small set, 17.65 for the full set). Returns dict(wavelength nm, flux W m-2 nm-1, g, sep_arcsec) or None."""
        best = None
        for f in self.spectra_files:
            start = float(f.parameters.get("spectrumStart", 336))
            step = float(f.parameters.get("spectrumStep", 2))
            count = int(f.parameters.get("spectrumCount", 343))
            bits = int(f.parameters.get("spectrumBits", 8))
            item = 40 + (bits >> 3) * (count + (count & 1))
            for tree, node, raw in f.blocks(ra, dec, radius_deg):
                d = decode_gaia(f, tree, node, raw)
                if not d:
                    continue
                sep = separation_deg(ra, dec, d["ra"], d["dec"]) * 3600
                i = int(np.argmin(sep))
                if sep[i] > radius_deg * 3600 or (best and best["sep_arcsec"] <= sep[i]):
                    continue
                rec = np.frombuffer(raw, np.uint8, len(raw) // item * item).reshape(-1, item)[i]
                fmin, fmul = np.frombuffer(rec[32:40].tobytes(), "<f4")
                q = np.frombuffer(rec[40:40 + (bits >> 3) * count].tobytes(), "<u1" if bits == 8 else "<u2")
                best = dict(wavelength=start + step * np.arange(count), flux=q * float(fmul) + float(fmin),
                            g=float(d["g"][i]), sep_arcsec=float(sep[i]), release=f.identifier)
        return best

    def apass(self, ra, dec, radius_deg):
        parts = []
        for f in self.apass_files:
            for tree, node, raw in f.blocks(ra, dec, radius_deg):
                parts.append(decode_apass(f, tree, node, raw))
        return _cut(_concat(parts), ra, dec, radius_deg)


# ----------------------------------------------------------------------------- where the files are
DEFAULT_FOLDERS = ("/mnt/d/Giaa Files", "/mnt/d/Gaia Files", "/mnt/d/Gaia", "/mnt/e/Gaia", "/mnt/c/Gaia")
_CAT, _CAT_KEY, _CAT_LOCK = None, None, threading.Lock()


def folders():
    """Folders searched for XPSD files: ALETHEIA_XPSD (separated by ;), then the usual places."""
    env = os.environ.get("ALETHEIA_XPSD", "")
    out = [x.strip() for x in env.split(";") if x.strip()]
    cfg = Path(os.environ.get("ALETHEIA_HOME", "/opt/aletheia/data")) / "config" / "xpsd_folders.txt"
    try:
        out += [x.strip() for x in cfg.read_text().splitlines() if x.strip() and not x.startswith("#")]
    except OSError:
        pass
    return out + [d for d in DEFAULT_FOLDERS if d not in out]


def catalogues(refresh=False):
    """The shared LocalCatalogues (opened once; refresh=True looks for new files)."""
    global _CAT, _CAT_KEY
    with _CAT_LOCK:
        key = tuple(folders())
        if _CAT is None or refresh or key != _CAT_KEY:
            _CAT, _CAT_KEY = LocalCatalogues(key), key
        return _CAT


def available():
    try:
        return catalogues().has_gaia
    except Exception:
        return False


def gaia_cone(ra, dec, radius_deg, g_max=None, g_min=None):
    """Convenience: local Gaia stars, or None when no Gaia files are installed."""
    cat = catalogues()
    if not cat.has_gaia:
        return None
    return cat.gaia(ra, dec, radius_deg, g_max=g_max, g_min=g_min)


def parallax_error_band(flags):
    """(low, high) standard error of the parallax in mas from the quality tier (high None = worse than 1.38)."""
    f = int(flags)
    if f & GOLD_PARX:
        return PARX_ERR["gold"]
    if f & SILVER_PARX:
        return PARX_ERR["silver"]
    if f & BRONZE_PARX:
        return PARX_ERR["bronze"]
    return PARX_ERR["poor"]


if __name__ == "__main__":       # quick look:  python aletheia_xpsd.py RA DEC RADIUS_ARCSEC [folder]
    import sys
    import time
    if len(sys.argv) > 4:
        os.environ["ALETHEIA_XPSD"] = sys.argv[4]
    cat = catalogues()
    print(cat.describe(), "| problems:", cat.problems)
    for attempt in ("first", "again"):
        t0 = time.time()
        s = cat.gaia(float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]) / 3600)
        print(f"{attempt}: {len(s.get('ra', []))} stars in {time.time() - t0:.2f} s")
    order = np.argsort(s["g"]) if s else []
    for i in list(order)[:15]:
        print(f"{s['ra'][i]:11.6f} {s['dec'][i]:+10.6f}  G {s['g'][i]:6.3f}  BP-RP {s['bp'][i] - s['rp'][i]:+6.3f}"
              f"  plx {s['plx'][i]:7.3f}  pm {s['pmra'][i]:7.2f} {s['pmdec'][i]:7.2f}  flags {s['flags'][i]:08x}")
