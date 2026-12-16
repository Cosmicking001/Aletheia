"""
aletheia_circle: a circle you draw on a solved image becomes an image of its own (Session 44).

The area inside (and a margin around) the circle is cut from the full-resolution picture, enlarged with a clean
Lanczos resampling when it is small (enlarging adds no detail: it only makes faint structure easier to see on
screen), and saved next to your other pictures as "<picture> - Circle N.png". Its sky position is known from the
parent solve; Aletheia then solves it again on its own (from the circle's centre) and runs every step on it, like
any new picture.

make(sol, ra, dec, radius_arcmin, folder, n) -> dict(path, name, wcs_header, scale, upscale, size)
next_number(folder, stem) -> the next free circle number for that picture
"""
import re
from pathlib import Path

import numpy as np

MARGIN = 1.35        # the cut-out reaches this many radii from the centre (the circle plus some sky round it)
TARGET_SIDE = 1600   # enlarge small cut-outs to about this many pixels across
MAX_UPSCALE = 4.0
MAX_SIDE = 2000      # never more (the cut-out is then its own reduced copy, so its solution needs no factor)


def base_stem(stem):
    """'Abell 1 - Circle 2' -> 'Abell 1' (a circle drawn on a circle image is numbered after the original)."""
    return re.sub(r"( - Circle \d+)+$", "", stem)


def next_number(folder, stem):
    stem = base_stem(stem)
    used = [int(m.group(1)) for p in Path(folder).glob(f"{stem} - Circle *.png")
            if (m := re.search(r" - Circle (\d+)\.png$", p.name))]
    return max(used, default=0) + 1


def make(sol, ra, dec, radius_arcmin, folder, n=None, reader=None):
    import aletheia_upload as up
    from PIL import Image
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    grey, rgb, _h = (reader or up.read_image)(sol["path"])          # rows bottom to top (FITS)
    F = int(sol["factor"])                                          # disp = reduce(read picture, F)
    sx, sy = sol["to_pixel"](float(ra), float(dec))                 # display pixels
    cx, cy = float(sx[0]) * F + (F - 1) / 2.0, float(sy[0]) * F + (F - 1) / 2.0
    scale_read = float(sol["scale"]) / F                            # arcsec per pixel of the read picture
    half = max(16, int(round(MARGIN * float(radius_arcmin) * 60.0 / scale_read)))
    H, W = grey.shape
    x0, x1 = max(0, int(cx) - half), min(W, int(cx) + half + 1)
    y0, y1 = max(0, int(cy) - half), min(H, int(cy) + half + 1)
    if x1 - x0 < 24 or y1 - y0 < 24:
        raise ValueError("the circle is outside the picture or too small to cut out")
    side = max(x1 - x0, y1 - y0)
    upscale = float(np.clip(TARGET_SIDE / side, 1.0, MAX_UPSCALE))
    upscale = min(upscale, MAX_SIDE / side)
    upscale = max(upscale, min(1.0, MAX_SIDE / side))               # a huge cut-out is reduced to MAX_SIDE
    if rgb is not None:
        crop = rgb[y0:y1, x0:x1]
    else:   # a grey picture (FITS): a plain display stretch, so the PNG can be looked at and measured
        g = grey[y0:y1, x0:x1].astype(np.float32)
        lo, hi = np.nanpercentile(g, 0.5), np.nanpercentile(g, 99.8)
        crop = (np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.5 * 255).astype(np.uint8)
    crop = np.ascontiguousarray(crop[::-1])                         # back to top-row-first for the PNG
    h0, w0 = crop.shape[:2]
    w_new, h_new = max(1, round(w0 * upscale)), max(1, round(h0 * upscale))
    if upscale > 1:   # Session 44b: nebula-safe enlargement (clamped cubic: no rings, no sharpening, no AI)
        import aletheia_upscale as upx
        crop = upx.enlarge(crop, upscale)
        h_new, w_new = crop.shape[:2]
        im = Image.fromarray(crop)
    else:
        im = Image.fromarray(crop)
        if (w_new, h_new) != im.size:
            im = im.resize((w_new, h_new), Image.LANCZOS)   # reducing a very large cut-out
    stem = base_stem(Path(sol["path"]).stem)
    n = n or next_number(folder, stem)
    name = f"{stem} - Circle {n}.png"
    path = folder / name
    im.save(path)
    hdr = _wcs_header(sol, x0, y0, F, upscale, w_new, h_new)
    return dict(path=path, name=name, n=n, wcs_header=hdr, upscale=upscale, size=(w_new, h_new),
                scale=scale_read / upscale, box=(x0, y0, x1, y1))


def _wcs_header(sol, x0, y0, F, upscale, w_new, h_new):
    """A tangent-plane solution for the cut-out, fitted to the parent solution on a grid of points."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from astropy.wcs.utils import fit_wcs_from_points
    xs, ys = np.meshgrid(np.linspace(0, w_new - 1, 9), np.linspace(0, h_new - 1, 9))
    xs, ys = xs.ravel(), ys.ravel()
    # cut-out pixel (FITS orientation, row 0 = bottom) -> read picture -> display pixel of the parent
    rx, ry = x0 + (xs + 0.5) / upscale - 0.5, y0 + (ys + 0.5) / upscale - 0.5
    dx, dy = (rx - (F - 1) / 2.0) / F, (ry - (F - 1) / 2.0) / F
    ra, dec = sol["to_world"](dx, dy)
    w = fit_wcs_from_points((xs, ys), SkyCoord(np.asarray(ra) * u.deg, np.asarray(dec) * u.deg), projection="TAN")
    hdr = w.to_header(relax=True)
    hdr["ALETHF"] = (1, "solution is for the copy reduced by this factor")
    hdr["ALETHPAR"] = (Path(sol["path"]).name[:60], "cut from this picture")
    return hdr
