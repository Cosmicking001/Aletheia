"""
aletheia_upscale: enlarging a picture for looking at faint nebulae without adding anything that is not there
(Session 44b).

What it does, and why it is safe for discovery work:
- Smooth cubic interpolation between your real pixels: shapes are traced more smoothly than with plain
  pixel blocks or the blur of straight-line interpolation.
- Clamped: every new pixel lies between the darkest and brightest of the real pixels around it. Ordinary
  sharp resampling (Lanczos, bicubic) overshoots at the edges of stars and makes dark rings round stars and
  bright rims on nebulae. Those rims can look like a shell that is not there. Here they cannot happen.
- No sharpening, no noise reduction, no learned (AI) model: a learned upscaler draws plausible detail from
  other pictures, which is exactly what must never appear in evidence for a new nebula.
- It enlarges your full-resolution pixels where there are any (not the reduced copy used for solving), so
  real detail that the reduced copy averaged away comes back.

sample(a, py, px)      the picture a (2D, or HxWx3) at fractional pixel positions, clamped cubic
enlarge(a, factor)     the whole picture enlarged by factor (2D, or HxWx3)
enlarge_png(data_uri, factor)  the same for a PNG data URI (the survey pictures in Blink)
"""
import base64
import io

import numpy as np

NOTE = ("enlarged with clamped cubic interpolation of your own pixels: smoother, but no new detail, no "
        "sharpening, no AI and no rings round stars")


def sample(a, py, px, cval=np.nan):
    """a at positions (py, px) (rows, columns; 0-based). Outside the picture: cval."""
    from scipy import ndimage
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 3:
        return np.dstack([sample(a[..., i], py, px, cval) for i in range(a.shape[2])])
    H, W = a.shape
    py, px = np.asarray(py, float), np.asarray(px, float)
    inside = (px >= -0.5) & (px <= W - 0.5) & (py >= -0.5) & (py <= H - 0.5)
    fill = np.nan_to_num(a, nan=float(np.nanmedian(a)) if np.isfinite(a).any() else 0.0)
    cy, cx = np.clip(py, 0, H - 1), np.clip(px, 0, W - 1)
    out = ndimage.map_coordinates(fill, [cy, cx], order=3, mode="nearest", prefilter=True)
    y0, x0 = np.floor(cy).astype(int), np.floor(cx).astype(int)
    y1, x1 = np.minimum(y0 + 1, H - 1), np.minimum(x0 + 1, W - 1)
    c = np.stack([fill[y0, x0], fill[y0, x1], fill[y1, x0], fill[y1, x1]])
    out = np.clip(out, c.min(axis=0), c.max(axis=0))     # never beyond the real pixels round it
    out = out.astype(np.float32)
    out[~inside] = cval
    return out


def enlarge(a, factor):
    """The whole picture, factor times larger in each direction (factor 1 to 6)."""
    a = np.asarray(a)
    factor = float(min(max(factor, 1.0), 6.0))
    if factor == 1.0:
        return a
    H, W = a.shape[:2]
    h, w = int(round(H * factor)), int(round(W * factor))
    ys = (np.arange(h) + 0.5) / factor - 0.5
    xs = (np.arange(w) + 0.5) / factor - 0.5
    py, px = np.meshgrid(ys, xs, indexing="ij")
    out = sample(a.astype(np.float32), py, px, cval=0.0)
    if a.dtype == np.uint8:
        return np.clip(np.round(out), 0, 255).astype(np.uint8)
    return out


def enlarge_png(uri, factor):
    """A PNG data URI, enlarged the same way; returned as a PNG data URI."""
    from PIL import Image
    if not uri or factor <= 1:
        return uri
    raw = base64.b64decode(uri.split(",", 1)[1])
    im = Image.open(io.BytesIO(raw))
    a = np.asarray(im.convert("RGB") if im.mode not in ("L", "RGB") else im)
    big = enlarge(a, factor)
    buf = io.BytesIO()
    Image.fromarray(big).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def full_resolution(sol):
    """(grey, rgb or None, factor) of the picture as read at full size (cached on the solution), or the reduced
    copy with factor 1 when the full read fails."""
    if sol.get("_full") is None:
        try:
            import aletheia_upload as up
            grey, rgb, _h = up.read_image(sol["path"])
            sol["_full"] = (grey, rgb, int(sol["factor"]))
        except Exception:
            sol["_full"] = (np.asarray(sol["disp"], float), sol.get("rgb"), 1)
    return sol["_full"]
