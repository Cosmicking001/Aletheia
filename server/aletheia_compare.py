"""
aletheia_compare: your own image laid over the survey images of the same field (Session 25).

The survey cut-outs Aletheia already fetched all share one grid: centred on the analysed position, North up,
East left, 400 x 400 pixels over the field of view. Your plate-solved image is resampled onto exactly that
grid, so the two line up star for star and can be:
  blinked      shown in turn; anything that appears in only one of them jumps out
  faded        your image laid over the survey with a slider
  differenced  survey subtracted from your image (each scaled to its own sky and brightest stars): light
               that is in your picture but not in the survey shows up bright
And for every grey survey a number answers "is the nebula already visible there?": the contrast inside the
nebula (stars covered), in units of the sky noise, the same measure as the H-alpha minus r check.

Different filters, depths and seeing mean a difference image is a guide for the eye, never a measurement.
"""
import base64
import io

import numpy as np

# a nebula is called visible in a survey from this contrast (sky noise units) upwards; faint from FAINT
SEEN, FAINT = 1.5, 0.5
DIFF_ORDER = ("iphas_ha", "vphas_ha", "shs_ha", "decaps_r", "ps_r", "legacy_r", "iphas_r", "vphas_r", "dss2_red")


def resample(sol, grid, n):
    """Your image on the survey grid (n x n, row 0 = South). Returns (grey, rgb or None, covered mask)."""
    from scipy import ndimage
    gy, gx = np.mgrid[0:n, 0:n]
    ra, dec = grid.all_pix2world(gx.ravel().astype(float), gy.ravel().astype(float), 0)
    px, py = sol["to_pixel"](ra, dec)
    px, py = np.asarray(px, float).reshape(n, n), np.asarray(py, float).reshape(n, n)
    disp = np.asarray(sol["disp"], float)
    H, W = disp.shape
    covered = (px >= 0) & (px <= W - 1) & (py >= 0) & (py <= H - 1)
    # your pixels are usually smaller than the grid's: smooth first so stars are not lost between samples
    step = float(np.nanmedian(np.hypot(np.diff(px, axis=1), np.diff(py, axis=1))))
    sig = max(0.0, 0.42 * step) if step > 1.2 else 0.0

    def sample(a):
        a = ndimage.gaussian_filter(a, sig) if sig else a
        return ndimage.map_coordinates(a, [py, px], order=1, mode="constant", cval=np.nan)
    grey = sample(disp)
    grey[~covered] = np.nan
    rgb = None
    if sol.get("rgb") is not None:
        c = np.asarray(sol["rgb"], float)
        rgb = np.dstack([sample(c[..., i]) for i in range(3)])
        rgb[~covered] = 0
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return grey, rgb, covered


def fine_mine(sol, centre, fov, n):
    """Session 44b: your picture on an n x n grid, sampled from its FULL-resolution pixels with the clamped cubic
    of aletheia_upscale (no added detail, no rings). Returns a PNG data URI."""
    import aletheia_panels as pn
    import aletheia_upscale as upx
    from scipy import ndimage
    grid = pn.grid_wcs(centre, fov, n)
    gy, gx = np.mgrid[0:n, 0:n]
    ra, dec = grid.all_pix2world(gx.ravel().astype(float), gy.ravel().astype(float), 0)
    px, py = sol["to_pixel"](ra, dec)
    grey, rgb, F = upx.full_resolution(sol)
    fx = (np.asarray(px, float) * F + (F - 1) / 2.0).reshape(n, n)
    fy = (np.asarray(py, float) * F + (F - 1) / 2.0).reshape(n, n)
    step = float(np.nanmedian(np.hypot(np.diff(fx, axis=1), np.diff(fy, axis=1))))
    src = np.asarray(rgb if rgb is not None else grey, dtype=np.float32)
    if step > 1.2:   # the grid is coarser than your pixels here: smooth first, as in resample
        sig = 0.42 * step
        src = (np.dstack([ndimage.gaussian_filter(src[..., i], sig) for i in range(3)]) if src.ndim == 3
               else ndimage.gaussian_filter(src, sig))
    img = upx.sample(src, fy, fx, cval=np.nan)
    if src.ndim == 3:
        return _png(np.clip(np.nan_to_num(img, nan=0.0), 0, 255).astype(np.uint8), grey=False)
    return _png(img)


def enlarge_view(view, sol, centre, up):
    """Session 44b: the Blink view enlarged up times (nebula-safe): your picture again from its full-resolution
    pixels, the surveys and differences enlarged with the same clamped cubic. Nothing is sharpened or invented."""
    import aletheia_upscale as upx
    up = int(max(1, min(up, 1800 // max(1, view["n"]))))
    if up <= 1:
        return view
    v = dict(view)
    v["mine"] = fine_mine(sol, centre, view["fov"], view["n"] * up)
    v["surveys"] = [(k, lab, upx.enlarge_png(p, up)) for k, lab, p in view["surveys"]]
    v["diffs"] = [(k, lab, upx.enlarge_png(p, up)) for k, lab, p in view["diffs"]]
    v["up"] = up
    return v


def _norm(d):
    """Sky to 0, the brightest stars to about 1 (robust), so two images of different depth can be
    differenced."""
    f = np.isfinite(d)
    if not f.any():
        return np.full(d.shape, np.nan)
    med = np.nanmedian(d[f])
    top = np.nanpercentile(d[f], 99.7)
    return (d - med) / (top - med if top > med else 1.0)


def difference(mine_grey, survey):
    return _norm(np.asarray(mine_grey, float)) - _norm(np.asarray(survey, float))


def visibility(panel, mine_grey, fov, size_arcmin):
    """[(label, contrast, verdict)] for your image and every grey survey with data."""
    import aletheia_panels as pn
    size = float(size_arcmin) if size_arcmin else 0.15 * fov
    rows = []

    n = 400
    # stars inside the ring are covered too, unless the nebula is so small that it looks like a star itself
    protect = 0.5 * size * 60.0 / (fov * 60.0 / n) < 10

    def one(label, d):
        try:
            c = pn.emission_contrast_smoothed(d, fov, size, star_ref=d, protect_object=protect)
        except Exception:
            c = float("nan")
        verdict = ("no data" if not np.isfinite(c) else "clearly visible" if c >= SEEN else
                   "faint" if c >= FAINT else "not seen")
        rows.append((label, c, verdict))
    if mine_grey is not None:
        one("Your image", mine_grey)
    for p in panel.values():
        if p.get("status") == "ok" and p.get("kind") == "grey" and p.get("group") in ("Optical", "H-alpha"):
            one(p["label"], np.asarray(p["data"], float))
    return rows


def _png(a, grey=True, symmetric=False):
    from PIL import Image
    import aletheia_panels as pn
    if grey:
        x = pn.nebula_stretch(a, symmetric=symmetric)
        img = Image.fromarray(np.flipud((np.nan_to_num(x) * 255).astype(np.uint8)))
    else:
        img = Image.fromarray(np.flipud(np.asarray(a, np.uint8)[..., :3]))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def build(sol, panel, coord, fov, size_arcmin=None, n=400):
    """Everything the comparison view needs. Returns dict(mine, surveys=[(key, label, png)],
    diffs=[(key, label, png)], rows=visibility rows, coverage=fraction of the grid your image covers)."""
    import aletheia_panels as pn
    grid = pn.grid_wcs(coord, fov, n)
    grey, rgb, covered = resample(sol, grid, n)
    if covered.mean() < 0.05:
        raise ValueError("your image does not cover this field (analyse a position inside your picture)")
    mine = _png(rgb, grey=False) if rgb is not None else _png(grey)
    mine_grey_png = _png(grey)
    surveys, diffs = [], []
    for k, p in panel.items():
        if p.get("status") != "ok":
            continue
        d = np.asarray(p["data"])
        surveys.append((k, p["label"], _png(d, grey=d.ndim == 2)))
    for k in DIFF_ORDER:
        p = panel.get(k)
        if p and p.get("status") == "ok" and np.asarray(p["data"]).ndim == 2:
            diffs.append((k, f"Your image minus {p['label']}",
                          _png(difference(grey, p["data"]), symmetric=True)))
        if len(diffs) >= 4:
            break
    return dict(mine=mine, mine_grey=mine_grey_png, surveys=surveys, diffs=diffs,
                rows=visibility(panel, grey, fov, size_arcmin), coverage=float(covered.mean()),
                grey=grey, fov=fov, n=n)


def build_field(sol, field_panel, centre, fov, target, rows, n=800):
    """Session 29c: your WHOLE image against the surveys. field_panel: survey images covering the field
    (centre, fov), fetched for this; rows: the visibility measured at the target (from the analysed position),
    so the numbers keep meaning the nebula, not the field centre. The dashed ring is drawn at the target."""
    import aletheia_panels as pn
    grid = pn.grid_wcs(centre, fov, n)
    grey, rgb, covered = resample(sol, grid, n)
    mine = _png(rgb, grey=False) if rgb is not None else _png(grey)
    surveys, diffs = [], []
    for k, p in field_panel.items():
        if p.get("status") != "ok":
            continue
        d = np.asarray(p["data"])
        surveys.append((k, p["label"], _png(d, grey=d.ndim == 2)))
    for k in DIFF_ORDER:
        p = field_panel.get(k)
        if p and p.get("status") == "ok" and np.asarray(p["data"]).ndim == 2:
            diffs.append((k, f"Your image minus {p['label']}", _png(difference(grey, p["data"]), symmetric=True)))
        if len(diffs) >= 4:
            break
    ring = None
    if target is not None:
        x, y = grid.world_to_pixel(target)
        ring = (float((x + 0.5) / n), float(1.0 - (y + 0.5) / n))
    return dict(mine=mine, mine_grey=_png(grey), surveys=surveys, diffs=diffs, rows=rows,
                coverage=float(covered.mean()), grey=grey, fov=fov, n=n, ring=ring, whole=True)


def html(view, uid, size_arcmin=None, width=460):
    """The blink / fade / difference viewer (plain HTML and JavaScript, works in Colab and the web edition)."""
    import json
    fov = view["fov"]
    if view.get("whole"):
        width = max(width, 640)
    if view.get("up"):   # Session 44b: an enlarged view is shown larger
        width = max(width, 760)
    r = (0.5 * float(size_arcmin) / fov * width) if size_arcmin else (0.06 * width if not view.get("whole") else 10)
    rx, ry = view.get("ring") or (0.5, 0.5)
    opts = "".join(f"<option value='{i}'>{lab}</option>" for i, (_, lab, _) in enumerate(view["surveys"]))
    dopts = "".join(f"<option value='{i}'>{lab}</option>" for i, (_, lab, _) in enumerate(view["diffs"]))
    data = json.dumps(dict(mine=view["mine"], s=[p for _, _, p in view["surveys"]], d=[p for _, _, p in view["diffs"]]))
    rows = "".join(
        f"<tr><td style='padding:2px 10px 2px 0'>{lab}</td><td style='text-align:right;padding-right:10px'>"
        f"{'' if not np.isfinite(c) else f'{c:+.2f}'}</td><td style='color:"
        f"{'#8CC084' if v == 'clearly visible' else '#E8C46A' if v == 'faint' else '#A3A8AE'}'>{v}</td></tr>"
        for lab, c, v in view["rows"])
    btn = ("background:#15181B;color:#E6E2D8;border:1px solid #33383F;border-radius:0;padding:6px 12px;"
           "font-size:12px;cursor:pointer;margin-right:6px")
    uid = str(uid)
    diff_html = (f"<select id='d{uid}' style='background:#15181B;color:#E6E2D8;border-radius:0;padding:4px'>"
                 f"{dopts}</select> <button id='dv{uid}' style='{btn}'>Show difference</button>"
                 if view["diffs"] else "<span style='color:#A3A8AE'>no grey survey here for a difference</span>")
    return f"""
<div id='cmp{uid}' style='font-family:-apple-system,Segoe UI,sans-serif;color:#E6E2D8;font-size:12px'>
 <div style='display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start'>
  <div>
   <div style='position:relative;width:{width}px;height:{width}px;background:#000;border-radius:0;overflow:hidden'>
    <img id='b{uid}' style='position:absolute;inset:0;width:100%;height:100%;image-rendering:auto'>
    <img id='t{uid}' style='position:absolute;inset:0;width:100%;height:100%;opacity:1'>
    <svg style='position:absolute;inset:0' width='{width}' height='{width}'>
     <circle cx='{rx * width:.1f}' cy='{ry * width:.1f}' r='{max(6, r * 1.35):.1f}' fill='none' stroke='#E2694F' stroke-width='1.2' stroke-dasharray='5 3'/>
     <text x='{width - 22}' y='18' fill='#E6E2D8' font-size='11'>N&#8593;</text>
     <text x='6' y='18' fill='#E6E2D8' font-size='11'>&#8592;E</text>
    </svg>
    <div id='l{uid}' style='position:absolute;left:8px;bottom:6px;background:rgba(0,0,0,0.55);padding:2px 6px;border-radius:0'></div>
   </div>
   <div style='margin-top:8px'>
    <select id='s{uid}' style='background:#15181B;color:#E6E2D8;border-radius:0;padding:4px'>{opts}</select>
    <button id='bk{uid}' style='{btn}'>Blink</button>
    <span style='color:#A3A8AE'>fade</span>
    <input id='f{uid}' type='range' min='0' max='100' value='100' style='width:130px;vertical-align:middle'>
   </div>
   <div style='margin-top:6px'>{diff_html}</div>
  </div>
  <div style='max-width:420px;line-height:1.6'>
   <div style='color:#E8A33D;margin-bottom:4px'>Is it already visible in the surveys?</div>
   <table style='border-collapse:collapse;color:#E6E2D8;font-size:12px'>{rows}</table>
   <div style='color:#A3A8AE;margin-top:8px'>Contrast inside the dashed ring (stars covered), in units of the
   sky noise: {SEEN:g} or more clearly visible, {FAINT:g} to {SEEN:g} faint, below {FAINT:g} not seen.
   Your image covers {100 * view['coverage']:.0f}% of this {fov:.1f}' field.<br>
   {("Enlarged x" + str(view["up"]) + ": your full-resolution pixels and the surveys, clamped cubic (smoother, no new "
     "detail, no sharpening, no AI, no rings round stars).<br>") if view.get("up") else ""}
   Blink: your image and the survey in turn. Fade: your image over the survey. Difference: bright =
   more light in your image, dark = more in the survey (different filters and depth: a guide for the eye,
   not a measurement).</div>
  </div>
 </div>
</div>
<script>
(function(){{
 const D = {data};
 const b = document.getElementById('b{uid}'), t = document.getElementById('t{uid}');
 const s = document.getElementById('s{uid}'), f = document.getElementById('f{uid}');
 const lab = document.getElementById('l{uid}'), bk = document.getElementById('bk{uid}');
 const dsel = document.getElementById('d{uid}'), dv = document.getElementById('dv{uid}');
 let timer = null, diff = false;
 function show() {{
  if (diff) {{ b.src = D.d[+dsel.value]; t.style.opacity = 0; lab.textContent = dsel.options[dsel.selectedIndex].text; return; }}
  b.src = D.s[+s.value] || ''; t.src = D.mine; t.style.opacity = f.value / 100;
  lab.textContent = f.value > 50 ? 'Your image' : s.options[s.selectedIndex].text;
 }}
 s.onchange = () => {{ diff = false; show(); }};
 f.oninput = () => {{ diff = false; show(); }};
 bk.onclick = () => {{
  diff = false;
  if (timer) {{ clearInterval(timer); timer = null; bk.textContent = 'Blink'; f.value = 100; show(); return; }}
  bk.textContent = 'Stop'; let on = true;
  timer = setInterval(() => {{ on = !on; f.value = on ? 100 : 0; show(); }}, 700);
 }};
 if (dv) dv.onclick = () => {{ if (timer) {{ clearInterval(timer); timer = null; bk.textContent = 'Blink'; }} diff = !diff;
   dv.textContent = diff ? 'Back to images' : 'Show difference'; show(); }};
 if (dsel) dsel.onchange = () => {{ if (diff) show(); }};
 show();
}})();
</script>"""


def figure_png(view, panel, title):
    """A still for the report and the pack: your image, the best survey, and the difference."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import aletheia_panels as pn
    best = next((k for k in DIFF_ORDER if panel.get(k, {}).get("status") == "ok"
                 and np.asarray(panel[k]["data"]).ndim == 2), None)
    cols = 3 if best else 1
    fig, axes = plt.subplots(1, cols, figsize=(4 * cols, 4.4), facecolor="black")
    axes = np.atleast_1d(axes)
    axes[0].imshow(pn.nebula_stretch(view["grey"]), cmap="gray", origin="lower")
    axes[0].set_title("Your image (on the survey grid)", color="white", fontsize=9)
    if best:
        d = np.asarray(panel[best]["data"], float)
        axes[1].imshow(pn.nebula_stretch(d), cmap="gray", origin="lower")
        axes[1].set_title(panel[best]["label"], color="white", fontsize=9)
        axes[2].imshow(pn.nebula_stretch(difference(view["grey"], d), symmetric=True), cmap="gray", origin="lower")
        axes[2].set_title("Your image minus " + panel[best]["label"], color="white", fontsize=9)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, color="white", fontsize=10)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, facecolor="black", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()
