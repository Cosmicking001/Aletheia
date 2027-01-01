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
    """The blink / fade / difference viewer (plain HTML and JavaScript, works in Colab and the web edition).
    Session 48: every survey of the field is in the list. view["remote"]: (key, name, [addresses]) of pictures that the
    browser loads itself on the same sky grid; they arrive in the background, the ones already here come first."""
    import json
    fov = view["fov"]
    r = 50.0 * float(size_arcmin) / fov if size_arcmin else (6.0 if not view.get("whole") else 1.6)   # per cent
    rx, ry = view.get("ring") or (0.5, 0.5)
    sets = [dict(l=lab, u=[png]) for _, lab, png in view["surveys"]] + [dict(l=lab, u=u) for _, lab, u in view.get("remote") or []]
    opts = "".join(f"<option value='{i}'>{x['l']}</option>" for i, x in enumerate(sets))
    dopts = "".join(f"<option value='{i}'>{lab}</option>" for i, (_, lab, _) in enumerate(view["diffs"]))
    data = json.dumps(dict(mine=view["mine"], s=sets, d=[p for _, _, p in view["diffs"]]))
    rows = "".join(
        f"<tr><td>{lab}</td><td class='n'>{'' if not np.isfinite(c) else f'{c:+.2f}'}</td>"
        f"<td class='{'v1' if v == 'clearly visible' else 'v2' if v == 'faint' else 'v0'}'>{v}</td></tr>"
        for lab, c, v in view["rows"])
    uid = str(uid)
    diff_html = (f"<div class='bk-l'>Difference</div><div class='bk-r'><select id='d{uid}'>{dopts}</select>"
                 f"<button id='dv{uid}'>Show</button></div>" if view["diffs"] else "")
    return f"""
<div id='cmp{uid}' class='bk'>
 <style>
 .bk {{ display:flex; gap:18px; align-items:flex-start; color:#E6E2D8; font-size:13px; }}
 .bk-v {{ position:relative; flex:0 1 auto; width:min(58%, 620px, calc(100vh - 282px)); aspect-ratio:1; background:#000; border-radius:8px; overflow:hidden; }}
 .bk-v img {{ position:absolute; inset:0; width:100%; height:100%; }} .bk-v svg {{ position:absolute; inset:0; width:100%; height:100%; }}
 .bk-t {{ position:absolute; left:10px; bottom:9px; background:rgba(0,0,0,.62); padding:3px 10px; border-radius:11px; font-size:12.5px; }}
 .bk-n {{ position:absolute; top:8px; font-size:12px; text-shadow:0 1px 3px #000; }}
 .bk-c {{ flex:1 1 230px; min-width:215px; max-width:420px; max-height:calc(100vh - 276px); overflow-y:auto; overflow-x:hidden; }} .bk-l {{ color:#A3A8AE; margin:0 0 5px; }}
 .bk-r {{ display:flex; gap:8px; align-items:center; margin-bottom:12px; }} .bk-r select {{ flex:1 1 auto; min-width:0; }}
 .bk-f {{ display:grid; grid-template-columns:auto 1fr auto; gap:9px; align-items:center; margin-bottom:12px; }} .bk-f input {{ width:100%; }}
 .bk table {{ border-collapse:collapse; width:100%; }} .bk td {{ padding:1px 8px 1px 0; text-align:left; white-space:nowrap; font-size:12.5px; }} .bk td.n {{ text-align:right; }}
 .bk .v1 {{ color:#8CC084; }} .bk .v2 {{ color:#E8C46A; }} .bk .v0 {{ color:#A3A8AE; }} .bk details {{ margin-top:10px; color:#A3A8AE; line-height:1.5; }}
 .bk summary {{ cursor:pointer; }} .bk-w {{ color:#A3A8AE; font-size:12px; min-height:17px; margin:-6px 0 8px; }}
 </style>
 <div class='bk-v'>
  <img id='b{uid}' alt=''><img id='t{uid}' alt=''>
  <svg viewBox='0 0 100 100'><circle cx='{100 * rx:.2f}' cy='{100 * ry:.2f}' r='{max(1.3, r * 1.35):.2f}' fill='none' stroke='#E5484D' stroke-width='1.3' stroke-dasharray='5 3' vector-effect='non-scaling-stroke'/></svg>
  <span class='bk-n' style='right:10px'>N&#8593;</span><span class='bk-n' style='left:10px'>&#8592;E</span>
  <div id='l{uid}' class='bk-t'></div>
 </div>
 <div class='bk-c'>
  <div class='bk-l'>Survey (<span id='n{uid}'></span>)</div>
  <div class='bk-r'><select id='s{uid}'>{opts}</select><button id='pv{uid}' title='Previous survey'>&#9664;</button><button id='nx{uid}' title='Next survey'>&#9654;</button></div>
  <div class='bk-w' id='w{uid}'></div>
  <div class='bk-f'><span>Survey</span><input id='f{uid}' type='range' min='0' max='100' value='100' aria-label='Fade between the survey and your image'><span>Your image</span></div>
  <div class='bk-r'><button id='bk{uid}'>Blink</button><button id='hf{uid}'>Half and half</button></div>
  {diff_html}
  <div class='bk-l'>Is it already visible in the surveys?</div>
  <table>{rows}</table>
  <details><summary>What the numbers mean</summary>Contrast inside the dashed ring (stars covered), in units of the
   sky noise: {SEEN:g} or more clearly visible, {FAINT:g} to {SEEN:g} faint, below {FAINT:g} not seen.
   Your image covers {100 * view['coverage']:.0f}% of this {fov:.1f}' field.
   {("Enlarged x" + str(view["up"]) + ": your full-resolution pixels and the surveys, clamped cubic (smoother, no new "
     "detail, no sharpening, no AI, no rings round stars).") if view.get("up") else ""}
   Difference: bright means more light in your image, dark more in the survey (a guide for the eye, not a measurement).</details>
 </div>
</div>
<script>
(function(){{
 const D = {data}, $ = (k) => document.getElementById(k + '{uid}');
 const b = $('b'), t = $('t'), s = $('s'), f = $('f'), lab = $('l'), bk = $('bk'), dsel = $('d'), dv = $('dv');
 let timer = null, diff = false;
 const st = D.s.map((x) => ({{ src: x.u[0].startsWith('data:') ? x.u[0] : null, bad: false, job: null }}));
 const name = (i) => D.s[i] ? D.s[i].l : 'no survey';
 // a picture from the survey server: the first address, then the second machine
 function load(i) {{ const x = st[i]; if (!x || x.src) return Promise.resolve(); if (x.job) return x.job;
  x.bad = false; x.job = new Promise((done) => {{ let k = 0; const go = () => {{ const im = new Image(); let over = false;
    const end = (ok) => {{ if (over) return; over = true; clearTimeout(late); if (ok) {{ x.src = im.src; x.job = null; done(); }} else if (++k < D.s[i].u.length) go(); else {{ x.bad = true; x.job = null; done(); }} note(); }};
    const late = setTimeout(() => end(false), 45000); im.onload = () => end(true); im.onerror = () => end(false); im.src = D.s[i].u[k]; }}; go(); }});
  return x.job; }}
 function note() {{ if (!b.isConnected) return; const n = st.filter((x) => x.src).length; $('n').textContent = n < st.length ? n + ' of ' + st.length + ' loaded' : st.length + ' loaded';
  [...s.options].forEach((o, i) => {{ o.textContent = name(i) + (st[i].src ? '' : st[i].bad ? ' (no answer)' : ' (loading)'); }}); show(); }}
 function show() {{
  if (diff) {{ b.src = D.d[+dsel.value]; t.style.opacity = 0; lab.textContent = dsel.options[dsel.selectedIndex].text; return; }}
  const i = +s.value || 0, x = st[i], v = +f.value;
  if (x && x.src) {{ if (b.src !== x.src) b.src = x.src; b.style.visibility = ''; }} else b.style.visibility = 'hidden';
  $('w').textContent = !x ? 'No survey covers this field' : x.src ? '' : x.bad ? 'The survey server did not answer. Choose it again to retry.' : 'Loading ' + name(i) + ' from the survey server...';
  if (!t.src) t.src = D.mine; t.style.opacity = v / 100;
  lab.textContent = v >= 100 ? 'Your image' : v <= 0 ? name(i) : 'Your image ' + v + '% over ' + name(i);
 }}
 const stop = () => {{ if (timer) {{ clearInterval(timer); timer = null; bk.textContent = 'Blink'; }} }};
 const undiff = () => {{ if (diff) {{ diff = false; dv.textContent = 'Show'; }} }};
 const pick = () => {{ undiff(); if (!timer && +f.value >= 100) f.value = 50; show(); load(+s.value).then(show); }};
 s.onchange = pick;
 const move = (d) => {{ if (!st.length) return; s.value = (+s.value + d + st.length) % st.length; pick(); }};
 $('pv').onclick = () => move(-1); $('nx').onclick = () => move(1);
 f.oninput = () => {{ stop(); undiff(); show(); }};
 $('hf').onclick = () => {{ stop(); undiff(); f.value = 50; show(); }};
 bk.onclick = () => {{ undiff(); if (timer) {{ stop(); f.value = 100; show(); return; }}
  bk.textContent = 'Stop blinking'; let on = true;
  timer = setInterval(() => {{ if (!b.isConnected) {{ clearInterval(timer); return; }} on = !on; f.value = on ? 100 : 0; show(); }}, 700); }};
 if (dv) dv.onclick = () => {{ stop(); diff = !diff; dv.textContent = diff ? 'Back' : 'Show'; show(); }};
 if (dsel) dsel.onchange = () => {{ if (diff) show(); }};
 note();
 const todo = st.map((x, i) => i).filter((i) => !st[i].src);      // the rest arrive behind, three at a time
 const next = () => {{ const i = todo.shift(); if (i === undefined || !b.isConnected) return; load(i).then(next); }};
 next(); next(); next();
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
