"""
aletheia_smudge: finds small, isolated, roundish glows in a solved image (Session 37)

The kind of object a planetary nebula candidate hunter looks for: a faint smudge, often blue-green ([O III]),
that stands on its own instead of being a bright patch inside wider nebulosity, and is not a star halo, an edge
or a trail.

Steps
1. Stars are removed (aletheia_starless, the same method as "Stars and emission").
2. The emission map: on a colour picture the blue-green ([O III]-like) light left after the red is matched out
   on the stars, plus the red map; on a mono picture the starless grey.
3. The large-scale glow (wide nebulosity, gradients) is modelled with a wide median and taken away.
4. Glows are found at several sizes (about 8" to 6') by smoothing and thresholding against the noise.
5. Each glow is measured: signal to noise, size, roundness, colour, and ISOLATION, i.e. how faint the
   surroundings are in a ring around it, in both the blue-green and the red maps, compared with the glow.
6. Glows on a bright star's halo, at the image edge, or very long and thin are dropped.
7. A score from 0 to 1 combines these. Every number behind the score is kept, so the flag can be checked.

Pixel convention: display arrays, row 0 at the top. sol["to_world"](x, H-1-row) gives RA, Dec.
"""
import numpy as np

SCALES_ARCSEC = (8, 16, 32, 64, 128, 256)   # glow sizes searched (roughly the radius)
MIN_SNR = 4.0
MAX_CANDIDATES = 12


def _mad(x):
    x = x[np.isfinite(x)]
    if not x.size:
        return 1e-9
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) or 1e-9


def _wide_background(img, size_px):
    """Median over size_px, done on a reduced copy (fast), then smoothed back to full size."""
    from scipy import ndimage
    f = max(1, int(size_px // 16))
    small = img[: img.shape[0] // f * f, : img.shape[1] // f * f]
    small = small.reshape(small.shape[0] // f, f, small.shape[1] // f, f).mean(axis=(1, 3))
    k = max(3, int(size_px / f) | 1)
    bg = ndimage.median_filter(small, size=k, mode="reflect")
    bg = ndimage.zoom(bg, (img.shape[0] / bg.shape[0], img.shape[1] / bg.shape[1]), order=1)
    bg = bg[: img.shape[0], : img.shape[1]]
    if bg.shape != img.shape:
        bg = np.pad(bg, ((0, img.shape[0] - bg.shape[0]), (0, img.shape[1] - bg.shape[1])), mode="edge")
    return ndimage.gaussian_filter(bg, max(1.0, f))


def maps(sol, res=None):
    """(work map, red map or None, blue-green map or None, starless result)."""
    import aletheia_starless as sl
    res = res or sl.prepare(sol)
    ch = [np.asarray(c, float) for c in res["channels"]]
    if res.get("colour") and len(ch) == 3:
        ratio, _n = sl.star_ratio(res["original"], res["discs"], res["fw"])
        if not np.isfinite(ratio) or ratio <= 0:
            ratio = 1.0
        red, teal = sl.emission_maps(ch, ratio)
        return teal, red, teal, res
    return ch[0], None, None, res


def _moments(mask, w):
    yy, xx = np.nonzero(mask)
    if xx.size < 3:
        return 1.0
    ww = np.clip(w[yy, xx], 1e-12, None)
    cx, cy = np.average(xx, weights=ww), np.average(yy, weights=ww)
    cov = np.cov(np.vstack([xx - cx, yy - cy]), aweights=ww)
    ev = np.sort(np.linalg.eigvalsh(cov))
    return float(np.sqrt(max(ev[0], 1e-9) / max(ev[1], 1e-9)))   # 1 round, 0 a line


def _ring(shape, cx, cy, r0, r1):
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    rr = np.hypot(xx - cx, yy - cy)
    return (rr >= r0) & (rr < r1), rr


def find(sol, res=None, progress=None):
    """Returns (candidates, info). Each candidate: x, y (display pixels), ra, dec, radius_arcsec, snr,
    roundness, colour (blue-green share, None for mono), isolation, red_around, score, reasons."""
    from scipy import ndimage
    say = progress or (lambda m: None)
    say("removing stars")
    work, red, teal, res = maps(sol, res)
    H, W = work.shape
    scale = float(sol["scale"])                         # arcsec per display pixel
    wide_px = max(48.0, min(H, W) / 5.0, 2.5 * max(SCALES_ARCSEC) / scale)
    say("modelling the wide glow")
    bg = _wide_background(work, wide_px)
    D = work - bg
    redD = red - _wide_background(red, wide_px) if red is not None else None
    sig_pix = _mad(D)
    grey_orig = np.asarray(sol["disp"], float)
    sat = grey_orig >= np.nanpercentile(grey_orig, 99.95)
    halos = res.get("halos") or []
    found = []
    # search the blue-green map and, on colour pictures, the red map too (an H-alpha-only PN is still wanted)
    for which, M in (("bg", D),) + ((("red", redD),) if redD is not None else ()):
        for s_arc in SCALES_ARCSEC:
            s = s_arc / scale
            if s < 1.0 or s > min(H, W) / 6:
                continue
            smm = ndimage.gaussian_filter(M, s / 2.0)
            sig = _mad(smm)
            det = smm > MIN_SNR * sig
            lab, n = ndimage.label(det)
            if n == 0:
                continue
            for k, sl_ in enumerate(ndimage.find_objects(lab), 1):
                m = lab[sl_] == k
                area = int(m.sum())
                if area < max(6, 0.5 * np.pi * (s / 2) ** 2):
                    continue
                yy, xx = np.nonzero(m)
                vals = smm[sl_][m]
                wts = np.clip(vals, 1e-12, None)
                cy = float(np.average(yy + sl_[0].start, weights=wts))
                cx = float(np.average(xx + sl_[1].start, weights=wts))
                r = float(np.sqrt(area / np.pi))
                found.append(dict(x=cx, y=cy, r=r, peak=float(vals.max() / sig), scale=s_arc, map=which,
                                  mask_sl=sl_, mask=m, sm=smm, sig=sig))
    say(f"{len(found)} glows found, measuring")
    # one entry per place: keep the strongest scale
    found.sort(key=lambda f: -f["peak"])
    kept = []
    for f in found:
        if any(np.hypot(f["x"] - g["x"], f["y"] - g["y"]) < max(f["r"], g["r"]) for g in kept):
            continue
        kept.append(f)
    out = []
    for f in kept[: 80]:
        cx, cy, r = f["x"], f["y"], max(f["r"], 2.0)
        why = []
        edge = min(cx, cy, W - 1 - cx, H - 1 - cy)
        if edge < 1.5 * r or edge < 0.02 * min(H, W):
            continue                                   # touches the edge: gradients and stacking borders
        round_ = _moments(f["mask"], f["sm"][f["mask_sl"]])
        if round_ < 0.25:
            continue                                   # long and thin: trail, filament or edge of a cloud
        if any(np.hypot(cx - hx, cy - hy) < hr + 0.5 * r for hx, hy, hr in halos):
            continue                                   # on a bright star's halo
        yy, xx = np.ogrid[:H, :W]
        rr = np.hypot(xx - cx, yy - cy)
        inside = rr <= r
        if sat[inside].mean() > 0.02:
            continue                                   # a burnt-out star in the middle
        ring, _ = _ring((H, W), cx, cy, 1.6 * r, 3.5 * r)
        M = D if f["map"] == "bg" else redD
        sigM = _mad(M)
        level_in = float(np.mean(M[inside]))
        if level_in <= 0:
            continue
        medM = ndimage.gaussian_filter(M, max(1.0, r / 3))
        around = float(np.median(medM[ring]))
        busy = float(np.mean(medM[ring] > 0.5 * level_in))     # share of the ring nearly as bright as the glow
        # isolation: the ring around it is dark and empty compared with the glow itself
        iso = float(np.clip(1.0 - max(around, 0.0) / (level_in + 1e-12) - busy, 0.0, 1.0))
        snr = float(level_in / (sigM / np.sqrt(max(1, inside.sum())))) if sigM > 0 else 0.0
        snr = min(snr, f["peak"] * 3)
        colour = red_around = None
        if teal is not None and redD is not None:
            t_in = float(np.mean(teal[inside] - np.median(teal)))
            r_in = float(np.mean(redD[inside]))
            colour = float(np.clip(t_in / (abs(t_in) + abs(r_in) + 1e-12), 0, 1))
            r_ring = float(np.median((red - np.median(red))[ring]))
            red_around = float(np.clip(r_ring / (abs(t_in) + abs(r_in) + 1e-12), -1, 3))
            if colour > 0.6:
                why.append("blue-green ([O III]-like)")
            if red_around > 0.6:
                why.append("bright red nebulosity around it")
                iso *= 0.5
        if f["map"] == "red":
            why.append("found in the red (H-alpha-like) light")
        if iso > 0.7:
            why.append("isolated")
        elif iso < 0.4:
            why.append("part of wider nebulosity")
        if round_ > 0.7:
            why.append("roundish")
        size = 2 * r * scale
        s_snr = float(np.clip((snr - MIN_SNR) / 20.0, 0, 1))
        s_size = 1.0 if 10 <= size <= 600 else 0.4
        s_col = colour if colour is not None else 0.5
        score = round(float(0.25 * s_snr + 0.30 * iso + 0.20 * round_ + 0.20 * s_col + 0.05 * s_size), 3)
        ra, dec = sol["to_world"](np.array([cx]), np.array([(H - 1) - cy]))
        out.append(dict(x=round(cx, 1), y=round(cy, 1), ra=float(np.ravel(ra)[0]), dec=float(np.ravel(dec)[0]),
                        radius_arcsec=round(r * scale, 1), diameter_arcsec=round(size, 1), snr=round(snr, 1),
                        roundness=round(round_, 2), colour=None if colour is None else round(colour, 2),
                        isolation=round(iso, 2), red_around=None if red_around is None else round(red_around, 2),
                        score=score, reasons=why))
    out.sort(key=lambda c: -c["score"])
    info = dict(n_glows=len(found), n_places=len(kept), colour=bool(teal is not None), noise=sig_pix,
                wide_px=round(wide_px), scale=scale)
    return out[:MAX_CANDIDATES], info


def picture_png(sol, cands, title="", max_px=1400):
    """The reduced image with every candidate ringed and numbered."""
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    img = sol.get("rgb")
    if img is None:
        g = np.asarray(sol["disp"], float)
        lo, hi = np.nanpercentile(g, [1, 99.7])
        img = np.clip((g - lo) / (hi - lo + 1e-12), 0, 1)
    H, W = np.asarray(sol["disp"]).shape
    fig = plt.figure(figsize=(10, 10 * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, cmap="gray" if np.ndim(img) == 2 else None)
    for n, c in enumerate(cands, 1):
        rr = max(8, 1.6 * c["radius_arcsec"] / sol["scale"])
        ax.add_patch(Circle((c["x"], c["y"]), rr, fill=False, ec="#E2A23B", lw=1.4))
        ax.text(c["x"] + rr, c["y"] - rr, str(n), color="#E2A23B", fontsize=11, weight="bold")
    ax.set_axis_off()
    if title:
        ax.text(0.01, 0.99, title, transform=ax.transAxes, color="white", fontsize=9, va="top")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=max(60, int(max_px / 10)))
    plt.close(fig)
    return buf.getvalue()


def crop_png(sol, c, half_arcsec=None):
    """A close-up of one candidate (original picture), 4x its size, at least 2'."""
    import io
    from PIL import Image
    H, W = np.asarray(sol["disp"]).shape
    half = max(60.0, 4 * c["radius_arcsec"]) if half_arcsec is None else half_arcsec
    h = int(max(16, half / sol["scale"]))
    x0, x1 = int(max(0, c["x"] - h)), int(min(W, c["x"] + h))
    y0, y1 = int(max(0, c["y"] - h)), int(min(H, c["y"] + h))
    img = sol.get("rgb")
    if img is None:
        g = np.asarray(sol["disp"], float)[y0:y1, x0:x1]
        lo, hi = np.nanpercentile(g, [1, 99.5])
        arr = (np.clip((g - lo) / (hi - lo + 1e-12), 0, 1) * 255).astype(np.uint8)
    else:
        arr = np.asarray(img)[y0:y1, x0:x1]
    im = Image.fromarray(arr)
    im = im.resize((400, int(400 * im.height / max(1, im.width))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()
