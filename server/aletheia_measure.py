"""
aletheia_measure: measures a nebula on your own plate-solved image (Session 24).

Click the nebula (or draw a circle round it), press Measure, and Aletheia finds:
  centre        the light-weighted centre of the nebula, as RA Dec (more exact than a click)
  size          major x minor diameter, in arcsec, at two levels:
                  outer: where the nebula fades into the noise (3 sigma above the background)
                  10% of peak: the usual catalogue convention for bright nebulae
  angle         position angle of the major axis, degrees east of north (0 to 180)
  colour        whether the nebula looks red (H-alpha, [N II]) or blue-green ([O III]) in your picture
  signal        how far above the noise it is (S/N of the whole nebula)

How: a cut-out around the click; stars removed with a median filter a few star widths wide (a star is
small, the nebula is not); the sky background fitted as a tilted plane on the cut-out's border; the nebula is
the connected patch above the noise that contains (or is nearest to) the click; its shape comes from the
moments of that patch (an ellipse with the same spread). If the patch reaches the cut-out's edge, the
cut-out is doubled and measured again.

These are measurements on a processed picture: a JPG's stretch changes where the faint edge falls, so the
outer size is a lower limit for faint outer haloes. Always "candidate", never a confirmed PN.
"""
import numpy as np

SIGMA = 3.0                 # outer level, in units of the smoothed background noise


def _star_width(cut):
    """Typical star diameter at half maximum (pixels), from the fainter three quarters of the stars."""
    import aletheia_upload as up
    from scipy import ndimage
    xy = up.find_stars(cut, nmax=300)
    d = cut - ndimage.median_filter(cut, size=15)      # each star against its own surroundings
    top = np.nanmax(cut)
    vals = []
    for x, y in xy[len(xy) // 4:]:
        ix, iy = int(round(x)), int(round(y))
        if not (7 <= ix < d.shape[1] - 7 and 7 <= iy < d.shape[0] - 7) or cut[iy, ix] >= 0.97 * top:
            continue
        box = d[iy - 7:iy + 8, ix - 7:ix + 8]
        pk = box[7, 7]
        if pk > 0:
            vals.append(2.0 * np.sqrt((box >= 0.5 * pk).sum() / np.pi))
    return float(np.median(vals)) if len(vals) >= 5 else 3.0


def _disk(r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def _without_stars(cut, fw, k):
    """Stars covered up (see star_discs); returns the picture with each disc filled."""
    mask, fill, _ = star_discs(cut, fw, k)
    return np.where(mask, fill, cut) if mask.any() else cut


def _median(img, k):
    """Median filter of size k. On a large picture (a whole image rather than a cut-out) it is done on a
    copy binned into blocks of a few pixels and then enlarged again: the same smooth background in a second
    instead of half a minute."""
    from scipy import ndimage
    if img.size <= 400000 or k < 9:
        return ndimage.median_filter(img, size=k)
    b = max(2, k // 5)
    H, W = img.shape
    Hb, Wb = H // b, W // b
    blocks = np.median(img[:Hb * b, :Wb * b].reshape(Hb, b, Wb, b).transpose(0, 2, 1, 3).reshape(Hb, Wb, -1), axis=2)
    small = ndimage.median_filter(blocks, size=max(3, int(round(k / b)) | 1))
    big = ndimage.zoom(small, (H / Hb, W / Wb), order=1)
    out = np.empty_like(np.asarray(img, float))
    out[:big.shape[0], :big.shape[1]] = big[:H, :W]
    if big.shape[0] < H:
        out[big.shape[0]:, :] = out[big.shape[0] - 1, :]
    if big.shape[1] < W:
        out[:, big.shape[1]:] = out[:, big.shape[1] - 1:big.shape[1]]
    return out


def star_discs(cut, fw, k, nmax=600):
    """Stars found and covered, so bright stars and their glow do not join onto the nebula (Session 24;
    shared with the star-removal view, Session 26). Returns (mask, fill, [(x, y, r)]).
    Each star's disc reaches as far as its light keeps fading outwards. On empty sky this follows the whole
    glow of a bright star; on top of the nebula it is followed in a copy with the smooth light taken out, so
    the nebula's own light never counts as star glow. The disc is filled with the darker part of the ring
    just outside it: a star on the nebula's edge is filled with sky on its outer side."""
    import aletheia_upload as up
    top = cut - _median(cut, k)
    s = 1.4826 * np.median(np.abs(top - np.median(top))) or 1e-6
    floor = float(np.median(cut))
    raw_s = 1.4826 * np.median(np.abs(cut - floor)) or 1e-6
    # the nebula's own zone: where light smoothed over a box wider than any star's glow is above a quarter of
    # its peak; stars there are covered only at their core, and never followed outwards
    wide = _median(cut, 2 * k + 1)
    zone = (wide - floor) > 0.25 * max(float(wide.max() - floor), 1e-6)
    mask = np.zeros(cut.shape, bool)
    fill = np.array(cut, float)
    gy, gx = np.mgrid[0:cut.shape[0], 0:cut.shape[1]]
    rmax = int(max(12, 8 * fw))
    sat = 0.97 * float(np.max(cut))
    discs = []
    for x, y in up.find_stars(cut, nmax=nmax):
        ix, iy = int(round(x)), int(round(y))
        if top[iy, ix] < 5 * s:
            continue
        y0, y1, x0, x1 = max(0, iy - rmax), iy + rmax + 1, max(0, ix - rmax), ix + rmax + 1
        d = np.hypot(gx[y0:y1, x0:x1] - x, gy[y0:y1, x0:x1] - y)
        # a star is a point standing far above everything around it. A bright rim of the nebula is not: the
        # ring around it holds both nebula and sky, so its spread is as large as the rim's own contrast.
        near = cut[y0:y1, x0:x1][(d >= 1.5 * fw) & (d < 2.5 * fw)]
        if near.size:
            q25, q50, q75 = np.percentile(near, [25, 50, 75])
            if cut[iy, ix] - q50 < 3 * (q75 - q25) + 3 * raw_s:
                continue
        prof = cut[y0:y1, x0:x1]
        r, prev = fw, None
        # inside the nebula: core only; but a near-saturated star is always followed out (its own big glow
        # can lift the smoothed light around it enough to look like a nebula zone)
        in_zone = zone[iy, ix] and cut[iy, ix] < 0.85 * sat / 0.97
        steps = [] if in_zone else np.arange(max(2.0, fw / 2), rmax, 2.0)
        for rr in steps:
            ring = prof[(d >= rr) & (d < rr + 2)]
            if ring.size < 6:
                break
            # the darker part of each ring: on a star at the nebula's edge this follows the star's glow on
            # its sky side; inside the nebula it levels off at the nebula's brightness and stops there
            p = float(np.percentile(ring, 30))
            if p >= sat:                     # still on the flat, burnt-out core of a bright star: keep going
                prev, r = p, rr + 2.0
                continue
            if p < floor + 2 * raw_s or (prev is not None and p > prev - 0.3 * raw_s):
                r = rr + 2.0
                break
            prev, r = p, rr + 2.0
        r = max(r, 0.8 * fw)
        disc = d <= r
        ring = cut[y0:y1, x0:x1][(d > r) & (d <= r + 4)]
        sub = fill[y0:y1, x0:x1]
        sub[disc] = np.percentile(ring, 30) if ring.size else floor
        mask[y0:y1, x0:x1] |= disc
        discs.append((float(x), float(y), float(r)))
    return mask, fill, discs


def _plane(img, border):
    """Background as a tilted plane fitted to the border pixels (twice, dropping outliers above 3 sigma)."""
    yy, xx = np.nonzero(border)
    z = img[yy, xx].astype(float)
    keep = np.ones(len(z), bool)
    A = np.c_[np.ones(len(z)), xx, yy]
    coef = np.array([np.median(z), 0.0, 0.0])
    for _ in range(3):
        coef, *_ = np.linalg.lstsq(A[keep], z[keep], rcond=None)
        r = z - A @ coef
        s = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) or 1e-6
        keep = np.abs(r) < 3 * s
    gy, gx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    return coef[0] + coef[1] * gx + coef[2] * gy


def _ellipse(mask):
    """(cx, cy, a, b, angle_rad) of the ellipse with the same spread as a filled patch: a, b are semi-axes."""
    yy, xx = np.nonzero(mask)
    cx, cy = xx.mean(), yy.mean()
    cov = np.cov(np.vstack([xx - cx, yy - cy])) if len(xx) > 2 else np.eye(2) * 0.25
    ev, vec = np.linalg.eigh(cov)
    ev = np.clip(ev, 1e-6, None)
    a, b = 2.0 * np.sqrt(ev[1]), 2.0 * np.sqrt(ev[0])     # a filled ellipse has variance (semi-axis)^2 / 4
    return cx, cy, a, b, float(np.arctan2(vec[1, 1], vec[0, 1]))


def _ray_outline(img, cx, cy, level, n=180):
    """Filled outline of the region around (cx, cy) above level, traced along n rays; rays that run on into a
    star or its glow touching the nebula are cut back to the fitted outline."""
    from matplotlib.path import Path as MPath
    H, W = img.shape
    rmax = np.hypot(H, W)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    steps = np.arange(0, rmax, 0.5)
    rad = np.zeros(n)
    for i, t in enumerate(ang):
        xs, ys = cx + steps * np.cos(t), cy + steps * np.sin(t)
        ok = (xs >= 0) & (xs <= W - 1) & (ys >= 0) & (ys <= H - 1)
        v = img[np.round(ys[ok]).astype(int), np.round(xs[ok]).astype(int)]
        # the edge is where the light stays below the level for 3 pixels (a single noise dip does not count)
        low = np.convolve((v < level).astype(float), np.ones(6), "valid") >= 6
        first = np.nonzero(low)[0]
        rad[i] = steps[ok][first[0]] if first.size else steps[ok][-1]
    # a smooth outline (an off-centre ellipse, i.e. harmonics up to 2) is fitted to the ray lengths, leaving
    # out rays much longer than it, three times over; the left-out rays take the fitted length
    X = np.c_[np.ones(n), np.cos(ang), np.sin(ang), np.cos(2 * ang), np.sin(2 * ang)]
    keep = rad <= 1.25 * np.median(rad)
    model = np.full(n, np.median(rad))
    for _ in range(3):
        if keep.sum() < 12:
            break
        coef, *_ = np.linalg.lstsq(X[keep], rad[keep], rcond=None)
        model = np.clip(X @ coef, 1.0, None)
        keep = (rad <= 1.2 * model) & (rad >= 0.7 * model)
    rad = np.where(keep, rad, model)
    poly = MPath(np.c_[cx + rad * np.cos(ang), cy + rad * np.sin(ang)])
    gy, gx = np.mgrid[0:H, 0:W]
    return poly.contains_points(np.c_[gx.ravel(), gy.ravel()]).reshape(H, W)


def measure(sol, ra, dec, radius_arcmin=None):
    """Measures the nebula at (ra, dec) on a solved image (dict from aletheia_upload.plate_solve).
    radius_arcmin: optional search radius (the circle you drew). Returns a dict, or raises ValueError with
    a plain explanation when no nebula stands out there."""
    from scipy import ndimage
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    disp = np.asarray(sol["disp"], float)
    H, W = disp.shape
    px, py = sol["to_pixel"](ra, dec)
    px, py = float(np.atleast_1d(px)[0]), float(np.atleast_1d(py)[0])
    if not (0 <= px < W and 0 <= py < H):
        raise ValueError("that position is outside your picture")
    scale = float(sol["scale"])                     # arcsec per display pixel
    # a big nebula filling the picture (Session 27b): the cut-out may grow to the whole picture when you
    # drew a circle that large
    cap = int(max(450, max(H, W) // 2 + 2))
    half = int(np.clip((radius_arcmin * 60.0 / scale * 1.6) if radius_arcmin else 120, 40, cap))
    for attempt in range(3):
        x0, x1 = max(0, int(px) - half), min(W, int(px) + half + 1)
        y0, y1 = max(0, int(py) - half), min(H, int(py) + half + 1)
        cut = disp[y0:y1, x0:x1]
        fw = _star_width(cut)
        k = int(np.clip(round(2.5 * fw), 5, 31)) | 1
        smooth = ndimage.gaussian_filter(ndimage.median_filter(_without_stars(cut, fw, k), size=k), 1.0)
        bw = max(4, int(0.12 * min(cut.shape)))
        border = np.zeros(cut.shape, bool)
        border[:bw, :] = border[-bw:, :] = border[:, :bw] = border[:, -bw:] = True
        resid = smooth - _plane(smooth, border)
        noise = 1.4826 * np.median(np.abs(resid[border] - np.median(resid[border]))) or 1e-6
        raw = cut - _plane(cut, border)
        raw_noise = 1.4826 * np.median(np.abs(raw[border] - np.median(raw[border]))) or 1e-6
        above = ndimage.binary_opening(resid > SIGMA * noise, structure=_disk(max(1, int(fw / 2))))   # no thin bridges
        lab, n = ndimage.label(above)
        cxp, cyp = px - x0, py - y0
        comp = lab[int(np.clip(round(cyp), 0, cut.shape[0] - 1)), int(np.clip(round(cxp), 0, cut.shape[1] - 1))]
        if comp == 0 and n:   # the click is just outside the patch: the nearest patch within a few star widths
            dist = ndimage.distance_transform_edt(lab == 0, return_indices=True)[1]
            iy, ix = dist[:, int(np.clip(round(cyp), 0, cut.shape[0] - 1)), int(np.clip(round(cxp), 0, cut.shape[1] - 1))]
            if np.hypot(ix - cxp, iy - cyp) <= max(6.0, 3 * fw):
                comp = lab[iy, ix]
        if comp == 0:
            raise ValueError(f"no nebula stands out at that position (nothing {SIGMA:.0f} sigma above the "
                             "background after removing stars): click on the nebula itself, or draw a circle round it")
        patch = lab == comp
        if patch.sum() < max(12, 2 * fw * fw):
            raise ValueError("only a star-sized speck stands out there, not an extended nebula")
        edge = patch[0, :].any() or patch[-1, :].any() or patch[:, 0].any() or patch[:, -1].any()
        if edge and attempt < 2 and half < cap:
            half = min(cap, half * 2)
            continue
        break
    gy, gx = np.mgrid[0:cut.shape[0], 0:cut.shape[1]]
    peak = float(np.percentile(resid[patch], 99))   # not the single brightest pixel (a leftover star)
    # the bright body (above 10% of the peak) gives the centre; it is never reached by star glow
    p10 = patch & (resid > 0.1 * peak)
    lab10, _ = ndimage.label(p10)
    c10 = np.bincount(lab10[lab10 > 0], weights=resid[lab10 > 0]).argmax() if (lab10 > 0).any() else 0
    body = (lab10 == c10) if c10 else patch
    wts = np.clip(resid, 0, None) * body
    mx, my = (gx * wts).sum() / wts.sum() + x0, (gy * wts).sum() / wts.sum() + y0
    # outlines found along 180 rays from the centre, each stopping where the light falls below the level;
    # a ray that runs into a star's glow is much longer than its neighbours and is replaced by their median
    outer = _ray_outline(resid, mx - x0, my - y0, SIGMA * noise)
    patch = outer & patch if (outer & patch).sum() > 0.5 * outer.sum() else outer
    lvl = max(0.1 * peak, SIGMA * noise)
    traced = _ray_outline(resid, mx - x0, my - y0, lvl) & patch
    labi, _ = ndimage.label((resid > lvl) & patch)
    ci = labi[int(np.clip(round(my - y0), 0, cut.shape[0] - 1)), int(np.clip(round(mx - x0), 0, cut.shape[1] - 1))]
    inner = labi == ci if ci else traced
    # the patch itself gives the truest shape, unless star glow has joined it (then it is clearly larger
    # than the traced outline, whose rays into the glow were cut back)
    if not ci or inner.sum() > 1.3 * max(traced.sum(), 1):
        inner = traced
    _, _, a, b, ang_o = _ellipse(patch)
    # the angle comes from the bright body (10% of peak): the faint outer edge is too easily bent by noise
    a10, b10, ang = _ellipse(inner)[2:5] if inner.sum() > 5 else (a, b, ang_o)
    # a bright star inside the outline, away from the centre (so not the central star): its glow may have
    # stretched the outline on that side
    import aletheia_upload as up
    top = cut - ndimage.median_filter(cut, size=k)
    ts = 1.4826 * np.median(np.abs(top - np.median(top))) or 1e-6
    glow_star = any(patch[int(round(y)), int(round(x))] and top[int(round(y)), int(round(x))] > 15 * ts
                    and np.hypot(x - (mx - x0), y - (my - y0)) > 0.5 * b10 for x, y in up.find_stars(cut, nmax=200))
    to_world = sol["to_world"]
    (rc,), (dc,) = [np.atleast_1d(v) for v in to_world([mx], [my])]
    centre = SkyCoord(rc * u.deg, dc * u.deg)

    def axis_arcsec(length, angle):
        ex, ey = to_world([mx + length * np.cos(angle)], [my + length * np.sin(angle)])
        end = SkyCoord(float(np.atleast_1d(ex)[0]) * u.deg, float(np.atleast_1d(ey)[0]) * u.deg)
        return centre.separation(end).arcsec, end
    a10_as, end = axis_arcsec(a10, ang)
    b10_as, _ = axis_arcsec(b10, ang + np.pi / 2)
    a_as, _ = axis_arcsec(a, ang_o)
    b_as, _ = axis_arcsec(b, ang_o + np.pi / 2)
    pa = float(centre.position_angle(end).deg % 180.0)
    snr = float(np.clip(raw, 0, None)[patch].sum() / (raw_noise * np.sqrt(patch.sum())))
    colour = None
    rgb = sol.get("rgb")
    if rgb is not None:
        c = np.asarray(rgb, float)[y0:y1, x0:x1]
        rr, gg, bb = [float(np.median(c[..., i][patch]) - np.median(c[..., i][border])) for i in range(3)]
        tot = max(1e-6, rr + gg + bb)
        if rr > 0.45 * tot:
            colour = "red (H-alpha and [N II] light dominate)"
        elif (gg + bb) > 0.75 * tot:
            colour = "blue-green ([O III] light is strong)"
        else:
            colour = "mixed red and blue-green (both H-alpha and [O III])"
    return dict(ra=float(rc), dec=float(dc), centre=centre,
                major=2 * a_as, minor=2 * b_as, major10=2 * a10_as, minor10=2 * b10_as, pa=pa,
                snr=snr, colour=colour, offset=float(centre.separation(SkyCoord(ra * u.deg, dec * u.deg)).arcsec),
                ellipse=(mx, my, a10, b10, ang), box=(x0, x1, y0, y1), pixels=int(patch.sum()),
                patch=patch, star_width=fw, filter_px=k, scale=scale, glow_star=bool(glow_star))


def text_lines(m):
    """Plain description of a measurement (for the screen, dossier and report)."""
    from astropy.coordinates import Angle
    import astropy.units as u
    ra = Angle(m["ra"] * u.deg).to_string(u.hour, sep=":", precision=2, pad=True)
    dec = Angle(m["dec"] * u.deg).to_string(sep=":", precision=1, alwayssign=True, pad=True)
    lines = [f"Centre (J2000): RA {ra}  Dec {dec}  ({m['offset']:.1f}\" from your click)",
             f"Size, outer ({SIGMA:.0f} sigma): {m['major']:.1f}\" x {m['minor']:.1f}\"",
             f"Size, 10% of peak: {m['major10']:.1f}\" x {m['minor10']:.1f}\"",
             f"Position angle of the major axis: {m['pa']:.0f} deg (east of north)",
             f"Signal: S/N about {m['snr']:.0f} for the whole nebula"]
    if m.get("colour"):
        lines.append(f"Colour in your picture: {m['colour']}")
    if m.get("glow_star"):
        lines.append("Note: a bright star lies on the nebula's outline; its glow may have enlarged the size on "
                     "that side (check the outline in the picture)")
    if m["major"] < 1.3 * m["minor"]:
        lines.append("Shape: nearly round (axis ratio "
                     f"{m['major'] / max(m['minor'], 1e-6):.2f}), so the angle is not well defined")
    return lines


def picture(sol, m, size_px=420):
    """PNG of the cut-out with the measured outline, ellipse and centre."""
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    x0, x1, y0, y1 = m["box"]
    rgb = sol.get("rgb")
    cut = (np.asarray(rgb)[y0:y1, x0:x1] if rgb is not None else np.asarray(sol["disp"])[y0:y1, x0:x1])
    fig = plt.figure(figsize=(size_px / 100, size_px / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    if rgb is None:
        lo, hi = np.percentile(cut, [5, 99.7])
        ax.imshow(np.clip((cut - lo) / (hi - lo + 1e-9), 0, 1), cmap="gray", origin="lower")
    else:
        ax.imshow(cut, origin="lower")
    ax.contour(m["patch"].astype(float), levels=[0.5], colors=["#E8A33D"], linewidths=0.8)
    mx, my, a, b, ang = m["ellipse"]
    ax.add_patch(Ellipse((mx - x0, my - y0), 2 * a, 2 * b, angle=np.degrees(ang), fill=False, color="#E8A33D", lw=1.2))
    ax.plot([mx - x0], [my - y0], "+", color="#E8A33D", ms=10)
    ax.set_axis_off()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="black")
    plt.close(fig)
    return buf.getvalue()
