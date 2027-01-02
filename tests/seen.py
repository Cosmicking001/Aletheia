"""
"Is it really there?" test (Session 55): a made-up sky seen by two telescopes. A real shell must be seen, a mark that is
only in your picture must never be called seen, "missing" may only be said when the survey shows the other glows, and a
survey that is too shallow must give no opinion.

    python3 tests/seen.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import aletheia_seen as se  # noqa: E402

fails = []


def check(ok, what):
    print(("  ok    " if ok else "  FAIL  ") + what)
    if not ok:
        fails.append(what)


def sky(rng, n, px, d, stars, cloud):
    """(points, diffuse light without the find, the find) on one grid of n pixels."""
    pts = np.zeros((n, n))
    for x, y, f in stars:
        pts[int(y * n), int(x * n)] += f
    diff = np.zeros((n, n))
    yy, xx = np.mgrid[:n, :n] / n
    for x, y, s, f in cloud:
        diff += f * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 2 / s ** 2)
    yy, xx = np.mgrid[:n, :n]
    r, R = np.hypot(xx - (n - 1) / 2, yy - (n - 1) / 2) * px, d / 2
    sh = np.sqrt(np.clip(R * R - r * r, 0, None)) - np.sqrt(np.clip((.75 * R) ** 2 - r * r, 0, None))
    return pts, diff, sh / max(sh.max(), 1e-9)


def scope(pts, diff, star_px, noise, rng):
    s = star_px / 2.355
    return ndimage.gaussian_filter(pts, s) * 2 * np.pi * s * s + ndimage.gaussian_filter(diff, s) + 100 + rng.normal(0, noise, pts.shape)


count = {k: {} for k in ("real, deep survey", "only in yours, no clouds", "only in yours, clouds in both", "real but too faint for the survey", "stars only")}
trials = 40
for t in range(trials):
    rng = np.random.default_rng(t)
    d, star = float(rng.choice([12, 20, 35, 60, 120])), float(rng.choice([1.3, 2.8]))
    fov, n = se.grid(d, star)
    px = fov * 60 / n
    m = int(rng.integers(60, 400))
    stars = list(zip(rng.random(m), rng.random(m), 15 * rng.pareto(1.2, m) + 8))
    wide = d / (fov * 60)
    cloud = [(rng.random(), rng.random(), wide * rng.uniform(.4, 1.1), 14 * rng.uniform(.6, 1.6)) for _ in range(9)]
    cloud = [c for c in cloud if np.hypot(c[0] - .5, c[1] - .5) > 3.2 * wide]
    for name in count:
        cl = cloud if "clouds in" in name else []
        pts, diff, sh = sky(rng, n, px, d, stars, cl)
        his = scope(pts, diff + sh * {"real, deep survey": 6, "real but too faint for the survey": .25}.get(name, 0), star / px, 2.0, rng)
        mine = scope(pts * 1.5, diff * 2 + sh * (0 if name == "stars only" else 14), 3.0 / px, 1.5, rng)
        res = se.judge(his, mine, fov, d, star, 3.0)["result"]
        count[name][res] = count[name].get(res, 0) + 1
for k, v in count.items():
    print("   ", k, v)
c = count
check(c["real, deep survey"].get("seen", 0) >= .9 * trials, "a real shell is seen")
check(c["real, deep survey"].get("missing", 0) == 0, "a real shell is never called missing")
check(c["only in yours, no clouds"].get("seen", 0) + c["stars only"].get("seen", 0) <= .03 * 2 * trials, "a mark of one picture, or plain stars, are not called seen")
check(c["only in yours, no clouds"].get("missing", 0) + c["real but too faint for the survey"].get("missing", 0) <= .03 * 2 * trials, "without other glows to compare, no suspicion is raised")
check(c["only in yours, clouds in both"].get("seen", 0) <= .05 * trials, "a mark among real clouds is not called seen")
check(c["only in yours, clouds in both"].get("missing", 0) >= .4 * trials, "a mark among real clouds is often recognised")

R = lambda f, r, s=9: dict(key=f, name=f, family=f, result=r, sigma=s)
check(se.verdict([R("A", "seen"), R("A", "seen"), R("B", "none")])[1] == "one", "two filters of one survey count once")
check(se.verdict([R("A", "seen"), R("B", "seen")])[1] == "real" and se.verdict([R("A", "missing"), R("B", "seen")])[1] == "one", "a survey that sees it outweighs one that does not")
check(se.verdict([R("A", "none")])[1] == "open" and "shallow" in se.verdict([R("A", "none")])[0], "not seen is no verdict")
check("did not answer" in se.verdict([R("A", "no answer")])[0], "no answer is told as such")
q = dict(n=1, ra=10.0, dec=5.0, diameter_arcsec=40.0, light="[O III]", rgb=[1, 2, 3])
check({s[0] for s in se.choose(q)} == {"nsns_oiii", "ps_g", "decaps_g", "dss2_blue", "iphas_ha", "vphas_ha"}, "an [O III] glow is looked for in [O III] and blue-green filters")
check("nsns_oiii" not in [s[0] for s in se.choose(dict(q, diameter_arcsec=20.0))], "a 20 arcsec find is too small for NSNS")


def broken(*a):
    raise OSError("timed out")


seen = []
se.check_all([dict(q, n=i) for i in range(5)], None, 3.0, fetcher=broken, done=lambda w: seen.append(w["seen"]["level"]))
check(seen == ["open"] * 5, "surveys that do not answer leave every find with an honest word")
yy, xx = np.mgrid[:200, :200]
rng = np.random.default_rng(1)
halo = 40000 / (1 + (np.hypot(xx - 99.5, yy - 99.5) / .6) ** 2) ** 1.5 + rng.normal(0, 2, (200, 200))
check(se.judge(halo, None, 14 * 40 / 60, 40.0, 1.4)["result"] == "star", "a bright star with its halo is told as a star")
knot = sum(f * np.exp(-((xx - 99.5 - x) ** 2 + (yy - 99.5 - y) ** 2) / 2 / 1.0 ** 2) for x, y, f in ((3, 2, 9000), (-4, -3, 3000), (1, -5, 2000), (-5, 4, 1500))) + rng.normal(0, 2, (200, 200))
check(se.judge(knot, None, 14 * 21 / 60, 21.0, 1.4)["result"] == "star", "a tight knot of stars is told as stars")
neb = 300 * (np.hypot(xx - 99.5, (yy - 99.5) * 1.2) < 6) * (1 + .5 * np.sin(xx)) + rng.normal(0, 2, (200, 200))
check(se.judge(ndimage.gaussian_filter(neb, .6), None, 14 * 21 / 60, 21.0, 1.2)["result"] == "seen", "a small bright nebula with sharp edges is not called a star")
dot = 300 * np.exp(-(np.hypot(xx - 99.5, yy - 99.5) / 5.5) ** 2 / 2) + np.random.default_rng(1).normal(0, 2, (200, 200))
check(se.judge(dot, None, 14 * 12 / 60, 12.0, 3.0)["result"] == "seen", "a tiny nebula in a blurred survey is not called a star")
S = lambda key, res, s=50: dict(key=key, name=key, family=key.split("_")[0], result=res, sigma=s)
v = lambda d, *rows: se.verdict(list(rows), d)[1]
check(v(21, S("ps_g", "star"), S("dss2_blue", "seen")) == "star", "DSS2 does not outvote a sharp survey that shows stars")
check(v(21, S("dss2_blue", "seen"), S("ps_r", "seen")) == "trace", "blurred surveys alone are no proof for a small find")
check(v(21, S("iphas_ha", "seen"), S("dss2_red", "seen")) == "real", "a sharp survey and DSS2 together are")
check(v(21, S("iphas_ha", "seen"), S("ps_g", "star"), S("dss2_red", "seen")) == "one", "glow in H-alpha with stars in it: look closely")
check(v(90, S("dss2_red", "seen"), S("ps_r", "seen")) == "real", "large finds: every survey counts")
print("PASSED" if not fails else f"{len(fails)} FAILED")
sys.exit(bool(fails))
