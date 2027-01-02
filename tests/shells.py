"""
Finder test (Session 53), on made-up pictures only: small shells hidden among stars must be found with the right light
and place, plain stars must not be called shells, and the palette must be read from the picture.

    python3 tests/shells.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import aletheia_shells as sh  # noqa: E402

fails = []


def check(ok, what):
    print(("  ok    " if ok else "  FAIL  ") + what)
    if not ok:
        fails.append(what)


def field(cloud, seed=3, n=900, side=900, fw=3.0):
    """Stars of several colours, a wide cloud of the given colour and noise."""
    rng = np.random.default_rng(seed)
    a = np.zeros((side, side, 3))
    h = 12 * rng.pareto(1.1, n) + 6
    tint = rng.choice([0, 1, 2], n)
    T = np.array([[1, .95, .9], [1, .75, .5], [.75, .88, 1]])
    for x, y, v, t in zip(rng.integers(8, side - 8, n), rng.integers(8, side - 8, n), h, tint):
        a[y, x] += v * T[t]
    a = np.stack([ndimage.gaussian_filter(a[..., k], fw / 2.355) for k in range(3)], -1) * 2 * np.pi * (fw / 2.355) ** 2
    yy, xx = np.mgrid[:side, :side]
    for c, (x, y), s in cloud:
        a += 45 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 2 / s ** 2)[..., None] * np.array(c)
    return a + 22 + rng.normal(0, 1.2, a.shape)


def shell(a, x, y, diameter, colour, level=34, fw=3.0):
    yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]
    r, R = np.hypot(xx - x, yy - y), diameter / 2
    s = np.sqrt(np.clip(R * R - r * r, 0, None)) - np.sqrt(np.clip((.72 * R) ** 2 - r * r, 0, None))
    s = ndimage.gaussian_filter(s, fw / 2.355)
    a += level * (s / s.max())[..., None] * np.array(colour)


def near(finds, x, y, d):
    return next((q for q in finds if np.hypot(q["px"] - x, q["py"] - y) < .5 * d and q["grade"] in "AB"), None)


RED, GOLD = ((1, .15, .2), (450, 640), 200), ((1, .8, .2), (450, 640), 200)
for name, cloud, want in (("HOO", RED, {"teal": "[O III]", "green": "[O III]", "red": "H-alpha"}),
                          ("SHO", GOLD, {"teal": "[O III]", "green": "H-alpha"})):
    a = field([cloud])
    spots = {"teal": (180, 190, 13, (.2, 1, .95)), "green": (700, 160, 18, (.25, 1, .5)), "red": (160, 760, 24, (1, .2, .25))}
    if name == "SHO":
        spots["green"] = (700, 160, 18, (.35, 1, .25))
    for c in want:
        x, y, d, col = spots[c]
        shell(a, x, y, d, col)
    finds, info = sh.search(np.clip(a, 0, 255).astype(np.uint8), 1.0)
    check(info["colours"]["palette"] == name, f"{name}: palette read as {info['colours']['palette']}")
    for c, line in want.items():
        x, y, d, _col = spots[c]
        q = near(finds, x, y, d)
        check(q is not None and q["light"] == line, f"{name}: {c} shell of {d} px -> {q and (q['grade'], q['light'], q['diameter_arcsec'])}")
    extra = [q for q in finds if q["grade"] in "AB" and not any(np.hypot(q["px"] - spots[c][0], q["py"] - spots[c][1]) < 20 for c in want)]
    check(len(extra) <= 1, f"{name}: {len(extra)} other glows graded A or B")
g = field([], seed=5).mean(-1)
b = np.repeat(g[..., None], 3, 2)
shell(b, 300, 420, 20, (1, 1, 1))
finds, info = sh.search(b[..., 0], 1.0)
check(near(finds, 300, 420, 20) is not None, "one-colour picture: the shell is found")
check(all(q["light"] == "" for q in finds), "one-colour picture: no light is named")
finds, _i = sh.search(np.clip(field([], seed=8), 0, 255).astype(np.uint8), 1.0)
check(sum(q["grade"] in "AB" for q in finds) <= 1, f"stars only: {sum(q['grade'] in 'AB' for q in finds)} called a glow")


class Sol(dict):
    pass


# the place: a picture shown at half size must give the same sky position as its full-size pixel
sol = Sol(factor=2, scale=2.0, disp=np.zeros((450, 450)), to_world=lambda x, y: (np.array([x]), np.array([y])))
q = sh.place([dict(px=300.5, py=200.5, diameter_arcsec=20.0, grade="A", score=1.0)], dict(full_height=900), sol,
             [dict(x=150, y=100, name="X 1", kind="PN", radius=.2)])[0]
check(abs(q["x"] - 150) < .01 and abs(q["y"] - 100) < .01 and abs(q["dec"] - 349) < .01, f"place on the shown picture {q['x']:.2f}, {q['y']:.2f}")
check(q["known"] == "X 1 (PN)", "a catalogued object at the place is named")
# Session 60: the width of the light, against stars of the same brightness
yy, xx = np.mgrid[:200, :200]
one = lambda w: 10 + 150 * np.exp(-((xx - 100) ** 2 + (yy - 100) ** 2) / (2 * (w / 2.355) ** 2))
check(abs(sh._half_width(one(6), 100, 100, 4)[0] - 6) < .6 and abs(sh._half_width(one(15), 100, 100, 4)[0] - 15) < .8, "widths of 6 and 15 px are measured right")
check(sh._half_width(one(6), 5, 5, 4) is None, "at the edge of the picture no width is given")
print("PASSED" if not fails else f"{len(fails)} FAILED")
sys.exit(bool(fails))
