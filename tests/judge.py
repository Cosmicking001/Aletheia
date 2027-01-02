"""The AI judge (Session 59), without the private trained file: a made-up network, and the rules around it."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import aletheia_judge as aj

bad = []


def check(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what)
    if not ok:
        bad.append(what)


rng = np.random.default_rng(5)
W = 24
P = {}
for s in (1, 2, 3):
    k = f"n{s}."
    for name, a, b, n in (("stem", 12, W, 3), ("0a", W, W, 3), ("0b", W, W, 3), ("0s", W, W, 1), ("1a", W, 2 * W, 3), ("1b", 2 * W, 2 * W, 3), ("1s", W, 2 * W, 1),
                          ("2a", 2 * W, 3 * W, 3), ("2b", 3 * W, 3 * W, 3), ("2s", 2 * W, 3 * W, 1), ("3a", 3 * W, 3 * W, 3), ("3b", 3 * W, 3 * W, 3)):
        P[k + name + ".w"], P[k + name + ".b"] = rng.normal(0, .05, (b, a, n, n)).astype("f4"), np.zeros(b, "f4")
    P[k + "f1.w"], P[k + "f1.b"], P[k + "f2.w"], P[k + "f2.b"] = rng.normal(0, .1, (64, 9 * W + 6)).astype("f4"), np.zeros(64, "f4"), rng.normal(0, .1, (5, 64)).astype("f4"), np.zeros(5, "f4")
f = Path(tempfile.mkdtemp()) / "ai_judge.npz"
check(aj.load(f) is None, "without the trained file there is no judge, and no error")
np.savez(f, about=np.array(json.dumps({"name": "test"})), **P)
net = aj.load(f)
yy, xx = np.mgrid[:128, :128]


class Hdu:
    def __init__(self, a):
        self.data = a


def sky(hips, c, fov, n, fmt):
    if "VPHAS" in hips:
        raise Exception("404 nothing there")
    r = np.random.default_rng(3)
    a = r.normal(100, 2, (n, n))
    for _ in range(60):
        y, x = r.integers(5, n - 5, 2)
        a += 400 * r.pareto(1.5) * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 4)
    if "alpha" in hips:
        a += 60 * (np.hypot(yy - 63.5, xx - 63.5) < 10)
    return [Hdu(a)]


F = [dict(n=1, ra=300.0, dec=30.0, diameter_arcsec=25.0, seen=dict(level="real")), dict(n=2, ra=300.1, dec=30.0, diameter_arcsec=300.0), dict(n=3, ra=150.0, dec=60.0, diameter_arcsec=3.0)]
seen = []
aj.judge_all(F, net, fetcher=sky, done=lambda q: seen.append(q["n"]))
check(sorted(seen) == [1, 2, 3] and all("ai" in q for q in F), "every find gets an answer")
check(abs(sum(F[0]["ai"]["shares"]) - 1) < .01 and F[0]["ai"]["gas"] > 4, f"five shares, and real gas is measured ({F[0]['ai']['gas']} sigma)")
check(F[1]["ai"]["score"] is None and F[2]["ai"]["score"] is None, "sizes it never learned: no opinion")


def dead(*a):
    raise Exception("no answer")


G = [dict(n=1, ra=300.0, dec=30.0, diameter_arcsec=25.0)]
aj.time.sleep = lambda s: None
aj.judge_all(G, net, fetcher=dead)
check(G[0]["ai"]["score"] is None and "did not answer" in G[0]["ai"]["words"], "surveys silent: no opinion, no low score")
v = lambda p, gas, lev: aj.verdict(np.array(p), ["iphas", "iphas", "ps", "dss2", "dss2"], gas, .5, lev)
check(v([.1, .1, 0, 0, .8], 0, "star")["score"] is None, "empty in the surveys: no opinion")
check(v([.1, .6, .1, .1, .1], 1, "open")["score"] is None, "a glow no survey reaches: no opinion instead of a low score")
check(v([.1, .7, .1, .1, 0], 1, "star")["score"] == 10, "stars there: a low score, with the word stars")
check(v([.92, .02, .02, .02, .02], 50, "real")["score"] == 92, "a clear nebula: a high score")
# Session 61: StDr 160, a round [O III] ring, 2.1 times as wide as a star, was called "stars" with 24 by surveys without [O III]
ring = dict(light="[O III]", half=14.4, star_half=6.9, roundness=.88, shell=True, grade="A")
P = [.24, .50, .02, .13, .12]
o = lambda q, p=P, level="none", gas=6: aj.verdict(p, ["iphas", "iphas", "ps", "dss2", "dss2"], gas, .1, level, aj.in_picture(q))
check(o(ring)["score"] is None and o(ring)["look"], "an [O III] ring no survey can show: no low score, worth a close look")
check(o(ring, gas=1)["look"] and o(ring, [.1, .1, 0, 0, .8])["look"], "the same when the surveys are empty there")
check(o(dict(ring, half=7.2))["score"] == 24, "an [O III] coloured star, as wide as a star: the low score stays")
check(o(dict(ring, half=10.0), level="star")["score"] == 24, "stars seen there and hardly wider than one: the low score stays")
check(o(dict(ring, light="H-alpha"))["score"] == 24, "H-alpha light the surveys can show: nothing changes")
check(o(ring, [.9, .02, .02, .03, .03], "real", 50)["score"] == 90, "a clear nebula keeps its high score")
import aletheia_shells as sh
M = [dict(n=i, grade="C", diameter_arcsec=20, ai=dict(score=s)) for i, s in ((1, 80), (2, None), (3, 10))]
check(len(sh.shown(M)[1]) == 3, "weaker finds are judged too")
check(sh.ai_summary(M) == "looked at 3: 1 like a nebula, 0 not sure, 1 unlikely, 1 no opinion", "one line says what the judge found")
check("nothing to judge" in sh.ai_line(dict(ai=True), 0) and sh.ai_line({}, 0) == "", "no finds: it says so")
Q = [dict(n=n, ai=dict(score=s)) for n, s in ((1, 10), (2, None), (3, 91), (4, 55), (5, 40))]
check([q["n"] for q in aj.order(Q)] == [3, 4, 2, 5, 1], "best first, no opinion in the middle, nothing left out")
T = [dict(n=1, ai=dict(score=10)), dict(n=2, ai=dict(score=None)), dict(n=3, ai=dict(score=None, look=True)), dict(n=4, ai=dict(score=88)), dict(n=5)]
check([q["n"] for q in aj.order(T)] == [4, 3, 2, 5, 1], "worth a close look comes right after the high scores")
print("PASSED" if not bad else f"FAILED: {bad}")
sys.exit(bool(bad))
