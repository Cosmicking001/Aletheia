"""Session 49: green has to be earned. Run: python tests/verdict_rules.py (no internet needed)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from astropy.coordinates import SkyCoord
import aletheia_app as app, aletheia_crossmatch as xm, aletheia_dossier as ds
SNR = dict(name="SNR J0550-6823", otype="SNR", kind="supernova remnant", sep_arcmin=7.0, ra=87.6, dec=-68.4)
def k(**kw): return dict(dict(verdict="NO MATCH", inside=[], nearby=[], own=[], galaxies=[], around=[], cloud=None), **kw)
def lv(**kw): return app.known_level(k(**kw))[0]
ok = lambda c, t: print(("ok   " if c else "FAIL ") + t) or c
r = [ok(lv() == "new", "everything checked, nothing close: green"),
     ok(lv(seen="clearly visible") == "new", "visible in your picture: still green"),
     ok(lv(seen="not seen") == "none", "nothing visible in your picture: grey"),
     ok(lv(around=[SNR]) == "maybe", "known remnant 7' away: yellow"),
     ok(lv(is_object=SNR) == "known", "the remnant itself: red"),
     ok(lv(cloud=("Large Magellanic Cloud", 49.6)) == "maybe", "in the Magellanic Cloud: yellow"),
     ok(lv(offline=True) == "maybe", "only the local copy answered: yellow"),
     ok(lv(around=None) == "maybe", "the remnant check did not finish: yellow"),
     ok(lv(verdict="NOT CHECKED (x)") == "none", "no service answered: grey"),
     ok(xm.host_cloud(SkyCoord(87.69, -68.27, unit="deg")) is not None, "05:50:45 -68:16 is in the LMC"),
     ok(xm.host_cloud(SkyCoord(88.47, 24.04, unit="deg")) is None, "StDr 1 is not"),
     ok(not ds.blockers(dict(known=k())), "green: emails may be drafted"),
     ok(bool(ds.blockers(dict(known=k(seen="not seen")))), "nothing visible: no emails"),
     ok(bool(ds.blockers(dict(known=k(offline=True)))), "local copy only: no emails")]
sys.exit(0 if all(r) else 1)
