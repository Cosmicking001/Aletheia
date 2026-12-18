"""
Plate-solve regression (Session 44e): every picture that once failed must solve within its limit.
    python3 tests/solve_regression.py <index folder> <pictures folder>
Pictures: Abell 1.png (6.6 deg, nebulous), download (1).png (G304.4-3.1, crowded), abell.png (1.5 deg),
paras.jpg (PaRasMoMi 1, dense Milky Way field that failed on 18 Dec).
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
import aletheia_upload as up  # noqa: E402

IDX, PICS = Path(sys.argv[1]), Path(sys.argv[2])
CASES = [("Abell 1.png", (320.2, 23.7), 20), ("download (1).png", (196.1, -65.7), 20),
         ("abell.png", (318.7, 22.7), 30), ("paras.jpg", (100.38, 6.25), 30)]
bad = 0
for name, (ra, dec), limit in CASES:
    f = next(PICS.rglob(name), None)
    if f is None:
        print("skip (not here)", name)
        continue
    t = time.time()
    try:
        s = up.plate_solve(f, None, lambda m: None, index_dirs=(IDX, None))
        dt, c = time.time() - t, s["centre"]
        ok = dt <= limit and abs(c.ra.deg - ra) < 0.3 and abs(c.dec.deg - dec) < 0.3
        print("ok  " if ok else "FAIL", f"{name}: {dt:.1f} s, centre {c.ra.deg:.3f} {c.dec.deg:+.3f}")
    except Exception as exc:
        ok = False
        print("FAIL", name, str(exc)[:120])
    bad += not ok
print("SOLVE REGRESSION", "PASSED" if not bad else f"FAILED ({bad})")
sys.exit(1 if bad else 0)
