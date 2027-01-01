"""Session 47: the sequence of 1 Jan 2027. Run all on one picture, a second picture is uploaded while it works,
then Solve (and later Run all) on the new one. Usage: python3 second_picture.py first.jpg second.png
It fails if a click is dropped, the new picture is not shown, or results are kept under the wrong picture."""
import asyncio
import sys
import time
from pathlib import Path
from playwright.async_api import async_playwright
bad = []


def check(ok, what):
    print("  ok   " if ok else "  FAIL ", what)
    if not ok:
        bad.append(what)


async def main(a, b):
    async with async_playwright() as p:
        br = await p.chromium.launch(args=["--use-gl=swiftshader", "--enable-unsafe-swiftshader"])
        pg = await br.new_page(viewport={"width": 1600, "height": 900})
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        await pg.goto("http://localhost:8866/", timeout=120000)
        await pg.wait_for_selector(".aletheia.ws", timeout=120000)
        await pg.wait_for_timeout(2500)
        txt = lambda s: pg.locator(s).first.inner_text()
        busy = lambda: pg.evaluate("document.querySelector('.aletheia.ws').dataset.busy || ''")
        btn = lambda n: pg.get_by_role("button", name=n, exact=True).first
        up = pg.locator("input[type=file]").first

        async def shown(name, wait=6):
            try:
                await pg.wait_for_function("n => { const i = document.querySelector('.ws-next img'); return i && i.alt === n && i.naturalWidth > 50 && i.offsetWidth > 50; }",
                                           arg=name, timeout=wait * 1000)
                return True
            except Exception:
                return False

        async def solved(name, wait=75):
            t = time.time()
            while time.time() - t < wait:
                v = await pg.locator(".ws-win canvas[id^=M]").count() and not await pg.locator(".ws-body.is-next").count()
                s = await txt(".ws-win")
                if v and name in s and "not solved yet" not in s:
                    return time.time() - t
                await pg.wait_for_timeout(200)
            return None
        A, B = Path(a).name, Path(b).name
        await up.set_input_files(a)
        check(await shown(A), "an uploaded picture is shown at once")
        await btn("Run all").click()
        check(await solved(A) is not None, "the first picture is solved by Run all")
        await pg.wait_for_timeout(2500)
        check("Run" in await busy(), "Run everything is still working on it")
        check(await pg.locator(".ws-tools .ic-stop").first.is_visible(), "Stop is there during Run everything")
        await btn("Solve").click()
        await pg.wait_for_timeout(500)
        check(await pg.locator(".ws-notice.on").count() == 1, "Solve on the same picture says why it waits")
        await up.set_input_files(b)
        check(await shown(B), "the second picture is shown while the first still runs")
        check("not solved yet" in await txt(".ws-win"), "its title says not solved yet")
        await pg.screenshot(path="/tmp/sp1.png")
        t = time.time()
        await btn("Solve").click()
        try:
            await pg.wait_for_selector(".ws-solve.on .ringbox canvas", timeout=1500)
            check(True, f"the loading ring answers ({time.time() - t:.1f} s)")
        except Exception:
            check(False, "the loading ring answers")
        await pg.screenshot(path="/tmp/sp2.png")
        s = await solved(B)
        check(s is not None and s < 30, f"the second picture is solved ({s and round(s, 1)} s after the click)")
        await pg.wait_for_timeout(2500)
        await pg.screenshot(path="/tmp/sp3.png")
        check(not await pg.locator(".ws-solve").first.is_visible(), "the ring has left")
        check(await busy() == "", "nothing is left running")
        sel = pg.locator(".ws-explorer select").first
        await btn("Run all").click()                      # again, and back to the first picture with Run all
        await pg.wait_for_timeout(5000)
        await sel.select_option(A)
        check(await shown(A), "choosing the first picture shows it")
        await btn("Run all").click()
        check(await solved(A, 40) is not None, "Run all switches to the first picture")
        t = time.time()
        while await busy() and time.time() - t < 300:
            await pg.wait_for_timeout(500)
        card = await txt(".ws-win")
        check(f"Run everything on {Path(A).stem}" in " ".join(card.split()) and ("Done" in card or "All done" in card), "its run ends under its own name")
        await btn("Run all").click()
        await pg.wait_for_timeout(4000)
        t = time.time()
        await pg.locator(".ws-tools .ic-stop").first.click()
        while await busy() and time.time() - t < 60:
            await pg.wait_for_timeout(100)
        check(time.time() - t < 8, f"Stop ends Run everything ({time.time() - t:.1f} s)")
        check(not errs, f"no browser errors {errs[:2]}")
        await br.close()
    print("\nSECOND PICTURE TEST " + ("FAILED: " + "; ".join(bad) if bad else "PASSED"))
    sys.exit(bool(bad))

asyncio.run(main(*sys.argv[1:3]))
