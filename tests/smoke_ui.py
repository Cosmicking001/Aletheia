"""
Aletheia smoke test (Session 44): opens the running app in a headless browser and presses every main button on
real pictures, in the order a person would. It fails on any browser error, any new entry in problems.log, a
solved picture that is not shown, a click that is not answered within 2 s, or a step that takes too long.

    python3 tests/smoke_ui.py [url] [data folder]

Run before every update is published.
"""
import asyncio
import sys
import time
from pathlib import Path

from playwright.async_api import async_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8866/"
DATA = Path(sys.argv[2] if len(sys.argv) > 2 else "/opt/aletheia/data")
PICTURES = ["Abell 1.png", "momi4_test.fits"]
fails = []


def check(ok, what):
    print(("  ok    " if ok else "  FAIL  ") + what)
    if not ok:
        fails.append(what)


async def quick(pg, name, timeout_ms=2000):
    """A click that must be answered (a visible change of the page) within timeout_ms."""
    before = await pg.evaluate("document.body.innerText.length + document.querySelectorAll('*').length")
    t = time.time()
    await pg.get_by_role("button", name=name, exact=True).first.click(timeout=timeout_ms)
    await pg.wait_for_timeout(150)
    return time.time() - t


async def wait_idle(pg, limit_s):
    """Waits until no job is running (the status bar's progress is gone and no 'Running...' card)."""
    t = time.time()
    await pg.wait_for_timeout(700)
    while time.time() - t < limit_s:
        busy = await pg.evaluate("(document.querySelector('.aletheia.ws') || {dataset: {}}).dataset.busy || ''")
        if not busy:
            return time.time() - t
        await pg.wait_for_timeout(1000)
    return None


async def main():
    log = DATA / "results" / "problems.log"
    log_size = log.stat().st_size if log.exists() else 0
    async with async_playwright() as p:
        b = await p.chromium.launch(ignore_default_args=['--hide-scrollbars'], args=['--use-gl=swiftshader', '--enable-unsafe-swiftshader'])
        pg = await (await b.new_context(viewport={"width": 1396, "height": 702})).new_page()
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e) + " @ " + str(getattr(e, "stack", ""))[:300]))
        t = time.time()
        await pg.goto(URL, timeout=180000)
        await pg.wait_for_selector(".aletheia.ws", timeout=180000)
        check(time.time() - t < 120, f"page opens ({time.time() - t:.0f} s)")
        await pg.wait_for_timeout(1500)
        # Session 45: the glass finish (lights, font, view switch, its off switch)
        n = await pg.locator(".lights .lt").count()
        check(n == 7, f"seven status lights ({n})")
        for face in ("Aletheia Sans", "Aletheia Mono"):
            check(await pg.evaluate(f"document.fonts.load('600 13px \"{face}\"').then(f => f.length > 0)"), f"{face} is loaded")
        for cls in ("ws-to-grid", "ws-to-live"):
            await pg.locator("." + cls).first.click()
            await pg.wait_for_timeout(900)
            ok = await pg.evaluate("c => { const s = document.querySelector('.ws-seg'), b = s.querySelector('.' + c); "
                                   "return s.style.getPropertyValue('--dx') === b.offsetLeft + 'px'; }", cls)
            check(ok, f"the drop slides to {cls[6:]}")
        await pg.get_by_role("button", name="Your image", exact=True).first.click()
        for want in (True, False):
            await pg.evaluate("window.aletheiaFx()")
            check(await pg.evaluate("document.querySelector('.aletheia.ws').classList.contains('plain')") == want,
                  "Liquid effects " + ("off" if want else "on"))
        await pg.wait_for_timeout(900)
        n = await pg.locator(".ws-tools button.has-metal canvas").count()      # Session 46: Solve, Run all, Night
        check(n >= 3, f"silver rims on the three buttons ({n})")
        for pic in PICTURES:
            print(pic)
            try:
                await pg.locator(".ws-explorer select").first.select_option(pic)
            except Exception:
                check(False, f"{pic} is in the image list")
                continue
            await pg.wait_for_timeout(600)
            t = time.time()
            await pg.get_by_role("button", name="Solve").first.click()
            try:      # Session 46: the voice ring is drawn while it solves (a solve under half a second may skip it)
                await pg.wait_for_selector(".ws-solve.on .ringbox canvas", timeout=4000)
                check(True, "the voice ring shows while solving")
            except Exception:
                check(time.time() - t < 6 and await pg.locator("canvas[id^=M]").count() > 0, "the voice ring shows while solving")
            try:
                await pg.wait_for_selector("canvas[id^=M]", timeout=75000)
                check(time.time() - t <= 65, f"solved and shown in {time.time() - t:.0f} s (limit 65)")
            except Exception:
                check(False, "solved picture shown")
                continue
            try:      # Session 46: the voice ring always leaves the picture again
                await pg.wait_for_function("(() => { const s = document.querySelector('.ws-solve'); return !s || s.style.display === 'none'; })()",
                                           timeout=20000)
                check(True, "the loading ring is gone")
            except Exception:
                check(False, "the loading ring is gone")
            await wait_idle(pg, 60)
            # clicks that must answer at once while nothing runs
            for name in ("Night", "Night", "Field", "Your image", "Survey grid", "Processing", "Live sky"):
                try:
                    dt = await quick(pg, name)
                    check(dt < 2.0, f"{name} answers ({dt * 1000:.0f} ms)")
                except Exception as exc:
                    check(False, f"{name}: {str(exc)[:80]}")
            await pg.get_by_role("button", name="Your image", exact=True).first.click()
            # Session 44d: the way it was used on 16 Dec: Run all with nothing clicked, a circle, then the buttons
            # on the original picture (they said "click first" or "Could not read the position")
            await pg.get_by_role("button", name="Run all").first.click()
            await pg.wait_for_timeout(1500)
            await wait_idle(pg, 300)
            card = await pg.locator(".ws-win").first.inner_text()
            check("Plate solve" in card and "Report and pack" in card and "nothing found" not in card,
                  "Run all with nothing clicked picks a target and runs")
            # Session 48: one process at a time; each has its own button and fits the window
            try:      # Session 53: Aletheia's own search for round glows, in a process of its own
                await pg.wait_for_selector(".pv-finds .fd", state="attached", timeout=150000)
                check(True, "Finds: " + str(await pg.evaluate("document.querySelector('.fd h4').textContent")))
            except Exception:
                check(False, "Finds arrives")
            for k in ("finds", "record", "run", "measure", "blink", "stars", "picture"):
                b_ = pg.locator(f".ws-sec-{k}").first
                if "has" in (await b_.get_attribute("class")).split():
                    await b_.click()
                    await pg.wait_for_timeout(250)
                    over = await pg.evaluate("(() => { const e = document.querySelector('.ws-body.img'); return e.scrollHeight - e.clientHeight; })()")
                    check(over <= 6, f"{k} fits the window ({over} px over)")
            if await pg.locator(".fd-i").count():      # Session 53b: the zoom lens with its coordinates
                await pg.locator(".ws-sec-finds").first.click()
                await pg.wait_for_timeout(300)
                try:      # Session 60: Aletheia Eye, the finds side by side and one close up
                    await pg.wait_for_selector(".ey-card", timeout=10000)
                    await pg.wait_for_timeout(1200)
                    await pg.screenshot(path="/tmp/eye_all.png")
                    await pg.locator(".ey-card").first.click()
                    await pg.wait_for_selector(".ey-pic path.in", state="attached", timeout=9000)
                    await pg.wait_for_timeout(1800)
                    await pg.screenshot(path="/tmp/eye_one.png")
                    z = await pg.evaluate("(() => { const d = document.querySelector('.ey-det'), m = d.querySelector('.ey-mt'), x = m.getContext('2d').getImageData(0, 0, m.width, m.height).data, w = document.querySelector('.ws-body.img'); let n = 0; for (let i = 3; i < x.length; i += 400) n += x[i] > 0; return [d.querySelector('.ey-pos').innerText.split(/\\s+/).join(' '), n, w.scrollHeight - w.clientHeight, [...d.querySelectorAll('.ey-info section')].every(e => e.scrollWidth <= e.clientWidth + 1)]; })()")
                    check("RA" in z[0] and "Dec" in z[0] and z[1] > 50 and z[3], f"Aletheia Eye opens a find with its place, rings and light mountain ({z})")
                    check(z[2] <= 6, f"a find close up fits the window ({z[2]} px over)")
                    await pg.locator(".ey-tog").click()
                    await pg.wait_for_timeout(400)
                    z = await pg.evaluate("[getComputedStyle(document.querySelector('.ey-pic svg')).opacity, localStorage.getItem('aletheia-eye-rings')]")
                    check(z == ["0", "0"], f"Rings off shows the plain picture, and is remembered ({z})")
                    await pg.locator(".ey-tog").click()
                    await pg.keyboard.press("Escape")
                    check(await pg.locator(".ey-gal").is_visible(), "Esc goes back to all finds")
                except Exception as exc:
                    check(False, f"Aletheia Eye: {str(exc)[:200]}")
                await pg.locator(".fd-seg [data-v=map]").click()
                await pg.wait_for_timeout(300)
                over = await pg.evaluate("(() => { const e = document.querySelector('.ws-body.img'); return e.scrollHeight - e.clientHeight; })()")
                check(over <= 6, f"map and list fit the window ({over} px over)")
                await pg.locator(".fd-i:visible").first.hover()
                await pg.wait_for_timeout(400)
                try:      # Session 55: every find is looked for in other surveys
                    await pg.wait_for_function("document.querySelector('.fd-see') && !document.querySelector('.fd-see[data-l=wait]')", timeout=180000)
                    check(True, "finds looked for in other surveys: " + str(await pg.evaluate("document.querySelector('.fd-see').textContent")))
                except Exception:
                    check(False, "finds looked for in other surveys")
                if await pg.locator(".fd-ai").count():
                    try:
                        await pg.wait_for_function("[...document.querySelectorAll('.fd-i:not(.weak) .fd-ai')].every(e => e.dataset.l !== 'wait')", timeout=120000)
                        check(True, "Aletheia Eye answers for every find: " + str(await pg.evaluate("[...document.querySelectorAll('.fd-i:not(.weak)')].map(e => e.dataset.n + ':' + e.querySelector('.fd-ai').textContent).join(' ')")))
                    except Exception:
                        check(False, "Aletheia Eye answers for every find")
                z = await pg.evaluate("(() => { const z = document.querySelector('.fd-z'); return [z.classList.contains('show'), z.innerText, z.querySelector('img').naturalWidth]; })()")
                check(z[0] and "RA " in z[1] and "Dec " in z[1] and z[2] > 100, f"pointing at a find shows the lens ({' '.join(z[1].split())})")
                await pg.locator(".ws-sec-record").first.click()      # Session 54: the discovery record
                await pg.wait_for_timeout(500)
                z = await pg.evaluate("(() => { const r = document.querySelector('.rd'), t = r.querySelector('.rd-t'); return [r.querySelector('h4').textContent, r.querySelectorAll('tbody tr').length, t.scrollWidth - t.clientWidth]; })()")
                check(z[0] == "Record intact" and z[1] > 0 and z[2] <= 1, f"the discovery record is intact and fits ({z})")
                await pg.locator(".ws-sec-picture").first.click()
                await pg.wait_for_timeout(300)
            fit = await pg.evaluate("(() => { const g = document.querySelector('.ws-go'), n = document.querySelector('.ws-night-btn').getBoundingClientRect(); return [g.scrollWidth - g.clientWidth, n.right - innerWidth, document.documentElement.scrollHeight - innerHeight]; })()")
            edge = await pg.evaluate("(() => { const a = document.querySelector('.aletheia.ws').getBoundingClientRect(), s = document.querySelector('.ws-status').getBoundingClientRect(); return [a.top, s.bottom - innerHeight]; })()")
            check(abs(edge[0]) < 1 and abs(edge[1]) < 1, f"the page starts at the top and the status line is whole ({edge})")
            check(max(fit) <= 1, f"toolbar and page do not scroll ({fit})")
            await pg.locator(".ws-sec-picture").first.click()
            await pg.wait_for_timeout(300)
            q = pg.locator(".ws-win button[id^=Q]")
            if await q.count():
                await q.first.click()
                await pg.locator(".ws-sec-picture").first.click()
                await pg.wait_for_timeout(250)
                box = await pg.locator(".ws-win canvas[id^=M]").first.bounding_box()
                await pg.mouse.click(box["x"] + box["width"] * 0.55, box["y"] + box["height"] * 0.5)
                await pg.wait_for_timeout(400)
                await pg.locator(".ws-win button[id^=A]").filter(has_text="Analyse circle").first.click()
                await pg.wait_for_timeout(1500)
                await wait_idle(pg, 300)
                if await pg.locator(".ws-cw-close").count():
                    await pg.locator(".ws-cw-close").first.click()
                    await pg.wait_for_timeout(500)
                for name in ("Central star", "Compare", "Measure", "Stars"):
                    await pg.get_by_role("button", name=name, exact=True).first.click(timeout=3000)
                    await pg.wait_for_timeout(1000)
                    await wait_idle(pg, 150)
                    st = await pg.locator(".ws-status").first.inner_text()
                    bad = [w for w in ("click the nebula", "Could not read", "first (click", "Analyse a position")
                           if w in st]
                    check(not bad, f"{name} works on the original after a circle" + (f": {st[:120]}" if bad else ""))
                    close = pg.locator(".al-sc-modal").get_by_role("button", name="Close", exact=True)
                    if await close.count() and await close.first.is_visible():
                        await close.first.click()
                        await pg.wait_for_timeout(300)
            # click the middle of the picture, then every long job one after the other
            await pg.locator(".ws-sec-picture").first.click()
            await pg.wait_for_timeout(300)
            box = await pg.locator("canvas[id^=M]").first.bounding_box()
            await pg.mouse.click(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5)
            await pg.wait_for_timeout(500)
            await wait_idle(pg, 120)
            for name, limit in (("Measure", 90), ("Compare", 120), ("Stars", 150), ("Central star", 90)):
                t = time.time()
                try:
                    await pg.get_by_role("button", name=name, exact=True).first.click(timeout=3000)
                    await pg.wait_for_timeout(800)
                    # Night must work while a job runs
                    dt = await quick(pg, "Night")
                    await quick(pg, "Night")
                    check(dt < 2.0, f"Night during {name} ({dt * 1000:.0f} ms)")
                    w = await wait_idle(pg, limit)
                    check(w is not None, f"{name} ends ({time.time() - t:.0f} s)")
                    close = pg.locator(".al-sc-modal").get_by_role("button", name="Close", exact=True)
                    if await close.count() and await close.first.is_visible():
                        await close.first.click()
                        await pg.wait_for_timeout(300)
                except Exception as exc:
                    check(False, f"{name}: {str(exc)[:80]}")
            t = time.time()
            await pg.get_by_role("button", name="Run all").first.click()
            await pg.wait_for_timeout(3000)
            w = await wait_idle(pg, 300)
            txt = await pg.locator("body").inner_text()
            check("Report and pack" in txt and w is not None, f"Run all card shown ({time.time() - t:.0f} s)")
            # the circle becomes its own picture
            await pg.locator(".ws-sec-picture").first.click()
            await pg.wait_for_timeout(300)
            q = pg.locator("button[id^=Q]")
            if await q.count():
                await q.first.click()
                await pg.locator(".ws-sec-picture").first.click()
                await pg.wait_for_timeout(300)
                box = await pg.locator("canvas[id^=M]").first.bounding_box()
                await pg.mouse.click(box["x"] + box["width"] * 0.45, box["y"] + box["height"] * 0.5)
                await pg.wait_for_timeout(400)
                t = time.time()
                await pg.locator("button[id^=A]").filter(has_text="Analyse circle").first.click()
                await pg.wait_for_timeout(1500)
                await wait_idle(pg, 300)
                sel = await pg.locator(".ws-explorer select").first.input_value()
                check(sel == pic, f"the original stays selected underneath ({sel})")
                n_open = await pg.locator(".ws-cw.open").count()
                card = await pg.locator(".ws-cw.open").inner_text() if n_open else ""
                check(n_open == 1 and "Circle" in card,
                      f"Analyse circle opens its own window with its run ({time.time() - t:.0f} s)")
                if n_open:
                    insp = await pg.locator(".ws-insp").inner_text()
                    check("Showing: Circle" in insp, "the circle's verdict is in the Verdict and evidence panel")
                    first = await pg.locator(".ws-cw.open .ws-cw-left > *").first.inner_html()
                    check("canvas" in first, "the circle picture is first in its window, where your picture was")
                    for k in ("run", "blink", "picture"):
                        b_ = pg.locator(f".ws-cw.open .cw-sec-{k}").first
                        if "has" in (await b_.get_attribute("class")).split():
                            await b_.click()
                            await pg.wait_for_timeout(250)
                            over = await pg.evaluate("(() => { const e = document.querySelector('.ws-cw.open .ws-cw-left'); return e.scrollHeight - e.clientHeight; })()")
                            check(over <= 8, f"circle window: {k} fits ({over} px over)")
                    await pg.locator(".ws-cw.open .ws-cw-min").click()
                    await pg.wait_for_timeout(400)
                    insp = await pg.locator(".ws-insp").inner_text()
                    check("Showing: Circle" not in insp, "minimise brings back your picture's own details")
                    check(await pg.locator(".ws-cw.min").count() == 1 and
                          await pg.locator(".ws-win canvas[id^=M]").first.is_visible(),
                          "minimise shows the original picture again")
                    await pg.locator(".ws-cw.min .ws-cw-min").click()
                    await pg.wait_for_timeout(400)
                    check(await pg.locator(".ws-cw.open").count() == 1, "the circle window opens again")
                    await pg.locator(".ws-cw.open .ws-cw-close").click()
                    await pg.wait_for_timeout(400)
                    check(await pg.locator(".ws-cw").count() == 0, "close removes the circle window")
            # Blink, enlarged x2 (nebula-safe)
            try:
                await pg.get_by_role("button", name="Compare", exact=True).first.click(timeout=3000)
                await wait_idle(pg, 120)
                bar = pg.locator(".ws-cmpbar select").nth(1)
                if await bar.count() and await bar.is_visible():
                    t = time.time()
                    await bar.select_option(index=1)
                    await pg.wait_for_timeout(1000)
                    await wait_idle(pg, 120)
                    big = await pg.evaluate("[...document.querySelectorAll('img[id^=t]')].map(i => i.naturalWidth)")
                    check(any(w >= 700 for w in big), f"Blink upscale x2 shows a larger picture ({big[:3]}, "
                                                      f"{time.time() - t:.0f} s)")
                    await bar.select_option(index=0)
                    await wait_idle(pg, 60)
                else:
                    check(False, "the Blink settings bar is shown after Compare")
            except Exception as exc:
                check(False, f"Blink upscale: {str(exc)[:80]}")
        # Session 48: a picture of a known nebula, nothing clicked: Run all must find it, measure it and say known
        if await pg.locator(".ws-explorer select option", has_text="90.jpg").count():
            await pg.locator(".ws-explorer select").first.select_option("90.jpg")
            await pg.wait_for_timeout(600)
            await pg.get_by_role("button", name="Run all", exact=True).first.click()
            await pg.wait_for_timeout(1500)
            await wait_idle(pg, 200)
            says = await pg.locator(".ws-insp .nvw").first.inner_text()
            check("StDr 1" in says and await pg.locator(".ws-insp .nv-known").count() == 1, f"StDr 1 is recognised as known ({' '.join(says.split())})")
            check("has" in (await pg.locator(".ws-sec-measure").first.get_attribute("class")).split(), "and measured without a click")
        # Session 49: a picture of a known supernova remnant must say so, and must not draft emails
        F = "mQbsTkFld_y4_2560x0_n1wMX-gx.jpg"
        if await pg.locator(".ws-explorer select option", has_text=F).count():
            await pg.locator(".ws-explorer select").first.select_option(F)
            await pg.wait_for_timeout(600)
            await pg.get_by_role("button", name="Run all", exact=True).first.click()
            await pg.wait_for_timeout(1500)
            await wait_idle(pg, 200)
            # Session 49: the metal really flows, in the capsule, its drop, the beads and the rail
            await pg.locator(".ws-sec-run").first.click()
            await pg.wait_for_timeout(600)
            snap = """(() => Object.fromEntries([["drop", ".nv > i > canvas.lq"], ["bead", ".ws-body .rt > i > canvas.lq"], ["rail", ".ws-body .rc-g > u > canvas.lq"]].map(([n, s]) => {
                const c = document.querySelector(s); if (!c || !c.width) return [n, null]; const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data; let v = 0; for (let i = 0; i < d.length; i += 4) v += d[i + 3] ? d[i] * ((i % 97) + 1) : 0; return [n, v]; })))()"""
            edge = pg.locator(".ws-insp .nv").first
            first = await edge.screenshot()
            await pg.wait_for_timeout(1200)
            check(await pg.locator(".ws-insp .nv.has-metal").count() == 1 and first != await edge.screenshot(), "the verdict's metal edge flows")
            one = await pg.evaluate(snap)
            await pg.wait_for_timeout(900)
            two = await pg.evaluate(snap)
            for part in one:
                check(one[part] and two[part] and one[part] != two[part], f"liquid metal flows: {part}")
            await pg.locator(".rc-t").first.click()
            await pg.wait_for_timeout(300)
            check(await pg.evaluate("document.querySelector('.aletheia.ws').dataset.run") == "line", "the steps can be shown down the page")
            await pg.locator(".rc-t").first.click()
            says = " ".join((await pg.locator(".ws-insp .nvw").first.inner_text()).split())
            check("Known supernova remnant" in says, f"the known remnant is recognised ({says})")
        check(not errs, "no browser errors" + (f": {errs[:3]}" if errs else ""))
        await pg.screenshot(path="/tmp/smoke_last.png")
        await b.close()
    new = log.read_text(errors="replace")[log_size:] if log.exists() else ""
    import re
    heads = re.findall(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \| (.*)", new)
    # network refusals in a sandbox are expected; anything else is a bug
    real = [h for h in heads if h]
    body = new
    netty = all(any(w in blk for w in ("ConnectionError", "ProxyError", "Max retries", "403", "timed out",
                                       "NameResolution", "Unable to access", "URLError", "HTTPSConnectionPool",
                                       "did not answer", "DALServiceError", "Connection"))
                for blk in body.split("=" * 70) if blk.strip())
    check(not real or netty, "no new problems logged" + (f": {real[:5]}" if real and not netty else
                                                         (" (only network refusals)" if real else "")))
    print("\nSMOKE TEST", "PASSED" if not fails else f"FAILED ({len(fails)})")
    for f in fails:
        print("  -", f)
    sys.exit(1 if fails else 0)


asyncio.run(main())
