"""Aletheia Eye (Session 61): opens a find at once, while the surveys and the Eye are still answering, and checks it stays open"""
import asyncio,sys
from playwright.async_api import async_playwright
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(args=["--use-gl=swiftshader","--enable-unsafe-swiftshader"]); pg=await b.new_page(viewport=dict(width=1396,height=702)); er=[]
        pg.on('pageerror',lambda e:er.append(str(e)))
        await pg.goto('http://localhost:8866/',timeout=180000); await pg.wait_for_selector('.aletheia.ws',timeout=180000); await pg.wait_for_timeout(5000)
        await pg.locator("input[type=file]").first.set_input_files(sys.argv[1]); await pg.wait_for_timeout(4000)
        await pg.get_by_role("button",name="Solve",exact=True).first.click()
        await pg.wait_for_selector('.ey-card',state='attached',timeout=240000); await pg.locator('.ws-sec-finds').first.click(); await pg.locator('.ey-card').first.click()
        await pg.evaluate("document.querySelector('.ey').__mine = 1; window.__n=0; new MutationObserver(()=>{ if(!document.querySelector('.ey')?.__mine) window.__n++; }).observe(document.body,{childList:true,subtree:true})")
        for i in range(30):
            await pg.wait_for_timeout(2000)
            r=await pg.evaluate("[!!document.querySelector('.ey')?.__mine, !!document.querySelector('.ey-det:not([hidden])'), (document.querySelector('.fd-sw .fd-aih span')||{}).textContent]")
            if i%3==0 or not r[0]: print(i*2,'s same view:',r[0],' open:',r[1],' ',r[2])
            if (not r[0] and i>4) or 'looked at' in (r[2] or ''): break
        ok = r[0] and r[1] and 'looked at' in (r[2] or '') and not er; print('PASSED' if ok else 'FAILED', er[:3]); await pg.screenshot(path='/tmp/stay.png'); await b.close()
asyncio.run(main())
