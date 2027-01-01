"""
aletheia_glass: the liquid glass finish of the workspace (Session 45).

Only the look of a few things that were already there, in the browser, never the data:
- the toolbar buttons, the view switch (a drop slides to the chosen view) and the Night button
- the status lights (Engine, Nova key, ...) as glass pills that say what they mean, and the step lights
- the plate-solve loading: your picture behind ribbed glass with a drop that fills; it clears onto the real viewer
- Sora for headings, menus and buttons (kept with the app, so it works offline); long reading text stays Segoe UI
View > Liquid effects turns the glass and the motion off (for a slow laptop); it is remembered in that browser.

install(ui, base)   called by aletheia_workspace.apply
css()               the styles (with the font inside)
lights(html)        the services line as glass pills
preview_uri(disp, rgb)  a small picture of the image being solved, for the loading
"""
import base64
import html as _html
import io
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ON = ".aletheia.ws:not(.plain)"      # everything glass hangs on this

LIGHT_TEXT = {   # label: (shown as, when it works, when it does not)
    "ENGINE": ("Engine", "The plate solver on this computer is ready", "The plate solver is not installed"),
    "NOVA KEY": ("Nova key", "A key for the astrometry.net website is saved (only used as a last resort)",
                 "No astrometry.net key saved (only needed as a last resort)"),
    "STORAGE": ("Storage", "Your pictures and results are saved on this computer", "Nowhere to save files"),
    "DRIVE": ("Drive", "Your pictures and results are saved in Drive", "Drive is not connected"),
    "LIBRARY": ("Library", "The sky library is on this computer", "Not built yet: File, Build the sky library"),
    "ASTAP": ("ASTAP", "The second offline solver is ready", "ASTAP or its star files are not installed"),
    "CDS": ("CDS", "SIMBAD and VizieR answer from the main site", "SIMBAD and VizieR were not checked yet"),
    "CDS MIRROR": ("CDS mirror", "", "The main CDS site is slow, so a mirror is used"),
    "CDS DOWN": ("CDS down", "", "SIMBAD or VizieR does not answer"),
    "GAIA": ("Gaia", "Gaia star files are on this computer", "No Gaia files here, the website is used instead"),
}
OK, OFF, BAD = {"#8CC084"}, {"#5A6066"}, {"#E5484D", "#E2694F"}


def lights(text):
    """The '● ENGINE ● NOVA KEY ...' line as glass pills (unchanged when it is not that line)."""
    found = re.findall(r"<span(?: title='([^>]*)')?><span style='color:(#\w{6})'>●</span> ([^<]+)</span>", str(text))
    if not found:
        return text
    out = []
    for tip, colour, label in found:
        c = colour.upper()
        state = "ok" if c in OK else "off" if c in OFF else "bad" if c in BAD else "mid"
        name, good, other = LIGHT_TEXT.get(label.strip(), (label.strip().capitalize(), "", ""))
        say = good if state == "ok" and good else other or good
        if tip and state == "mid":
            say = f"{say}. {_html.unescape(tip)}" if say else tip
        out.append(f"<span class='lt {state}' tabindex='0' data-k='{_html.escape(name)}'><i></i>{_html.escape(name)}"
                   f"<em>{_html.escape(say[:180])}</em></span>")
    return "<div class='al-svc lights'>" + "".join(out) + "</div>"


def preview_uri(disp, rgb, side=960):
    """A small JPEG of the picture being solved (rows arrive bottom to top)."""
    import numpy as np
    from PIL import Image
    if rgb is not None:
        a = np.asarray(rgb)[::-1]
    else:
        g = np.asarray(disp, dtype=np.float32)[::-1]
        lo, hi = np.nanpercentile(g, 1), np.nanpercentile(g, 99.7)
        a = (np.sqrt(np.clip((np.nan_to_num(g, nan=lo) - lo) / max(hi - lo, 1e-6), 0, 1)) * 255).astype(np.uint8)
    im = Image.fromarray(np.ascontiguousarray(a))
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _font():
    f = HERE / "assets" / "sora.woff2"
    try:
        return ("@font-face{font-family:'Aletheia Sora';font-weight:100 800;font-display:swap;src:url(data:font/woff2;base64,"
                + base64.b64encode(f.read_bytes()).decode() + ") format('woff2');}")
    except OSError:
        return ""      # the fallback in --wsd is used


CSS = r"""
/* ---- Sora for names, menus and buttons; reading text stays as it is ---- */
.aletheia.ws { --wsd:"Aletheia Sora","Segoe UI",system-ui,sans-serif; }
.aletheia.ws button, .aletheia.ws .ws-menubar button.ws-mb, .aletheia.ws .ws-menubar button.ws-mi, .aletheia.ws .ws-h,
.aletheia.ws .ws-pt, .aletheia.ws .ws-step, .aletheia.ws .ws-brand, .aletheia.ws .al-svc, .aletheia.ws .al-svc span,
.aletheia.ws .ws-cw-title, .aletheia.ws .ws-insp .al-title, .ws-solve { font-family:var(--wsd) !important; }
.aletheia.ws button { font-size:12.5px !important; }
.aletheia.ws .ws-menubar button.ws-mb { font-size:13px !important; }
.aletheia.ws .ws-menubar button.ws-mi { font-size:13px !important; }
.aletheia.ws .ws-tools button { white-space:nowrap; }
.aletheia.ws .ws-step { font-size:13px; }
.ws-word { display:block; width:105px; height:11px; background:#F3F3F3; -webkit-mask:var(--word) center/100% 100% no-repeat;
  mask:var(--word) center/100% 100% no-repeat; }
.aletheia.night .ws-word { background:#D9534D; }

/* ---- toolbar ---- */
ON .ws-tools { overflow:visible; }
ON .ws-tools button { --x:50%; --y:0%; --h:0; position:relative; border:0 !important; border-radius:16px !important;
  color:#F3F3F3 !important; font-weight:600 !important; -webkit-backdrop-filter:none; backdrop-filter:none;
  background:radial-gradient(circle 34px at var(--x) var(--y),rgba(255,255,255,calc(.42*var(--h))),rgba(160,210,255,calc(.12*var(--h))) 60%,transparent),
    radial-gradient(ellipse 62% 46% at 50% 0,rgba(255,255,255,.24),transparent),
    linear-gradient(180deg,rgba(255,255,255,.20),rgba(255,255,255,.05) 46%,rgba(255,255,255,.11)) !important;
  box-shadow:inset 0 1px 0 rgba(255,255,255,.62),inset 1px 0 0 rgba(255,255,255,.18),inset -1px 0 0 rgba(255,255,255,.12),
    inset 0 -1px 0 rgba(255,255,255,.26),inset 0 -7px 10px -5px rgba(150,205,255,.34),0 3px 9px rgba(0,0,0,.42) !important;
  transform:translate(var(--mx,0px),var(--my,0px)); transition:transform .45s cubic-bezier(.3,1.9,.4,1) !important; }
ON .ws-tools > button:hover, ON .ws-go button:hover { transform:translate(var(--mx,0px),var(--my,0px)) scale(1.05); }
ON .ws-tools > button:active, ON .ws-go button:active { transform:scale(1.12,.88); transition-duration:.1s !important; }
ON .ws-tools button:disabled { opacity:.5; transform:none; }
ON .ws-tools button.ws-primary { color:#2A0F02 !important;
  background:radial-gradient(circle 40px at var(--x) var(--y),rgba(255,255,255,calc(.5*var(--h))),transparent 70%),
    radial-gradient(ellipse 62% 44% at 50% 0,rgba(255,255,255,.4),transparent),
    linear-gradient(180deg,#FFC9A6,#EE7D3E 48%,#F6A069) !important;
  box-shadow:inset 0 1px 0 rgba(255,255,255,.95),inset 0 -1px 0 rgba(255,228,210,.7),inset 0 -8px 11px -5px rgba(170,58,8,.6),
    0 3px 12px rgba(232,112,52,.38) !important; }
ON .ws-tools button.mod-danger { color:#FFE1DC !important;
  background:radial-gradient(ellipse 62% 44% at 50% 0,rgba(255,255,255,.3),transparent),linear-gradient(180deg,#A84A45,#6B201D) !important; }
/* icons answer the mouse a little */
ON .ws-tools button[class*="ic-"]::before { transition:transform .5s cubic-bezier(.3,1.8,.4,1); }
ON .ws-tools .ic-run:hover::before { transform:translateX(3px); } ON .ws-tools .ic-solve:hover::before { transform:rotate(90deg); }
ON .ws-tools .ic-analyse:hover::before { transform:scale(1.18); } ON .ws-tools .ic-measure:hover::before { transform:rotate(-18deg); }
ON .ws-tools .ic-compare:hover::before { transform:scaleX(1.22); } ON .ws-tools .ic-stars:hover::before { transform:scale(1.16) rotate(20deg); }
ON .ws-tools .ic-cspn:hover::before { transform:rotate(45deg); } ON .ws-tools .ic-night:hover::before { transform:rotate(-24deg); }
/* a press sends out a small ring */
ON .ws-tools button.rip::after { content:""; position:absolute; inset:0; border-radius:inherit; pointer-events:none;
  animation:wsRip .5s ease-out forwards; }
@keyframes wsRip { from { box-shadow:0 0 0 0 rgba(255,255,255,.45); } to { box-shadow:0 0 0 9px rgba(255,255,255,0); } }
/* the view switch: one drop, sliding */
ON .ws-seg { position:relative; height:36px; padding:2px; border:0 !important; border-radius:18px !important; overflow:visible;
  background:rgba(0,0,0,.30) !important; box-shadow:inset 0 2px 5px rgba(0,0,0,.55),inset 0 -1px 0 rgba(255,255,255,.17); }
ON .ws-seg::before { content:""; position:absolute; top:2px; bottom:2px; left:var(--dx,2px); width:var(--dw,76px); border-radius:16px;
  background:linear-gradient(180deg,rgba(255,255,255,.27),rgba(255,255,255,.08) 50%,rgba(255,255,255,.16));
  box-shadow:inset 0 1px 0 rgba(255,255,255,.7),inset 0 -1px 0 rgba(255,255,255,.3),inset 0 -6px 9px -5px rgba(150,205,255,.4),0 2px 7px rgba(0,0,0,.5);
  transition:left .5s cubic-bezier(.3,1.45,.45,1),width .4s; }
ON .ws-seg button, ON[data-view] .ws-seg button, ON .ws-seg button.mod-info { background:none !important; box-shadow:none !important;
  color:#C6CACF !important; height:32px !important; transform:none; z-index:1; }
ON[data-view="live"] .ws-seg button.ws-to-live, ON[data-view="grid"] .ws-seg button.ws-to-grid,
ON[data-view="inspect"] .ws-seg button.ws-to-inspect { background:none !important; box-shadow:none !important; color:#fff !important; }

/* ---- status lights ---- */
.aletheia.ws .lights { display:flex; gap:5px; flex-wrap:nowrap; overflow:visible; }
.aletheia.ws .ws-menu .widget-html, .aletheia.ws .ws-menu .widget-html-content { overflow:visible !important; }
.aletheia.ws .lt { position:relative; display:inline-flex; align-items:center; gap:7px; height:24px; padding:0 10px 0 7px; border-radius:12px;
  font-size:11.5px; font-weight:500; color:#C6CACF; white-space:nowrap; line-height:1; cursor:default; outline-offset:2px; }
ON .lt { background:linear-gradient(rgba(255,255,255,.10),rgba(255,255,255,.03));
  box-shadow:inset 0 1px 0 rgba(255,255,255,.24),inset 0 -1px 0 rgba(255,255,255,.09); }
.aletheia.ws .lt:hover { color:#fff; }
ON .lt:hover { background:linear-gradient(rgba(255,255,255,.2),rgba(255,255,255,.07)); }
.aletheia.ws .lt i, .aletheia.ws .ws-step i { --c:#57C45B; --d:#1D6B2C; position:relative; flex:none; width:10px; height:10px; border-radius:50%;
  border:0; background:var(--c); animation:none; }
.aletheia.ws .lt.mid i { --c:#EBA43A; --d:#8A5208; } .aletheia.ws .lt.bad i, .aletheia.ws .ws-step.fail i { --c:#E5484D; --d:#7A1518; }
.aletheia.ws .lt.off i { --c:#70767C; --d:#33373B; }
.aletheia.ws .ws-step.on i { --c:#F08A48; --d:#983F0C; }
.aletheia.ws .ws-step.todo i { background:none; box-shadow:inset 0 0 0 1.5px var(--ink3); }
ON .lt i, ON .ws-step.done i, ON .ws-step.on i, ON .ws-step.fail i { width:11px; height:11px;
  background:radial-gradient(circle at 34% 26%,#fff 0 9%,rgba(255,255,255,.35) 20%,transparent 36%),
    radial-gradient(circle at 50% 96%,color-mix(in srgb,var(--c) 55%,white) 0,var(--c) 42%,var(--d) 100%);
  box-shadow:0 0 7px color-mix(in srgb,var(--c) 50%,transparent); }
ON .lt.work i, ON .ws-step.on i { animation:wsBob 1.1s ease-in-out infinite; }
ON .lt.work i::after, ON .ws-step.on i::after { content:""; position:absolute; inset:0; border-radius:50%; border:1.5px solid var(--c);
  animation:wsPing 1.1s ease-out infinite; }
ON .ws-step.fresh i { animation:wsPop .5s cubic-bezier(.3,1.8,.4,1); }
@keyframes wsBob { 0%,100% { border-radius:50%; } 30% { border-radius:60% 40% 52% 48%/50% 58% 42% 50%; } 65% { border-radius:42% 58% 46% 54%/56% 45% 55% 44%; } }
@keyframes wsPing { to { transform:scale(2.5); opacity:0; } } @keyframes wsPop { from { transform:scale(.25); } }
.aletheia.ws .lt em { position:absolute; right:0; top:30px; z-index:300; width:max-content; max-width:330px; white-space:normal; padding:8px 13px;
  border-radius:14px; font-style:normal; font-weight:400; font-size:12px; line-height:1.4; color:#fff; background:#30343A;
  box-shadow:inset 0 1px 0 rgba(255,255,255,.4),0 6px 18px rgba(0,0,0,.5); visibility:hidden; opacity:0; pointer-events:none; }
ON .lt em { transform:translateY(-10px) scale(.75,.5); transform-origin:85% 0; transition:transform .35s cubic-bezier(.3,1.5,.4,1),opacity .12s; }
.aletheia.ws .lt:hover em, .aletheia.ws .lt:focus-visible em { visibility:visible; opacity:1; transform:none; }

/* ---- the working sign in the status bar: your emblem in a drop that fills with the percentage ---- */
ON .ws-status .al-loader { position:relative; width:22px !important; height:22px !important; border-radius:50%; overflow:hidden; perspective:none;
  background:linear-gradient(0deg,#EE7D3E calc(var(--p,40)*1%),rgba(255,255,255,.10) calc(var(--p,40)*1% + 4%));
  box-shadow:inset 0 1px 1px rgba(255,255,255,.55),inset 0 0 0 1px rgba(255,255,255,.28); }
ON .ws-status .al-loader img { position:absolute; inset:3px; width:16px !important; height:16px !important; animation:none;
  filter:brightness(0) invert(1); }

/* ---- plate solve: ribbed glass over your picture ---- */
.ws-solve { position:fixed; z-index:45; pointer-events:none; overflow:hidden; display:none; color:#F3F3F3; }
.ws-solve canvas { position:absolute; inset:0; width:100%; height:100%; }
.ws-solve .mid { position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center; gap:6px;
  text-align:center; text-shadow:0 1px 7px #000; opacity:0; transform:scale(.7); transition:opacity .2s,transform .5s cubic-bezier(.3,1.6,.4,1); }
.ws-solve.on .mid { opacity:1; transform:none; }
.ws-solve b { font-size:18px; font-weight:600; margin-top:10px; } .ws-solve span { font-size:12.5px; color:#E4E6E9; max-width:520px; }
.ws-orb { position:relative; width:92px; height:92px; border-radius:50%; overflow:hidden; background:rgba(18,20,23,.55);
  box-shadow:inset 0 2px 3px rgba(255,255,255,.55),inset 0 -2px 3px rgba(255,255,255,.22),inset 0 0 0 1px rgba(255,255,255,.3),0 8px 26px rgba(0,0,0,.55); }
.ws-orb .liq { position:absolute; left:0; right:0; bottom:0; height:0; background:linear-gradient(#F4995F,#C4541C); transition:height .6s cubic-bezier(.3,1.2,.5,1); }
.ws-orb svg { position:absolute; left:0; bottom:calc(100% - 1px); width:200%; height:10px; fill:#F4995F; animation:wsWave 1.7s linear infinite; }
.ws-orb svg + svg { fill:#FFD0B0; opacity:.5; animation-duration:2.6s; animation-direction:reverse; }
@keyframes wsWave { to { transform:translateX(-50%); } }
.ws-orb img { position:absolute; inset:18%; width:64%; height:64%; filter:brightness(0) invert(1) drop-shadow(0 1px 2px rgba(0,0,0,.6)); }
.ws-orb::after { content:""; position:absolute; inset:0; border-radius:50%; background:radial-gradient(ellipse 52% 34% at 42% 12%,rgba(255,255,255,.5),transparent); }

/* ---- night: dim red only, no white shine ---- */
.aletheia.ws.night .ws-tools button { background:#1F0909 !important; color:#D9534D !important; box-shadow:inset 0 1px 0 rgba(217,83,77,.45),inset 0 -1px 0 rgba(217,83,77,.2) !important; }
.aletheia.ws.night .ws-tools button.ws-primary, .aletheia.ws.night .ws-tools button.mod-danger { background:#8E3330 !important;
  color:#0B0303 !important; box-shadow:none !important; }
.aletheia.ws.night .ws-tools button.mod-danger { background:#4A1512 !important; color:#D9534D !important; }
.aletheia.ws.ws.ws.night .ws-seg button.ws-to-field { color:#D9534D !important; }
.aletheia.ws.night .ws-tools button.rip::after { display:none; }
.aletheia.ws.night .ws-seg { background:#120505 !important; box-shadow:inset 0 0 0 1px #3A1212; }
.aletheia.ws.night .ws-seg::before { background:#3A1212; box-shadow:inset 0 1px 0 rgba(217,83,77,.5); }
.aletheia.ws.night .ws-seg button, .aletheia.ws.night[data-view] .ws-seg button { background:none !important; box-shadow:none !important; color:#D9534D !important; }
.aletheia.ws.night.plain .ws-seg button.mod-info { background:#3A1212 !important; }
.aletheia.ws.night .lt { background:#1A0707; box-shadow:inset 0 1px 0 rgba(217,83,77,.25); }
.aletheia.ws.night .lt i, .aletheia.ws.night .ws-step.done i, .aletheia.ws.night .ws-step.on i { --c:#B2433E; background:#B2433E; box-shadow:none; }
.aletheia.ws.night .lt.mid i, .aletheia.ws.night .lt.bad i, .aletheia.ws.night .lt.off i, .aletheia.ws.night .ws-step.fail i { background:none; box-shadow:inset 0 0 0 2px #B2433E; }
.aletheia.ws.night .lt.off i { opacity:.5; }
.aletheia.ws.night .lt em { background:#2A0B0B; box-shadow:0 0 0 1px #3A1212; }
.aletheia.ws.night .ws-wt button:not(.ws-go-image):not(.ws-go-field) { background:#1A0707 !important; border-color:#3A1212 !important; box-shadow:none !important; }
.aletheia.ws.night .ws-status .al-loader { background:#3A1212; box-shadow:none; } .aletheia.ws.night .ws-status .al-loader img { filter:none; opacity:.8; }
.ws-solve.night canvas { filter:grayscale(1) sepia(1) hue-rotate(-38deg) saturate(6) brightness(.45); }
.ws-solve.night b, .ws-solve.night span { color:#D9534D; } .ws-solve.night .ws-orb { background:#120505; box-shadow:inset 0 0 0 1px #6E2622; }
.ws-solve.night .liq, .ws-solve.night svg { background:#8E3330; fill:#8E3330; } .ws-solve.night svg { background:none; }
.ws-solve.night .ws-orb::after { display:none; } .ws-solve.night .ws-orb img { filter:grayscale(1) sepia(1) hue-rotate(-38deg) saturate(6) brightness(.75); }

/* smaller screens */
@media (max-width:1420px) { .aletheia.ws .lt { padding:0 8px 0 6px; gap:5px; font-size:11px; } .aletheia.ws .lights { gap:3px; } }
@media (max-width:1240px) { .aletheia.ws .lt { font-size:0; gap:0; padding:0 7px; } .aletheia.ws .lt em { font-size:12px; } }
@media (prefers-reduced-motion:reduce) { .aletheia.ws *, .aletheia.ws *::before, .aletheia.ws *::after, .ws-solve * { animation:none !important; transition:none !important; } }
"""


def css():
    return "<style>" + _font() + CSS.replace("ON[", ON + "[").replace("ON ", ON + " ") + "</style>"


ESM = r"""
function render({ model }) {
  if (window.__aletheiaGlass) window.__aletheiaGlass.stop();
  const root = () => document.querySelector(".aletheia.ws"), q = (s) => document.querySelector(s);
  const calm = matchMedia("(prefers-reduced-motion:reduce)").matches;
  const plain = () => { const r = root(); return calm || !r || r.classList.contains("plain"); };
  const store = (k, v) => { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch (e) {} };
  // View > Liquid effects
  window.aletheiaFx = () => { const r = root(); if (!r) return; const off = r.classList.toggle("plain"); store("aletheia.plain", off ? "1" : "0"); if (off) hide(); };
  // the light in a button follows the mouse; the button leans up to 3 px towards it
  const btn = (e) => { const b = e.target.closest ? e.target.closest(".ws-tools button") : null; return b && !b.disabled && !plain() ? b : null; };
  let last = null;      // (a button disabled while the mouse is on it never reports that the mouse left)
  const rest = (b) => { for (const [k, v] of [["--h", "0"], ["--mx", "0px"], ["--my", "0px"]]) b.style.setProperty(k, v); };
  const move = (e) => { const b = btn(e); if (last && last !== b) { rest(last); last = null; } if (!b) return; last = b; const r = b.getBoundingClientRect(), x = (e.clientX - r.x) / r.width, y = (e.clientY - r.y) / r.height, s = b.style;
    s.setProperty("--x", 100 * x + "%"); s.setProperty("--y", 100 * y + "%"); s.setProperty("--h", "1");
    if (!b.closest(".ws-seg")) { s.setProperty("--mx", (x - .5) * 6 + "px"); s.setProperty("--my", (y - .5) * 4 + "px"); } };
  const leave = (e) => { const b = e.target.closest ? e.target.closest(".ws-tools button") : null; if (b && !b.contains(e.relatedTarget)) rest(b); };
  const press = (e) => { const b = btn(e); if (!b || b.closest(".ws-seg")) return; b.classList.remove("rip"); void b.offsetWidth; b.classList.add("rip"); setTimeout(() => b.classList.remove("rip"), 520); };
  document.addEventListener("pointermove", move, { passive: true }); document.addEventListener("pointerout", leave); document.addEventListener("pointerdown", press);

  // ---- plate solve
  const S = { on: false, shown: false, goal: 0, amt: 0, prev: 0, raf: 0, t0: 0, img: null, src: null, old: "", wait: 0 };
  const RIB = 20; let box = null, cv, cx, liq, line, head;
  function build() {
    if (box && box.isConnected) return;
    box = document.createElement("div"); box.className = "ws-solve"; box.setAttribute("role", "status");
    const w = '<svg viewBox="0 0 200 20" preserveAspectRatio="none"><path d="M0 8Q25 -4 50 8T100 8T150 8T200 8V20H0Z"/></svg>';
    box.innerHTML = '<canvas></canvas><div class="mid"><div class="ws-orb"><div class="liq">' + w + w + '</div></div><b>Solving</b><span></span></div>';
    const e = model.get("emblem"); if (e) { const i = new Image(); i.src = e; i.alt = ""; box.querySelector(".ws-orb").appendChild(i); }
    document.body.appendChild(box); cv = box.querySelector("canvas"); head = box.querySelector("b"); cx = cv.getContext("2d"); liq = box.querySelector(".liq"); line = box.querySelector("span");
  }
  const body = () => { const b = q(".aletheia.ws .ws-body.img"); if (!b) return null; const r = b.getBoundingClientRect(); return r.width > 80 && r.height > 80 ? r : null; };
  const viewer = () => { const all = document.querySelectorAll(".aletheia.ws .ws-win .ws-body.img canvas[id^='M']"); return all.length ? all[all.length - 1] : null; };
  function show() {
    const r = body(); if (!S.on || S.shown || plain() || !r || (root().dataset.win || "image") !== "image" || q(".ws-cw.open")) return;
    build(); S.shown = true; S.src = null; S.goal = 1; S.amt = 0; head.textContent = "Solving"; line.textContent = ""; box.classList.toggle("night", root().classList.contains("night"));
    box.style.display = "block"; requestAnimationFrame(() => box && box.classList.add("on")); kick();
  }
  function hide() { S.shown = false; S.goal = S.amt = 0; S.src = null; if (S.raf) cancelAnimationFrame(S.raf); S.raf = 0; if (box) { box.classList.remove("on"); box.style.display = "none"; } }
  function kick() { if (!S.raf) { S.prev = performance.now(); S.raf = requestAnimationFrame(frame); } }
  function frame(t) {
    S.raf = 0; const r = body(); if (!S.shown || !r) { if (S.shown) hide(); return; }
    const dt = Math.min(.05, (t - S.prev) / 1000 || .016); S.prev = t;
    S.amt = S.goal > S.amt ? Math.min(S.goal, S.amt + dt * 2.2) : Math.max(S.goal, S.amt - dt * 1.7);
    Object.assign(box.style, { left: r.x + "px", top: r.y + "px", width: r.width + "px", height: r.height + "px" });
    const k = Math.min(1.5, devicePixelRatio || 1), W = Math.round(r.width * k), H = Math.round(r.height * k);
    if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
    cx.setTransform(k, 0, 0, k, 0, 0); cx.clearRect(0, 0, r.width, r.height);
    let src = S.src, iw, ih, X, Y, w, h;
    if (src) { const c = src.getBoundingClientRect(); iw = src.width; ih = src.height; X = c.x - r.x; Y = c.y - r.y; w = c.width; h = c.height; }   // clearing onto the real viewer
    else { cx.fillStyle = `rgba(11,11,12,${.97 * Math.min(1, S.amt * 2)})`; cx.fillRect(0, 0, r.width, r.height); src = S.img;
      if (src) { iw = src.naturalWidth; ih = src.naturalHeight; const f = Math.min((r.width - 24) / iw, (r.height - 24) / ih); w = iw * f; h = ih * f; X = (r.width - w) / 2; Y = (r.height - h) / 2; } }
    if (src && iw && w > 10) { try { for (let x = 0; x < w; x += RIB) {
      const e = S.goal ? x / w : 1 - x / w, a = Math.max(0, Math.min(1, S.amt * 1.6 - e * .6)), v = a * a * (3 - 2 * a); if (v < .003) continue;
      const rw = Math.min(RIB, w - x), sw = Math.min(w, rw * (1 + 3.4 * v)), sx = Math.max(0, Math.min(w - sw, x + rw / 2 - sw / 2));
      cx.drawImage(src, sx * iw / w, 0, sw * iw / w, ih, X + x, Y, rw + .5, h);
      const g = cx.createLinearGradient(X + x, 0, X + x + rw, 0); g.addColorStop(0, `rgba(255,255,255,${.26 * v})`); g.addColorStop(.18, "rgba(255,255,255,0)");
      g.addColorStop(.7, `rgba(0,0,0,${.1 * v})`); g.addColorStop(1, `rgba(0,0,0,${.42 * v})`); cx.fillStyle = g; cx.fillRect(X + x, Y, rw, h); } } catch (err) { S.img = null; if (S.src) { hide(); return; } } }
    if (!S.goal && S.amt <= 0) { hide(); return; }
    if (S.amt !== S.goal || S.fresh) { S.fresh = false; kick(); }
  }
  function solved(ok) {
    S.on = false; if (!S.shown) return; const fin = () => { if (!S.shown) return; box.classList.remove("on"); S.goal = 0; kick(); };
    if (!ok) { fin(); return; }
    liq.style.height = "100%"; const t = performance.now();
    (function look() { const v = viewer(); if (S.on || !S.shown) return;      // wait (at most 3 s) for the new viewer to be drawn
      if (v && v.id !== S.old && v.width > 20) { setTimeout(() => { S.src = v; fin(); }, 180); return; }
      if (performance.now() - t > 3000) { hide(); return; } setTimeout(look, 80); })();
  }
  model.on("msg:custom", (m) => { if (!m) return;
    if (m.solve === 1) { const v = viewer(); S.old = v ? v.id : ""; S.on = true; S.t0 = performance.now(); S.img = null; if (S.shown) hide(); clearTimeout(S.wait); S.wait = setTimeout(show, 250); }
    if (m.preview) { const i = new Image(); i.onload = () => { if (S.on) { S.img = i; S.fresh = true; if (S.shown) kick(); } }; i.src = m.preview; }
    if (m.solve === 0) { clearTimeout(S.wait); solved(!!m.ok); } });

  // ---- three times a second: the drop of the view switch, which light is working, how full the drops are
  const set = (el, k, v) => { if (el && el.style.getPropertyValue(k) !== v) el.style.setProperty(k, v); };
  const USES = [["Engine", /whole-sky|local solve|astrometry\.net engine|matching the/i], ["ASTAP", /ASTAP/], ["Gaia", /gaia/i], ["Library", /library/i],
    ["CDS", /simbad|vizier|catalogue|survey|cutout|images done|cds/i], ["Nova key", /astrometry\.net \(|sending a reduced|website/i]];
  function beat() {
    const r = root(); if (!r) return;
    const seg = r.querySelector(".ws-seg"), on = seg && (seg.querySelector(".ws-to-" + (r.dataset.view || "live")) || seg.querySelector("button"));
    if (on && on.offsetWidth) { set(seg, "--dx", on.offsetLeft + "px"); set(seg, "--dw", on.offsetWidth + "px"); }
    const txt = [...r.querySelectorAll(".ws-status .al-status, .ws-status .ws-mstatus")].map((e) => e.textContent).join(" ").replace(/\s+/g, " ").trim();
    const busy = !!r.dataset.busy || S.on, found = S.on && /Centre RA/i.test(txt), doing = found ? "simbad" : txt.slice(0, 110);
    r.querySelectorAll(".lt").forEach((l) => { const u = USES.find((x) => l.dataset.k.startsWith(x[0])); l.classList.toggle("work", !!(busy && u && u[1].test(doing))); });
    const pct = r.querySelector(".ws-status .ws-pct"); let p = pct ? parseFloat(pct.textContent) : 40;
    if (S.shown && S.on) { const s = (performance.now() - S.t0) / 1000; p = /reading/i.test(txt) ? 12 : /looking up|position/i.test(txt) ? 22 : 30 + 62 * (1 - Math.exp(-s / 12));
      if (found) p = 94;
      liq.style.height = p + "%"; let say = found ? "Marking the known objects in it" : txt.replace(/\s*\(.*$/, "").replace(/\.{2,}$/, "").slice(0, 90);
      say = say.charAt(0).toUpperCase() + say.slice(1); if (line.textContent !== say) line.textContent = say;
      const h = found ? "Solved" : "Solving"; if (head.textContent !== h) head.textContent = h; }
    set(r, "--p", String(Math.round(p)));
  }
  const timer = setInterval(beat, 320); setTimeout(beat, 60);
  const first = setInterval(() => { const r = root(); if (!r) return; clearInterval(first); if (store("aletheia.plain") === "1") r.classList.add("plain"); beat(); }, 100);
  window.__aletheiaGlass = { stop() { clearInterval(timer); clearInterval(first); hide(); document.removeEventListener("pointermove", move); document.removeEventListener("pointerout", leave); document.removeEventListener("pointerdown", press); } };
}
export default { render };
"""


def _widget_class():
    import anywidget
    import traitlets

    class Glass(anywidget.AnyWidget):
        """The browser side of the glass finish."""
        _esm = ESM
        emblem = traitlets.Unicode("").tag(sync=True)
    return Glass


def install(ui, base):
    """Returns the widget to put in the page; hooks the plate solve and the status lights. Never stops the app."""
    import aletheia_app as app_mod
    w = _widget_class()(emblem=app_mod._emblem_uri(base) or "")
    w.layout.display = "none"

    def hook(event, *a):
        if event == "start":
            w.send({"solve": 1})
        elif event == "preview":
            w.send({"preview": preview_uri(*a)})
        else:
            w.send({"solve": 0, "ok": event == "solved"})
    ui._solve_hook = hook
    plain = ui._services
    ui._services = lambda: lights(plain())
    if ui.services.value:
        ui.services.value = lights(ui.services.value)
    return w
