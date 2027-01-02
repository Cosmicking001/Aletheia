"""
aletheia_glass: the liquid glass finish of the workspace (Session 45).

Only the look of a few things that were already there, in the browser, never the data:
- the toolbar buttons, the view switch (a drop slides to the chosen view) and the Night button
- the status lights (Engine, Nova key, ...) as glass pills that say what they mean, and the step lights
- Solve, Run all and Night: a slow silver rim that bends under the mouse or a finger (assets/ring.js, source in ring_src)
- the plate-solve loading: your emblem in a voice ring over your faint picture; it fades onto the real viewer
- Geist for everything and Geist Mono for coordinates (kept with the app, so they work offline)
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
    """Session 49: one family for everything, Geist, and its own Geist Mono for coordinates (both SIL OFL, kept with the app)."""
    out = ""
    for name, file in (("Aletheia Sans", "geist.woff2"), ("Aletheia Mono", "geist-mono.woff2"), ("Mona Sans", "mona-sans.woff2"), ("Monaspace Neon", "monaspace-neon.woff2")):
        try:
            data = base64.b64encode((HERE / "assets" / file).read_bytes()).decode()
        except OSError:
            continue       # the fallbacks named beside it are used
        out += (f"@font-face{{font-family:'{name}';font-weight:100 900;font-display:swap;{'font-stretch:75% 125%;' if name == 'Mona Sans' else ''}"
                f"src:url(data:font/woff2;base64,{data}) format('woff2');}}")
    return out


CSS = r"""
/* ---- one typeface: Geist, in 12, 13, 14, 15 and 18 px only ---- */
.aletheia.ws { --wsd:var(--wui); }
.aletheia.ws button, .aletheia.ws .ws-menubar button.ws-mb, .aletheia.ws .ws-menubar button.ws-mi, .aletheia.ws .ws-h,
.aletheia.ws .ws-pt, .aletheia.ws .ws-step, .aletheia.ws .ws-brand, .aletheia.ws .al-svc, .aletheia.ws .al-svc span,
.aletheia.ws .ws-cw-title, .aletheia.ws .ws-insp .al-title, .ws-solve { font-family:var(--wsd) !important; }
.aletheia.ws button { font-size:13px !important; }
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
/* the three silver buttons: the rim and the dark fill are drawn behind the label */
ON .ws-tools button.has-metal { isolation:isolate; overflow:visible !important; background:none !important; box-shadow:none !important; touch-action:manipulation; }
.ws-metal, .ws-metal * { pointer-events:none !important; } .ws-metal { position:absolute; inset:0; z-index:-1; border-radius:16px; }
ON .ws-tools button.has-metal::after { content:""; position:absolute; inset:0; border-radius:inherit; pointer-events:none; opacity:var(--h);
  transition:opacity .35s; animation:none; background:radial-gradient(circle 32px at var(--x) var(--y),rgba(255,255,255,.26),transparent); }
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
ON .ws-tools button.has-metal.rip::after { animation:none; }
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
  font-size:12px; font-weight:500; color:#C6CACF; white-space:nowrap; line-height:1; cursor:default; outline-offset:2px; }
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
  background:linear-gradient(0deg,rgba(214,218,226,.5) calc(var(--p,40)*1%),rgba(255,255,255,.10) calc(var(--p,40)*1% + 4%));
  box-shadow:inset 0 1px 1px rgba(255,255,255,.55),inset 0 0 0 1px rgba(255,255,255,.28); }
ON .ws-status .al-loader img { position:absolute; inset:3px; width:16px !important; height:16px !important; animation:none;
  filter:brightness(0) invert(1); }

/* ---- plate solve: your emblem in the voice ring, over your faint picture ---- */
.ws-solve { position:fixed; z-index:45; pointer-events:none; overflow:hidden; display:none; color:#F3F3F3; background:#0B0B0C; opacity:0; transition:opacity .25s; }
.ws-solve.on { opacity:1; } .ws-solve.bye { opacity:0; transition:opacity .8s .35s ease; }
.ws-solve .ghost { position:absolute; inset:12px; background:center/contain no-repeat; opacity:0; transition:opacity .6s;
  -webkit-mask:radial-gradient(closest-side,#000 40%,transparent); mask:radial-gradient(closest-side,#000 40%,transparent); }
.ws-solve .ghost.in { opacity:.3; }
.ws-solve .mid { position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center; text-shadow:0 1px 8px #000; }
.ws-solve .ringbox { position:relative; width:290px; height:290px; flex:none; margin:-40px 0 -18px; } .ws-solve .ringbox > div { position:absolute; inset:0; }
.ws-solve .logo { position:absolute; left:50%; top:50%; width:116px; height:116px; margin:-58px; background:linear-gradient(#fff,#D9D5EE); will-change:transform;
  -webkit-mask:var(--emblem) center/contain no-repeat; mask:var(--emblem) center/contain no-repeat; }
.ws-solve b { font-size:18px; font-weight:600; } .ws-solve .say { font-size:13px; color:#D6DADE; max-width:560px; min-height:20px; margin-top:4px; }
.ws-solve small { font-size:13px; color:#A5ABB2; margin-top:3px; font-variant-numeric:tabular-nums; }

/* ---- Session 48: the quiet silver edge (workspace, actions, window bar): one faint glint, slowly travelling ---- */
ON .ws-body button, ON .ws-acts button, ON .ws-secs button, ON .ws-wt button:not(.ws-go-image):not(.ws-go-field), ON .ws-cw-body button {
  position:relative; border-radius:15px !important; border:0 !important; color:#EDEFF1 !important;
  background:radial-gradient(ellipse 70% 50% at 50% 0,rgba(255,255,255,.12),transparent),linear-gradient(180deg,rgba(255,255,255,.13),rgba(255,255,255,.035) 50%,rgba(255,255,255,.07)) !important;
  box-shadow:inset 0 1px 0 rgba(255,255,255,.17),inset 0 -1px 0 rgba(255,255,255,.06),0 2px 6px rgba(0,0,0,.35) !important; }
ON .ws-body button:hover, ON .ws-acts button:hover, ON .ws-secs button:hover, ON .ws-wt button:not(.ws-go-image):not(.ws-go-field):hover {
  background:radial-gradient(ellipse 70% 50% at 50% 0,rgba(255,255,255,.2),transparent),linear-gradient(180deg,rgba(255,255,255,.2),rgba(255,255,255,.07) 50%,rgba(255,255,255,.11)) !important; }
ON .ws-body button:active, ON .ws-acts button:active, ON .ws-secs button:active { transform:scale(.97); }
ON .ws-body button::after, ON .ws-acts button::after, ON .ws-secs button.has::after, ON .ws-wt button:not(.ws-go-image):not(.ws-go-field)::after {
  content:""; position:absolute; inset:0; border-radius:inherit; padding:1px; pointer-events:none;
  background:linear-gradient(100deg,rgba(214,220,230,.16) 0 30%,rgba(238,242,250,.62) 44%,rgba(170,186,214,.34) 52%,rgba(214,220,230,.16) 66% 100%) 0 0/300% 100%;
  -webkit-mask:linear-gradient(#000 0 0) content-box exclude,linear-gradient(#000 0 0); mask:linear-gradient(#000 0 0) content-box exclude,linear-gradient(#000 0 0);
  background-position:60% 0; }
ON button.glint::after { animation:wsSilver 5s linear 1; }
@keyframes wsSilver { from { background-position:150% 0; } to { background-position:-150% 0; } }
.aletheia.ws.night .ws-body button, .aletheia.ws.night .ws-acts button, .aletheia.ws.night .ws-secs button, .aletheia.ws.night .ws-cw-body button { background:#1F0909 !important; color:#D9534D !important; box-shadow:inset 0 0 0 1px #3A1212 !important; }
.aletheia.ws.night .ws-body button::after, .aletheia.ws.night .ws-acts button::after, .aletheia.ws.night .ws-secs button::after, .aletheia.ws.night .ws-wt button::after { display:none !important; }

/* ---- Session 49: Run all as one line of beads, no boxes. Colours are the voice ring's own ---- */
.nv-known { --n:255,104,118; --a:255,80,170; --b:255,110,120; --c:255,150,90; } .nv-maybe { --n:255,190,96; --a:255,110,120; --b:255,170,90; --c:255,214,120; }
.nv-new { --n:92,224,150; --a:90,120,255; --b:60,190,240; --c:92,224,150; } .nv-none { --n:176,184,194; --a:150,158,170; --b:200,206,214; --c:150,158,170; }
.runcard { max-width:860px; font-size:13px; color:#E9EBED; }
.rc-h { display:grid; grid-template-columns:minmax(0,1fr) auto auto; align-items:center; column-gap:16px; margin:0 2px 16px; }
.rc-h b { display:block; font:600 18px/1.25 "Aletheia Sans","Segoe UI",sans-serif; letter-spacing:-.01em !important; color:#fff; overflow-wrap:anywhere; } .rc-h small { display:block; margin-top:2px; font-size:12px; color:#8F969F; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.rc-s { font:500 13px/1.3 "Aletheia Sans","Segoe UI",sans-serif; color:#E9EBED; text-align:right; } .rc-s span { margin-left:10px; font-weight:400; color:#8F969F; font-variant-numeric:tabular-nums; }
.aletheia.ws .rc-t { display:inline-flex; align-items:center; justify-content:center; width:28px; height:28px; border-radius:50%; cursor:pointer; color:#A7ACB2; } .rc-t:hover { background:rgba(255,255,255,.08); color:#fff; } .rc-t:focus-visible { outline:2px solid #fff; } .rc-t svg { width:16px; height:16px; }
.rc-g { position:relative; } .rc-f { margin:12px 2px 0; font-size:12px; color:#8F969F; }
.rc-g::before,.rc-g > u { content:""; position:absolute; border-radius:2px; } .rc-g::before { background:rgba(255,255,255,.09); } .rc-g > u { background:linear-gradient(100deg,#eef1f5,#8d95a1,#f4f6f9,#7f8794,#dfe3e9); } .rc-g > u.has-lq { background:none; }
.rt { cursor:default; } .rt-h { font-size:13px; color:#B4B9BF; } .rt-b { font:600 13px/1.35 "Aletheia Sans","Segoe UI",sans-serif; color:#fff; font-variant-numeric:tabular-nums; } .rt-n { font-size:13px; line-height:1.45; color:#A7ACB2; overflow-wrap:anywhere; }
.rt[data-go]:not([data-go=""]) { cursor:pointer; }
/* the drops: still metal here, living metal painted over it by assets/liquid.js */
.rt > i { position:relative; z-index:1; justify-self:center; align-self:center; width:12px; height:12px; border-radius:50%; background:radial-gradient(circle at 34% 28%,#fff,#c3c9d2 38%,#6d7582 78%,#aab1bc); }
.rt.look { --n:255,196,112; --a:255,110,90; --b:255,176,80; --c:255,226,150; } .rt.look > i, .rt.nv-known > i, .rt.nv-maybe > i, .rt.nv-new > i { background:radial-gradient(circle at 34% 28%,#fff,rgb(var(--n)) 45%,rgb(var(--a)) 90%); }
.rt.look .rt-b, .rt.nv-known .rt-b, .rt.nv-maybe .rt-b, .rt.nv-new .rt-b { color:rgb(var(--n)); }
.rt.todo > i { width:9px; height:9px; background:#3a3f46; } .rt.todo .rt-h, .rt.todo .rt-b { color:#7C838C; font-weight:400; }
.rt.on > i { width:18px; height:18px; margin:-3px; background:conic-gradient(#ff5c9e,#7561ff,#479eff,#ff5c9e); -webkit-mask:radial-gradient(closest-side,transparent 56%,#000 62%); mask:radial-gradient(closest-side,transparent 56%,#000 62%); animation:wsTurn 1.8s linear infinite; }
.has-lq { background:none !important; animation:none !important; -webkit-mask:none !important; mask:none !important; } .aletheia.ws.ws canvas.lq.lq { position:absolute !important; inset:0 !important; width:100% !important; height:100% !important; max-width:none !important; max-height:none !important; margin:0 !important; border-radius:0 !important; display:block !important; pointer-events:none; }
@keyframes wsTurn { to { transform:rotate(360deg); } }
/* no living metal (night, effects off, no WebGL): a thin line and small still beads */
.aletheia.ws:not([data-run="line"]) .rc-g > u:not(.has-lq) { clip-path:inset(4px 0 round 1px); } .aletheia.ws[data-run="line"] .rc-g > u:not(.has-lq) { clip-path:inset(0 4px round 1px); } .aletheia.ws.night .rt:not(.on) > i, .aletheia.ws.night .nv > i { transform:scale(.8); }
.aletheia.ws.night .rt.on > i { background:#D9534D !important; }
.aletheia.ws .rt > i.has-lq { background:#0c0c0d !important; }      /* the rail stops at the ring */
/* rail (across) */
.aletheia.ws:not([data-run="line"]) .rc-g { display:grid; grid-template-columns:repeat(8,minmax(0,1fr)); padding-bottom:58px; }
.aletheia.ws:not([data-run="line"]) .rc-g::before { top:14px; left:6.25%; right:6.25%; height:2px; } .aletheia.ws:not([data-run="line"]) .rc-g > u { top:10px; left:6.25%; height:10px; width:calc(87.5% * var(--f)); }
.aletheia.ws:not([data-run="line"]) .rt { display:grid; grid-template-rows:30px 36px auto; justify-items:center; text-align:center; padding:0 5px 10px; } .aletheia.ws:not([data-run="line"]) .rt-h { line-height:1.3; align-self:center; text-wrap:balance; } .aletheia.ws:not([data-run="line"]) .rt-b { text-wrap:balance; }
.aletheia.ws:not([data-run="line"]) .rt-n { position:absolute; left:2px; right:2px; bottom:0; height:48px; display:flex; align-items:center; padding:0 14px; border-radius:12px; background:rgba(255,255,255,.045); text-align:left; opacity:0; pointer-events:none; transition:opacity .18s; } .aletheia.ws:not([data-run="line"]) .rt-n:empty { display:none; }
.aletheia.ws:not([data-run="line"]) .rc-g:not(:hover) .rt.pick .rt-n, .aletheia.ws:not([data-run="line"]) .rc-g:hover .rt:hover .rt-n, .aletheia.ws:not([data-run="line"]) .rc-g:hover:not(:has(.rt:hover .rt-n:not(:empty))) .rt.pick .rt-n { opacity:1; }
.aletheia.ws:not([data-run="line"]) .rt[data-go]:not([data-go=""]):hover .rt-h { color:#fff; }
/* line (down) */
.aletheia.ws[data-run="line"] .rc-g::before { left:15px; top:21px; bottom:21px; width:2px; } .aletheia.ws[data-run="line"] .rc-g > u { left:11px; top:21px; width:10px; height:calc((100% - 42px) * var(--f)); }
.aletheia.ws[data-run="line"] .rt { position:relative; display:grid; grid-template-columns:32px 146px 138px minmax(0,1fr); align-items:center; min-height:42px; border-radius:12px; padding-right:12px; } .aletheia.ws[data-run="line"] .rt-b { padding-right:8px; } .aletheia.ws[data-run="line"] .rt-n { font-size:12px; line-height:1.4; display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden; }
.aletheia.ws[data-run="line"] .rt[data-go]:not([data-go=""]):hover { background:rgba(255,255,255,.055); }

/* ---- Session 49: the verdict, a slim liquid metal capsule in the voice ring's colours ---- */
.aletheia.ws .al-card.nvw { margin:12px 14px 2px !important; padding:0 !important; border:0 !important; background:none !important; box-shadow:none !important; animation:none; }
.nv { position:relative; isolation:isolate; display:flex; align-items:center; gap:12px; min-height:48px; box-sizing:border-box; padding:6px 20px 7px 14px; border-radius:24px; background:linear-gradient(180deg,#2c3035,#17191b 55%,#222528) !important; }
.nv::before, .nv::after { content:""; position:absolute; inset:0; border-radius:inherit; pointer-events:none; -webkit-mask:linear-gradient(#000 0 0) content-box exclude,linear-gradient(#000 0 0); mask:linear-gradient(#000 0 0) content-box exclude,linear-gradient(#000 0 0); }
.nv::before { z-index:-1; padding:1.6px; background:linear-gradient(100deg,#f5f7fa,#7c8490 18%,#e4e8ee 34%,#6f7783 52%,#f5f7fa 68%,#8a929e 84%,#eef1f5); }
.nv.has-metal::before { display:none; } .nv .ws-metal { z-index:-1; border-radius:24px; }
/* the verdict's colour lies over the flowing metal: strongest at the two ends, silver between, drifting slowly */
.nv::after { padding:2px; mix-blend-mode:hard-light; background:linear-gradient(100deg,rgba(var(--a),.95),rgba(var(--b),.8) 16%,rgba(var(--a),.95) 33%,transparent 46% 55%,rgba(var(--c),.95) 67%,rgba(var(--b),.8) 83%,rgba(var(--c),.95)) 0 0/150% 100%; animation:nvDrift 11s ease-in-out infinite alternate; }
@keyframes nvDrift { to { background-position:100% 0; } } .nv.nv-none::after { display:none; }
.nv > i { position:relative; flex:none; width:13px; height:13px; border-radius:50%; background:radial-gradient(circle at 34% 28%,#fff,rgb(var(--n)) 46%,rgb(var(--a)) 92%); }
.nv > div { min-width:0; } .nv-k { display:block; font:500 12px/1.35 "Aletheia Sans","Segoe UI",sans-serif; color:rgb(var(--n)); } .nv b { display:block; font:600 15px/1.3 "Aletheia Sans","Segoe UI",sans-serif; color:#fff; overflow-wrap:anywhere; }
.nv-s { margin:9px 4px 0 14px; font-size:13px; line-height:1.5; color:#C9CDD2; }
.aletheia.ws .al-card.gc { margin:9px 14px 0 !important; padding:12px 15px 13px !important; border:0 !important; border-radius:14px !important; font-size:13px !important; overflow-wrap:anywhere;
  background:linear-gradient(180deg,rgba(255,255,255,.085),rgba(255,255,255,.03) 55%,rgba(255,255,255,.05)) !important; box-shadow:inset 0 1px 0 rgba(255,255,255,.17),inset 0 0 0 1px rgba(255,255,255,.045) !important; }
.aletheia.ws .al-card.gc:last-child { margin-bottom:14px !important; } .aletheia.ws .al-card.gc h4 { font:600 13px "Aletheia Sans","Segoe UI",sans-serif !important; color:#F3F3F3 !important; margin:0 0 7px !important; }
.vr { display:grid; grid-template-columns:98px 1fr; gap:10px; padding:4px 0; line-height:1.45; } .vr + .vr { border-top:1px solid rgba(255,255,255,.07); } .vr.one { grid-template-columns:1fr; }
.vr span { color:#A7ACB2; } .vr b { font-weight:500; color:#EDEFF1; } .gc details { margin-top:7px; } .gc summary { cursor:pointer; color:#BEC3C9; font-size:13px; }
.aletheia.ws.night .nv-known, .aletheia.ws.night .nv-maybe, .aletheia.ws.night .nv-new, .aletheia.ws.night .nv-none { --n:190,62,56; }
.aletheia.ws.night .nv { background:#180707 !important; box-shadow:inset 0 0 0 1px #6E2622 !important; } .aletheia.ws.night .nv::before, .aletheia.ws.night .nv::after { display:none; } .aletheia.ws.night .rt > i, .aletheia.ws.night .nv > i { background:#B2433E !important; box-shadow:none !important; } .aletheia.ws.night .rt.todo > i { background:#4A1512 !important; } .aletheia.ws.night .rc-g > u { background:#8E3330; } .aletheia.ws.night .rt:hover { background:#1F0909 !important; } .aletheia.ws.night .al-card.gc { background:#140606 !important; box-shadow:inset 0 0 0 1px #2C0D0D !important; }
.aletheia.ws.night .runcard *, .aletheia.ws.night .al-card *, .aletheia.ws.night .ms *, .aletheia.ws.night .bk * { color:#D9534D !important; text-shadow:none !important; } .aletheia.ws.night .rt-h i, .aletheia.ws.night .nv-k i { background:#B2433E !important; box-shadow:none !important; }

/* ---- a short notice under the toolbar ---- */
.ws-notice { position:fixed; z-index:400; left:50%; top:92px; transform:translate(-50%,-12px); max-width:min(640px,90vw); padding:11px 20px; border-radius:22px;
  font:500 13px "Aletheia Sans","Segoe UI",system-ui,sans-serif; color:#F3F3F3; background:#30343A; box-shadow:inset 0 1px 0 rgba(255,255,255,.45),0 8px 26px rgba(0,0,0,.6);
  opacity:0; visibility:hidden; pointer-events:none; transition:opacity .2s,transform .35s cubic-bezier(.3,1.4,.4,1),visibility 0s .35s; }
.ws-notice.on { opacity:1; visibility:visible; transform:translate(-50%,0); transition-delay:0s; }
.ws-notice.night { background:#2A0B0B; color:#D9534D; box-shadow:0 0 0 1px #6E2622; }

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
.ws-solve.night { background:#050101; } .ws-solve.night b, .ws-solve.night .say, .ws-solve.night small { color:#D9534D; } .ws-solve.night .logo { background:#A8403A; }
.ws-solve.night .ghost { filter:grayscale(1) sepia(1) hue-rotate(-38deg) saturate(6) brightness(.5); }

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
  window.aletheiaFx = () => { const r = root(); if (!r) return; const off = r.classList.toggle("plain"); store("aletheia.plain", off ? "1" : "0"); if (off) hide(); rims(); };
  // the light in a button follows the mouse; the button leans up to 3 px towards it
  const btn = (e) => { const b = e.target.closest ? e.target.closest(".ws-tools button") : null; return b && !b.disabled && !plain() ? b : null; };
  let last = null;      // (a button disabled while the mouse is on it never reports that the mouse left)
  const rest = (b) => { for (const [k, v] of [["--h", "0"], ["--mx", "0px"], ["--my", "0px"]]) b.style.setProperty(k, v); };
  const move = (e) => { const b = btn(e); if (last && last !== b) { rest(last); last = null; } if (!b) return; last = b; const r = b.getBoundingClientRect(), x = (e.clientX - r.x) / r.width, y = (e.clientY - r.y) / r.height, s = b.style;
    s.setProperty("--x", 100 * x + "%"); s.setProperty("--y", 100 * y + "%"); s.setProperty("--h", "1");
    if (!b.closest(".ws-seg")) { s.setProperty("--mx", (x - .5) * 6 + "px"); s.setProperty("--my", (y - .5) * 4 + "px"); } };
  const leave = (e) => { const b = e.target.closest ? e.target.closest(".ws-tools button") : null; if (b && !b.contains(e.relatedTarget)) rest(b); };
  const press = (e) => { const b = btn(e); if (!b || b.closest(".ws-seg")) return; b.classList.remove("rip"); void b.offsetWidth; b.classList.add("rip"); setTimeout(() => b.classList.remove("rip"), 520);
    const m = metal.get(b); if (!m) return; move(e); m.press();
    if (e.pointerType !== "mouse") { say("pointermove", e); setTimeout(() => { say("pointerleave", { clientX: -999, clientY: -999 }); rest(b); }, 420); } };   // a tap sends no move by itself
  const say = (t, e) => document.dispatchEvent(new PointerEvent(t, { clientX: e.clientX, clientY: e.clientY, pointerType: "touch" }));
  // the silver rims; off at night, without liquid effects, and where the browser has no WebGL
  const metal = new Map(); let noMetal = typeof AletheiaRing === "undefined";
  function rims() {
    const r = root(), want = !noMetal && r && !plain() && !r.classList.contains("night");
    for (const [b, m] of metal) if (!want || !b.isConnected || !b.contains(m.host)) { try { m.stop(); } catch (e) {} b.classList.remove("has-metal"); metal.delete(b); }
    if (!want) return;
    for (const [s, circle] of [[".ws-tools button.ic-solve", 0], [".ws-tools button.ic-run", 0], [".ws-tools button.ws-night-btn", 1], [".ws-insp .nv", 0], [".pv-finds .fd-g", 1]]) { const b = r.querySelector(s); if (!b || metal.has(b) || !b.offsetWidth) continue;
      try { const m = AletheiaRing.metal(b, !!circle); if (!m) { noMetal = true; return; } metal.set(b, m); b.classList.add("has-metal"); } catch (e) { noMetal = true; b.querySelectorAll(".ws-metal").forEach((x) => x.remove()); return; } }
  }
  let nextShine = 0, shineAt = 0;                 // Session 49: the slow shine visits one button at a time
  function shine() {
    const r = root(), now = performance.now(); if (!r || plain() || now < nextShine || document.hidden) return; nextShine = now + 1700;
    const all = [...r.querySelectorAll(".ws-acts button, .ws-secs button.has, .ws-body.img button, .ws-wt button:not(.ws-go-image):not(.ws-go-field)")].filter((b) => b.offsetWidth); if (!all.length) return;
    const b = all[shineAt++ % all.length]; b.classList.add("glint"); setTimeout(() => b.classList.remove("glint"), 5100);
  }
  document.addEventListener("pointermove", move, { passive: true }); document.addEventListener("pointerout", leave); document.addEventListener("pointerdown", press);

  // ---- plate solve
  const S = { on: false, shown: false, t0: 0, end: 0, img: null, old: "", wait: 0, raf: 0, off: null, lv: .3 };
  let box = null, line, head, secs, logo;
  const clamp = (x) => Math.min(1, Math.max(0, x));
  // a calm, speech-like level for the ring: slow phrases with quicker syllables inside
  const speech = (t) => clamp(.34 + .2 * Math.sin(t * 1.15) * Math.sin(t * .43 + 1) + .2 * Math.abs(Math.sin(t * 2.9 + 1.3 * Math.sin(t * .8))) + .08 * Math.sin(t * 6.1));
  function build() {
    if (box && box.isConnected) return;
    box = document.createElement("div"); box.className = "ws-solve"; box.setAttribute("role", "status"); box.style.display = "none";
    box.innerHTML = '<div class="ghost"></div><div class="mid"><div class="ringbox"><div class="rg"></div><i class="logo"></i></div><b>Solving</b><span class="say"></span><small></small></div>';
    const e = model.get("emblem"); logo = box.querySelector(".logo"); if (e) logo.style.setProperty("--emblem", `url("${e}")`); else logo.style.display = "none";
    document.body.appendChild(box); head = box.querySelector("b"); line = box.querySelector(".say"); secs = box.querySelector("small");
  }
  const body = () => { const b = q(".aletheia.ws .ws-body.img"); if (!b) return null; const r = b.getBoundingClientRect(); return r.width > 80 && r.height > 80 ? r : null; };
  const free = () => { const r = root(); return r && !plain() && body() && (r.dataset.win || "image") === "image" && !q(".ws-cw.open"); };
  const viewer = () => { const all = document.querySelectorAll(".aletheia.ws .ws-win .ws-body.img canvas[id^='M']"); return all.length ? all[all.length - 1] : null; };
  function place() { const r = body(); if (!box || !r) return; Object.assign(box.style, { left: r.x + "px", top: r.y + "px", width: r.width + "px", height: r.height + "px" }); }
  function ghost() { const g = box && box.querySelector(".ghost"); if (g && S.img) { g.style.backgroundImage = `url("${S.img}")`; g.classList.add("in"); } }
  function show() {
    if (!S.on || S.shown || !free()) return;
    build(); S.shown = true; S.end = 0; head.textContent = "Solving"; line.textContent = ""; box.classList.remove("bye"); const n = root().classList.contains("night"); box.classList.toggle("night", n); S.night = n;
    box.querySelector(".ghost").classList.remove("in"); place(); ghost(); box.style.display = "block";
    const rg = box.querySelector(".rg"), fresh = document.createElement("div"); rg.replaceChildren(fresh);
    try { S.off = AletheiaRing.ring(fresh, { level: () => S.lv, night: n }); } catch (e) { S.off = null; }      // without the ring the emblem alone still says it is working
    requestAnimationFrame(() => box && box.classList.add("on")); if (!S.raf) S.raf = requestAnimationFrame(frame);
  }
  function hide() { S.shown = false; if (S.raf) cancelAnimationFrame(S.raf); S.raf = 0; if (S.off) { try { S.off(); } catch (e) {} S.off = null; } if (box) { box.classList.remove("on", "bye"); box.style.display = "none"; } }
  function frame(t) { S.raf = 0; if (!S.shown) return; S.lv = S.end ? clamp(1 - (t - S.end) / 1400) : speech((t - S.t0) / 1000); logo.style.transform = `scale(${1 + .04 * S.lv})`; S.raf = requestAnimationFrame(frame); }
  function solved(ok) {
    S.on = false; if (!S.shown) return;
    const bye = () => { if (!S.shown || S.on) return; S.end = performance.now(); box.classList.add("bye"); const mark = S.end; setTimeout(() => { if (S.end === mark && !S.on) hide(); }, 1250); };
    if (!ok) { hide(); return; }
    head.textContent = "Solved"; line.textContent = ""; const t = performance.now();
    (function look() { const v = viewer(); if (S.on || !S.shown) return;      // wait (at most 3 s) for the new viewer to be drawn
      if ((v && v.id !== S.old && v.width > 20) || performance.now() - t > 3000) { setTimeout(bye, 120); return; } setTimeout(look, 80); })();
  }
  model.on("msg:custom", (m) => { if (!m) return;
    if (m.notice) { let n = q(".ws-notice"); if (!n) { n = document.createElement("div"); n.className = "ws-notice"; n.setAttribute("role", "status"); document.body.appendChild(n); }
      n.textContent = m.notice; n.classList.toggle("night", !!root() && root().classList.contains("night")); void n.offsetWidth; n.classList.add("on"); clearTimeout(S.nt); S.nt = setTimeout(() => n.classList.remove("on"), 5200); }
    if (m.queue || m.solve === 1) { const n = q(".ws-notice"); if (n) n.classList.remove("on"); }
    if (m.queue) { S.on = true; S.queued = true; S.t0 = performance.now(); S.img = null; S.end = 0; clearTimeout(S.wait); if (S.shown) hide(); show(); }      // the earlier job is being stopped first
    if (m.solve === 1 && S.queued && S.shown) { S.queued = false; const v = viewer(); S.old = v ? v.id : ""; S.on = true; S.t0 = performance.now(); S.img = null; }
    else if (m.solve === 1) { S.queued = false; const v = viewer(); S.old = v ? v.id : ""; S.on = true; S.t0 = performance.now(); S.img = null; S.end = 0; if (S.shown) hide(); clearTimeout(S.wait); S.wait = setTimeout(show, 250); }
    if (m.preview) { if (S.on) { S.img = m.preview; if (S.shown) ghost(); } }
    if (m.solve === 0) { S.queued = false; clearTimeout(S.wait); solved(!!m.ok); } });

  // ---- three times a second: the drop of the view switch, which light is working, how full the drops are
  const set = (el, k, v) => { if (el && el.style.getPropertyValue(k) !== v) el.style.setProperty(k, v); };
  const USES = [["Engine", /whole-sky|local solve|astrometry\.net engine|matching the/i], ["ASTAP", /ASTAP/], ["Gaia", /gaia/i], ["Library", /library/i],
    ["CDS", /simbad|vizier|catalogue|survey|cutout|images done|cds/i], ["Nova key", /astrometry\.net \(|sending a reduced|website/i]];
  function beat() {
    const r = root(); if (!r) return;
    rims(); shine(); if (S.shown && !free()) hide(); else if (S.shown && S.night !== r.classList.contains("night")) { hide(); show(); } else if (S.shown) place(); else if (S.on && performance.now() - S.t0 > 400) show();
    const seg = r.querySelector(".ws-seg"), on = seg && (seg.querySelector(".ws-to-" + (r.dataset.view || "live")) || seg.querySelector("button"));
    if (on && on.offsetWidth) { set(seg, "--dx", on.offsetLeft + "px"); set(seg, "--dw", on.offsetWidth + "px"); }
    const txt = [...r.querySelectorAll(".ws-status .al-status, .ws-status .ws-mstatus")].map((e) => e.textContent).join(" ").replace(/\s+/g, " ").trim();
    const busy = !!r.dataset.busy || S.on, found = S.on && /Centre RA/i.test(txt), doing = found ? "simbad" : txt.slice(0, 110);
    r.querySelectorAll(".lt").forEach((l) => { const u = USES.find((x) => l.dataset.k.startsWith(x[0])); l.classList.toggle("work", !!(busy && u && u[1].test(doing))); });
    const pct = r.querySelector(".ws-status .ws-pct"); let p = pct ? parseFloat(pct.textContent) : 40;
    if (S.shown && S.on) { const s = (performance.now() - S.t0) / 1000; p = /reading/i.test(txt) ? 12 : /looking up|position/i.test(txt) ? 22 : 30 + 62 * (1 - Math.exp(-s / 12));
      if (found) p = 94;
      const sc = Math.floor(s) + " s"; if (secs.textContent !== sc) secs.textContent = sc; let say = found ? "Marking the known objects in it" : txt.replace(/\s*\(.*$/, "").replace(/\.{2,}$/, "").slice(0, 90);
      say = say.charAt(0).toUpperCase() + say.slice(1); if (line.textContent !== say) line.textContent = say;
      const h = found ? "Solved" : "Solving"; if (head.textContent !== h) head.textContent = h; }
    set(r, "--p", String(Math.round(p)));
  }
  const timer = setInterval(beat, 320); setTimeout(beat, 60);
  const first = setInterval(() => { const r = root(); if (!r) return; clearInterval(first); if (store("aletheia.plain") === "1") r.classList.add("plain"); beat(); }, 100);
  const liquid = typeof AletheiaLiquid === "undefined" ? null : AletheiaLiquid.start({ root, off: () => { const r = root(); return !r || r.classList.contains("plain") || r.classList.contains("night"); } });
  const layout = (v) => { const r = root(); if (r) r.dataset.run = v; }; setTimeout(() => layout(store("aletheia-run") || "rail"), 60);      // Run all across (rail) or down (line), remembered
  const swap = (e) => { const b = e.target.closest ? e.target.closest(".rc-t") : null; if (!b || (e.type === "keydown" && e.key !== "Enter" && e.key !== " ")) return; e.preventDefault(); e.stopPropagation(); const v = root().dataset.run === "line" ? "rail" : "line"; store("aletheia-run", v); layout(v); };
  document.addEventListener("click", swap); document.addEventListener("keydown", swap);
  window.__aletheiaGlass = { stop() { if (liquid) liquid.stop(); document.removeEventListener("click", swap); document.removeEventListener("keydown", swap); clearInterval(timer); clearInterval(first); hide(); for (const m of metal.values()) { try { m.stop(); } catch (e) {} } metal.clear(); document.removeEventListener("pointermove", move); document.removeEventListener("pointerout", leave); document.removeEventListener("pointerdown", press); } };
}
export default { render };
"""


def _ring():
    """assets/ring.js (the ring and the silver rims) and assets/liquid.js (the liquid metal of the results); without them the
    emblem, the glass buttons and the still metal of the styles are used."""
    out = ""
    for name in ("ring.js", "liquid.js", "eye.js"):
        try:
            out += (HERE / "assets" / name).read_text(encoding="utf-8") + "\n"
        except OSError:
            pass
    return out


def _widget_class():
    import anywidget
    import traitlets

    class Glass(anywidget.AnyWidget):
        """The browser side of the glass finish."""
        _esm = _ring() + ESM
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
        elif event == "queue":
            w.send({"queue": 1})
        elif event == "notice":
            w.send({"notice": str(a[0])})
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
