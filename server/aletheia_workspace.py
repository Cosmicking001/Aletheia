"""
aletheia_workspace: the workspace screen (Session 33).

A PixInsight-style workstation around the same engine and the same controls:
  menu bar (menus, service lights) / toolbar (go-to field, tools with Aletheia's own icons, Run all, views,
  Night) / explorer on the left (images, rough position and width, the steps) with vertical tabs for
  Workspace, Options and Data / the work window in the middle (your image, or the field: live sky, survey
  grid, processing) / the inspector on the right (verdict, actions, surveys) / a status bar.

Every button here is the app's own button (so every handler, every disabled state and every progress label
keeps working); this module only places them, names them shortly, gives them icons and a new skin. The
menus and keyboard shortcuts press the same buttons. Night mode turns the whole screen, images included, red.
"""
import base64
import io
import json
import re
from pathlib import Path

import ipywidgets as W

import aletheia_app as app_mod

# ------------------------------------------------------------------------------------------- icons
# Aletheia's own line icons, 20 x 20, drawn for these tools (1.5 px stroke, round ends).
ICONS = {
    "solve": '<rect x="2.5" y="2.5" width="15" height="15" rx="1"/><path d="M10 2.5v3M10 14.5v3M2.5 10h3M14.5 10h3"/>'
             '<path d="M7.2 12.6 10 7.4l2.8 5.2z"/>',
    "known": '<path d="M3.5 3.5h7M3.5 7h7M3.5 10.5h4M3.5 14h4"/><circle cx="12.5" cy="12" r="3.6"/><path d="m15.2 14.7 2.3 2.3"/>',
    "surveys": '<rect x="2.5" y="6.5" width="10" height="10" rx=".8"/><path d="M5.5 6.5V3.5h10v10h-3"/>',
    "measure": '<ellipse cx="10" cy="9" rx="6.5" ry="4.2" transform="rotate(-20 10 9)"/><path d="M2.5 17h15M2.5 15.5v3M17.5 15.5v3"/>',
    "compare": '<rect x="2.5" y="4.5" width="15" height="11" rx=".8"/><path d="M10 2.5v15"/><path d="m5 10 2-1.6v3.2zM15 10l-2-1.6v3.2z"/>',
    "stars": '<path d="M8 2.5 9.3 6.7 13.5 8 9.3 9.3 8 13.5 6.7 9.3 2.5 8l4.2-1.3z"/>'
             '<path d="M11.5 17.5c1-2.5 1.6-2.5 2.2 0s1.2-6 1.8-6 1 5 2 6"/>',
    "pack": '<path d="M2.5 6.5h15v10.5h-15z"/><path d="M1.8 3.5h16.4v3H1.8z"/><path d="M8 10h4"/>',
    "report": '<path d="M4.5 2.5h7.5l3.5 3.5v11.5h-11z"/><path d="M12 2.5V6h3.5"/><path d="M7 14.5v-2.5M10 14.5V10M13 14.5v-3.5"/>',
    "run": '<path d="M6 4.2v11.6L15.5 10z" fill="#000" stroke="none"/>',
    "stop": '<rect x="5" y="5" width="10" height="10" fill="#000" stroke="none"/>',
    "goto": '<circle cx="10" cy="10" r="5.5"/><path d="M10 1.5v4M10 14.5v4M1.5 10h4M14.5 10h4"/>',
    "night": '<path d="M15.8 12.6A6.5 6.5 0 0 1 7.4 4.2a6.5 6.5 0 1 0 8.4 8.4z"/>',
    "cspn": '<path d="m10 4.5 5.5 5.5-5.5 5.5L4.5 10z"/><circle cx="10" cy="10" r="1.3" fill="#000"/>'
            '<path d="M10 1.5v1.5M10 17v1.5M1.5 10H3M17 10h1.5"/>',
    "image": '<rect x="2.5" y="3.5" width="15" height="13" rx=".8"/><circle cx="7" cy="8" r="1.1" fill="#000"/>'
             '<circle cx="12.5" cy="12" r=".9" fill="#000"/><circle cx="14" cy="6.5" r=".6" fill="#000"/>',
    "field": '<circle cx="10" cy="10" r="7.5"/><path d="M2.5 10h15M10 2.5c-3 3.5-3 11.5 0 15M10 2.5c3 3.5 3 11.5 0 15"/>',
    "grid": '<rect x="2.5" y="2.5" width="6" height="6"/><rect x="11.5" y="2.5" width="6" height="6"/>'
            '<rect x="2.5" y="11.5" width="6" height="6"/><rect x="11.5" y="11.5" width="6" height="6"/>',
    "sliders": '<path d="M4 3v14M10 3v14M16 3v14"/><rect x="2.5" y="11" width="3" height="3" fill="#000"/>'
               '<rect x="8.5" y="5" width="3" height="3" fill="#000"/><rect x="14.5" y="9" width="3" height="3" fill="#000"/>',
    "table": '<rect x="2.5" y="3.5" width="15" height="13"/><path d="M2.5 7.5h15M2.5 11.5h15M8 3.5v13"/>',
    "download": '<path d="M10 3v10M6 9.5l4 4 4-4"/><path d="M3.5 15.5v2h13v-2"/>',
    "refresh": '<path d="M16 10a6 6 0 1 1-1.8-4.3"/><path d="M16.5 3v4h-4"/>',
    "health": '<path d="M2.5 10h3.5l2-5 4 10 2-5h3.5"/>',
    "library": '<path d="M3.5 3v14M7 3v14"/><path d="m10.5 3.6 3.4-.9 3.6 13.7-3.4.9z"/>',
    "analyse": '<circle cx="8.5" cy="8.5" r="5.5"/><path d="m12.5 12.5 5 5"/><path d="M8.5 6v5M6 8.5h5"/>',
    "options": '<circle cx="10" cy="10" r="2.6"/><path d="M10 2.5v2.2M10 15.3v2.2M2.5 10h2.2M15.3 10h2.2'
               'M4.7 4.7l1.6 1.6M13.7 13.7l1.6 1.6M4.7 15.3l1.6-1.6M13.7 6.3l1.6-1.6"/>',
}


def _icon_uri(name):
    import urllib.parse
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20" fill="none" stroke="#000" stroke-width="1.5" '
           'stroke-linecap="round" stroke-linejoin="round">' + ICONS[name] + "</svg>")
    return "data:image/svg+xml," + urllib.parse.quote(svg)


def icon_css():
    rules = []
    for n in ICONS:
        rules.append(f".aletheia.ws .ic-{n}::before{{-webkit-mask-image:url(\"{_icon_uri(n)}\");"
                     f"mask-image:url(\"{_icon_uri(n)}\")}}")
    return "\n".join(rules)


def icon_svg(name, size=16):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 20 20" fill="none" stroke="currentColor" '
            f'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            + ICONS[name].replace('fill="#000"', 'fill="currentColor"') + "</svg>")


# ------------------------------------------------------------------------------------------- the skin
CSS = r"""<style>
/* Session 33: the workspace (PixInsight grammar, cleaner). Overrides the Session 28 skin inside .ws. */
.aletheia.ws { --ws:#1A1B1D; --bar:#202225; --pane:#232528; --raise:#2B2E32; --hover:#30343A; --line:#36393E;
  --line2:#43474D; --ink:#F3F3F3; --ink2:#C6CACF; --ink3:#9A9FA5; --gold:#E67C39; --sel:#35506E; --selink:#DCE8F5;
  --green:#8CC38A; --rust:#E07A5F; --img:#0B0B0C;
  --wui:"Aletheia Sans","Segoe UI",system-ui,-apple-system,"Helvetica Neue",Arial,sans-serif;
  --wnum:"Aletheia Mono","Cascadia Mono",Consolas,"SF Mono",Menlo,monospace;
  background:var(--ws) !important; color:var(--ink); border:0 !important; padding:0 !important;
  height:100vh; overflow:hidden; display:flex !important; flex-direction:column !important;
  -webkit-font-smoothing:auto; text-rendering:geometricPrecision; color-scheme:dark; }
.aletheia.ws.night { --ws:#0B0303; --bar:#0F0404; --pane:#120505; --raise:#180707; --hover:#1F0909; --line:#2C0D0D;
  --line2:#3A1212; --ink:#D9534D; --ink2:#B2433E; --ink3:#86322E; --gold:#D9534D; --sel:#3A1212; --selink:#E0605A;
  --green:#B2433E; --rust:#E0605A; --img:#050000; }
.aletheia.ws, .aletheia.ws *:not(canvas) { font-family:var(--wui) !important; letter-spacing:0 !important; }
.aletheia.ws .al-mono, .aletheia.ws .al-mono *, .aletheia.ws code, .aletheia.ws pre, .aletheia.ws .n,
.aletheia.ws input, .aletheia.ws select, .aletheia.ws textarea { font-family:var(--wnum) !important; font-variant-numeric:tabular-nums; }
.aletheia.ws .widget-html-content, .aletheia.ws .widget-label, .aletheia.ws label { font-size:14px; color:var(--ink); }
.aletheia.ws ::selection { background:var(--sel); color:var(--selink); }
.aletheia.ws ::-webkit-scrollbar { width:10px; height:10px; } .aletheia.ws ::-webkit-scrollbar-track { background:var(--pane); }
.aletheia.ws ::-webkit-scrollbar-thumb { background:var(--line2); border:2px solid var(--pane); border-radius:5px; }
.aletheia.ws * { scrollbar-color:var(--line2) var(--pane); }
/* inputs */
.aletheia.ws input[type=text], .aletheia.ws input[type=number], .aletheia.ws select, .aletheia.ws textarea {
  background:var(--ws) !important; color:var(--ink) !important; border:1px solid var(--line2) !important;
  border-radius:3px !important; height:30px !important; font-size:13px !important; padding:0 9px !important;
  box-shadow:inset 0 1px 2px rgba(0,0,0,.35) !important; }
.aletheia.ws input::placeholder { color:var(--ink3) !important; font-family:var(--wui) !important; }
.aletheia.ws input:focus, .aletheia.ws select:focus { border-color:var(--gold) !important; }
.aletheia.ws input[type=checkbox] { accent-color:var(--gold); }
/* buttons: slightly raised, PixInsight style */
.aletheia.ws button { height:32px !important; padding:0 12px !important; border-radius:3px !important;
  font:500 13px var(--wui) !important; letter-spacing:0 !important; text-transform:none !important;
  color:var(--ink) !important; background:linear-gradient(#34383D,#2A2D31) !important; border:1px solid #17191C !important;
  box-shadow:inset 0 1px 0 rgba(255,255,255,.07),0 1px 2px rgba(0,0,0,.45) !important;
  display:inline-flex; align-items:center; gap:7px; }
.aletheia.ws button:hover { background:linear-gradient(#3B4046,#30343A) !important; color:#fff !important; }
.aletheia.ws button:active { background:linear-gradient(#24272B,#2C2F34) !important; box-shadow:inset 0 1px 3px rgba(0,0,0,.6) !important; }
.aletheia.ws button:disabled { opacity:.55; }
.aletheia.ws button.mod-info, .aletheia.ws button.ws-primary { background:linear-gradient(#646A72,#464B52) !important;
  border-color:#17191C !important; color:#fff !important; font-weight:600 !important;
  box-shadow:inset 0 1px 0 rgba(255,255,255,.5),0 1px 2px rgba(0,0,0,.5) !important; }
.aletheia.ws button.mod-info:hover, .aletheia.ws button.ws-primary:hover { background:linear-gradient(#727881,#525860) !important; color:#fff !important; }
.aletheia.ws button.mod-danger { background:linear-gradient(#5A2A22,#45201A) !important; color:#FFD9CF !important; border-color:#2A0F0B !important; }
.aletheia.ws.night button { background:linear-gradient(#1E0909,#160606) !important; border-color:#070101 !important; box-shadow:none !important; }
.aletheia.ws.night button.ws-primary, .aletheia.ws.night button.mod-info { background:linear-gradient(#B84540,#8E3330) !important; color:#0B0303 !important; }
/* icons on buttons */
.aletheia.ws button[class*="ic-"]::before { content:""; width:18px; height:18px; flex:none; background:currentColor;
  -webkit-mask-repeat:no-repeat; mask-repeat:no-repeat; -webkit-mask-size:contain; mask-size:contain; }
.aletheia.ws .ws-tools button.ws-iconly { font-size:0 !important; gap:0; padding:0 8px !important; width:36px !important; justify-content:center; }
/* menu bar */
.aletheia.ws .ws-menu { height:32px; flex:none; background:var(--bar); border-bottom:1px solid var(--line); align-items:center;
  padding:0 10px; overflow:visible !important; z-index:50; }
.aletheia.ws .ws-menu > * { overflow:visible !important; }
.aletheia.ws .al-svc { font-family:var(--wui) !important; font-size:12px !important; color:var(--ink2); gap:16px; margin-left:auto; }
.aletheia.ws .al-svc span { font-family:var(--wui) !important; }
/* toolbar */
.aletheia.ws .ws-tools { height:46px; flex:none; background:var(--pane); border-bottom:1px solid var(--line); align-items:center;
  padding:0 8px; gap:4px; overflow:hidden; }
.aletheia.ws .ws-go { align-items:center; gap:6px; }
.aletheia.ws .ws-go input { width:250px !important; }
.aletheia.ws .ws-go .ws-size input { width:76px !important; }
.aletheia.ws .ws-sep { width:1px; height:24px; background:var(--line); margin:0 6px; flex:none; }
.aletheia.ws .ws-flex { flex:1 1 auto; }
.aletheia.ws .ws-seg { gap:0; border-radius:3px; overflow:hidden; border:1px solid #17191C;
  box-shadow:inset 0 1px 0 rgba(255,255,255,.06),0 1px 2px rgba(0,0,0,.4); }
.aletheia.ws .ws-seg button { border:0 !important; border-radius:0 !important; box-shadow:none !important; height:30px !important;
  border-right:1px solid #17191C !important; font-size:13px !important; }
.aletheia.ws .ws-seg button.mod-info, .aletheia.ws .ws-seg button.ws-on { background:linear-gradient(#202326,#292C31) !important;
  color:#fff !important; box-shadow:inset 0 1px 3px rgba(0,0,0,.6) !important; font-weight:600 !important; border-color:#17191C !important; }
/* the three columns */
.aletheia.ws .ws-main { flex:1 1 auto; min-height:0; align-items:stretch; }
.aletheia.ws .ws-vtabs { width:30px; flex:none; background:var(--bar); border-right:1px solid var(--line); padding-top:6px; gap:2px; }
.aletheia.ws .ws-vtabs button { writing-mode:sideways-lr; width:30px !important; height:auto !important; min-height:96px;
  padding:12px 0 !important; background:none !important; border:0 !important; box-shadow:none !important; border-radius:0 !important;
  color:var(--ink3) !important; font-size:13px !important; border-left:2px solid transparent !important; justify-content:center; }
.aletheia.ws .ws-vtabs button.ws-on { color:var(--ink) !important; background:var(--pane) !important; border-left-color:var(--gold) !important; }
.aletheia.ws .ws-explorer { width:268px; flex:none; background:var(--pane); border-right:1px solid var(--line); overflow:auto; padding:8px 0 16px; }
.aletheia.ws .ws-explorer > .widget-box, .aletheia.ws .ws-explorer > div { padding-left:14px; padding-right:14px; }
.aletheia.ws .ws-h { font-size:13px; font-weight:600; color:var(--ink2); padding:12px 0 6px; display:flex; align-items:center; gap:7px; }
.aletheia.ws .ws-help { font-size:13px; color:var(--ink3); line-height:1.5; padding:2px 0 6px; }
.aletheia.ws .ws-explorer .widget-dropdown, .aletheia.ws .ws-explorer .widget-text { width:100% !important; }
.aletheia.ws .ws-explorer select, .aletheia.ws .ws-explorer input[type=text] { width:100% !important; }
.aletheia.ws .ws-explorer .widget-checkbox { width:100% !important; height:auto; }
.aletheia.ws .ws-explorer .widget-checkbox label { font-size:13px; white-space:normal; line-height:1.4; }
.aletheia.ws .ws-center { flex:1 1 auto; min-width:0; min-height:0; padding:10px 10px 0; position:relative; }
/* Session 44b: circle windows over the picture */
.aletheia.ws .ws-circles { position:absolute; left:10px; right:10px; top:10px; bottom:0; pointer-events:none;
  display:flex; flex-direction:column; justify-content:flex-end; align-items:flex-start; gap:4px; z-index:40; }
.aletheia.ws .ws-cw { pointer-events:auto; background:var(--pane); border:1px solid var(--line2);
  box-shadow:0 14px 40px rgba(0,0,0,.55); }
.aletheia.ws .ws-cw.open { position:absolute; inset:0; }
.aletheia.ws .ws-cw.min { position:relative; width:auto; max-width:70%; margin:0 0 8px 8px; }
.aletheia.ws .ws-cw.min .ws-cw-body { display:none !important; }
.aletheia.ws .ws-cw-head { height:32px; flex:none; align-items:center; gap:4px; padding:0 4px 0 12px;
  background:linear-gradient(#34373C,#2A2D31); border-bottom:1px solid var(--line2); }
.aletheia.ws.night .ws-cw-head { background:var(--raise); }
.aletheia.ws .ws-cw-title { font-size:13px; color:var(--ink2); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.aletheia.ws .ws-cw-head .widget-html { flex:1 1 auto; min-width:0; overflow:hidden; }
.aletheia.ws .ws-cw-head button { width:30px !important; min-width:30px; height:24px !important; padding:0 !important;
  font-size:15px !important; justify-content:center; }
.aletheia.ws .ws-cw-head button.ws-cw-min.wide { width:auto !important; padding:0 10px !important; font-size:12px !important; }
.aletheia.ws .ws-cw-body { flex:1 1 auto; min-height:0; align-items:stretch; }
.aletheia.ws .ws-cw-left { flex:1 1 auto; min-width:0; overflow:auto; padding:10px; background:var(--img); }
.aletheia.ws .ws-cw-right { width:340px; flex:none; overflow:auto; padding:8px 14px; border-left:1px solid var(--line); }
.aletheia.ws .ws-cw-sub { font-size:13px; font-weight:600; color:var(--ink2); padding:6px 0 8px; }
.aletheia.ws .ws-win { flex:1 1 auto; min-height:0; border:1px solid var(--line2); background:var(--img);
  box-shadow:0 6px 18px rgba(0,0,0,.35); }
.aletheia.ws .ws-wt { height:32px; flex:none; align-items:center; gap:4px; padding:0 6px 0 0;
  background:linear-gradient(#2E3135,#272A2E); border-bottom:1px solid var(--line2); }
.aletheia.ws.night .ws-wt { background:var(--raise); }
.aletheia.ws .ws-wt button { height:26px !important; font-size:13px !important; }
.aletheia.ws .ws-wtabs button { min-width:118px !important; justify-content:center; background:none !important; border:0 !important; box-shadow:none !important; border-radius:0 !important;
  height:32px !important; color:var(--ink2) !important; border-right:1px solid var(--line2) !important; }
.aletheia.ws .ws-wtabs button.ws-on { background:var(--img) !important; color:#fff !important; box-shadow:inset 0 2px 0 var(--gold) !important; }
.aletheia.ws.night .ws-wtabs button.ws-on { color:var(--ink) !important; }
.aletheia.ws .ws-wtabs { flex:0 0 auto !important; }
.aletheia.ws .ws-wt > .widget-html.ws-title { flex:1 1 auto; min-width:0; }
.aletheia.ws .ws-wt button { flex:0 0 auto !important; }
.aletheia.ws .ws-title { font-size:13px; color:var(--ink2); margin-left:10px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.aletheia.ws .ws-title b { color:var(--ink); font-weight:600; }
.aletheia.ws .ws-body { flex:1 1 auto; min-height:0; overflow:auto; padding:10px 12px 14px; background:var(--img); }
.aletheia.ws .ws-body.field { background:var(--ws); }
.aletheia.ws .ws-insp { width:372px; flex:none; background:var(--pane); border-left:1px solid var(--line); overflow:auto; }
.aletheia.ws .ws-pt { height:32px; display:flex; align-items:center; gap:8px; padding:0 14px; font-size:13px; font-weight:600; color:var(--ink);
  background:linear-gradient(#2B2E32,#26292D); border-bottom:1px solid var(--line); border-top:1px solid var(--line); }
.aletheia.ws.night .ws-pt { background:var(--raise); }
.aletheia.ws .ws-pt svg { color:var(--ink2); }
.aletheia.ws .ws-sec { padding:12px 14px 14px; gap:8px; }
.aletheia.ws .ws-acts { display:grid !important; grid-template-columns:1fr 1fr; gap:8px; padding:12px 14px; }
.aletheia.ws .ws-acts button { width:100% !important; justify-content:center; }
.aletheia.ws .ws-acts button.ws-wide { grid-column:1 / -1; }
/* result cards become inspector sections */
.aletheia.ws .ws-insp .al-cards { display:flex; flex-direction:column; gap:0; margin:0; }
.aletheia.ws .ws-insp .al-card { background:none; border:0; border-bottom:1px solid var(--line); padding:12px 14px 14px; font-size:14px;
  line-height:1.55; color:var(--ink); animation:none; }
.aletheia.ws .ws-insp .al-card h4 { font:600 13px var(--wui) !important; color:var(--ink2); text-transform:none; margin:0 0 8px; }
.aletheia.ws .ws-insp .al-title { font:600 18px var(--wui) !important; color:var(--ink); margin-bottom:6px; }
.aletheia.ws .ws-insp .al-badge { font:600 12px var(--wui) !important; border-radius:3px !important; }
.aletheia.ws .ws-insp .al-muted { color:var(--ink2); }
.aletheia.ws .ws-insp table { width:100%; font-size:13px; }
.aletheia.ws .ws-insp td, .aletheia.ws .ws-insp th { padding:4px 6px 4px 0 !important; border-color:var(--line) !important; }
.aletheia.ws .ws-insp img { max-width:100% !important; height:auto !important; }
/* field window: survey grid, live sky, processing */
.aletheia.ws .al-tabs { display:none !important; }
.aletheia.ws .ws-field .al-panel, .aletheia.ws .al-panel { background:var(--pane); border:1px solid var(--line); border-radius:3px; }
/* status bar */
.aletheia.ws .ws-status { height:30px; flex:none; background:var(--bar); border-top:1px solid var(--line); align-items:center;
  gap:12px; padding:0 10px; overflow:hidden; }
.aletheia.ws .ws-status .al-status .widget-html-content, .aletheia.ws .ws-status .widget-html-content {
  background:none !important; border:0 !important; padding:0 !important; font-size:13px !important; color:var(--ink2) !important;
  white-space:nowrap; overflow:hidden; text-overflow:ellipsis; font-family:var(--wui) !important; }
.aletheia.ws .ws-status .al-loader, .aletheia.ws .ws-status .al-loader img { width:20px !important; height:20px !important; }
.aletheia.ws .al-segs { grid-template-columns:repeat(24,6px); gap:2px; } .aletheia.ws .al-segs i { height:5px; }
.aletheia.ws .al-segs i.f { background:var(--gold); } .aletheia.ws .al-pct { color:var(--gold); font-family:var(--wnum) !important; }
.aletheia.ws .ws-keys { font-size:12px; color:var(--ink3); white-space:nowrap; margin-left:auto; }
.aletheia.ws .ws-keys kbd { font:12px var(--wnum); border:1px solid var(--line2); border-radius:2px; padding:0 5px; color:var(--ink2);
  background:var(--pane); margin:0 4px 0 12px; }
/* steps list (explorer) */
.ws-steps { display:flex; flex-direction:column; margin:0 -14px; }
.ws-step { display:flex; align-items:center; gap:10px; height:32px; padding:0 14px; color:var(--ink2); font-size:14px; }
.ws-step.on { background:var(--sel); color:var(--selink); }
.ws-step i { width:8px; height:8px; border-radius:50%; flex:none; border:1.5px solid var(--ink3); }
.ws-step.done i { background:var(--green); border-color:var(--green); } .ws-step.on i { background:var(--gold); border-color:var(--gold);
  animation:alPulse 1.2s ease-in-out infinite; } .ws-step.fail i { background:var(--rust); border-color:var(--rust); }
.ws-step.done { color:var(--ink); }
.ws-step span.v { margin-left:auto; font:12px var(--wnum); color:var(--ink3); max-width:110px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.ws-step.on span.v { color:var(--selink); }
/* menus are not raised buttons */
.aletheia.ws .ws-menubar button.ws-mb { background:none !important; border:0 !important; box-shadow:none !important; height:26px !important;
  padding:0 10px !important; border-radius:3px !important; font:14px var(--wui) !important; color:var(--ink2) !important; }
.aletheia.ws .ws-menubar .ws-m.open button.ws-mb, .aletheia.ws .ws-menubar button.ws-mb:hover { background:var(--hover) !important; color:#fff !important; }
.aletheia.ws .ws-menubar button.ws-mi { background:none !important; border:0 !important; box-shadow:none !important; height:30px !important;
  padding:0 14px 0 16px !important; border-radius:0 !important; width:100% !important; justify-content:space-between; font:14px var(--wui) !important; color:var(--ink) !important; }
.aletheia.ws .ws-menubar button.ws-mi:hover { background:var(--sel) !important; color:var(--selink) !important; }
/* the drop zone, compact in the explorer */
.aletheia.ws [title="Drop images here, or click to choose"] { padding:12px 12px !important; gap:12px !important; margin:2px 0 10px !important;
  border:1px dashed var(--line2) !important; background:var(--ws) !important; border-radius:3px !important; transform:none !important; }
.aletheia.ws [title="Drop images here, or click to choose"]:hover { border-color:var(--gold) !important; }
.aletheia.ws [title="Drop images here, or click to choose"] .ic { width:32px !important; height:32px !important; background:var(--raise) !important; border-radius:3px !important; }
.aletheia.ws [title="Drop images here, or click to choose"] .t1 { font-size:13px !important; font-weight:600; }
.aletheia.ws [title="Drop images here, or click to choose"] .t1 span { color:var(--gold) !important; }
.aletheia.ws [title="Drop images here, or click to choose"] .t2 { font-size:12px !important; color:var(--ink3) !important; }
.aletheia.ws [title="Drop images here, or click to choose"] .bar { width:100% !important; }
.aletheia.ws .ws-explorer .widget-dropdown > label { display:none !important; }
/* your-image viewer fits the window */
.aletheia.ws .ws-body [id^="V"] { flex-wrap:wrap; max-width:100%; }
.aletheia.ws .ws-body [id^="V"] > div:first-child { max-width:100%; min-width:0; }
.aletheia.ws .ws-body canvas { max-width:100%; height:auto; }
.aletheia.ws .ws-body.is-next > *:not(.ws-next) { display:none !important; }
.aletheia.ws .ws-body:not(.is-next) > .ws-next { display:none !important; }
.ws-next img { display:block; max-width:100%; max-height:calc(100vh - 230px); width:auto; }
.ws-nextsay { font:13px var(--wui); color:var(--ink2); margin:2px 0 10px; } .ws-nextsay b { color:var(--ink); font-weight:600; }
.aletheia.ws.night .ws-next img { filter:grayscale(1) sepia(1) hue-rotate(-38deg) saturate(6) brightness(.5); }
.aletheia.ws .ws-body [id^="V"] label { font-size:13px; color:var(--ink2); }
/* the central-star window in the workspace palette */
.aletheia.ws .al-sc-modal { background:var(--pane) !important; border:1px solid var(--line2) !important; border-radius:4px;
  box-shadow:0 18px 50px rgba(0,0,0,.6) !important; padding:0 18px 16px !important; }
.aletheia.ws .al-sc-modal > .widget-hbox:first-child { margin:0 -18px 10px; padding:0 8px 0 18px; height:38px;
  background:linear-gradient(#2E3135,#272A2E); border-bottom:1px solid var(--line2); }
.aletheia.ws.night .al-sc-modal > .widget-hbox:first-child { background:var(--raise); }
.aletheia.ws .al-sc-h { font:600 13px var(--wui) !important; color:var(--gold) !important; letter-spacing:0 !important; }
.aletheia.ws .al-sc-k { font:12px var(--wui) !important; text-transform:none !important; color:var(--ink3) !important; }
.aletheia.ws .al-sc-t { font-size:14px !important; } .aletheia.ws .al-sc-t td { border-color:var(--line) !important; }
.aletheia.ws .al-sc-v { background:var(--raise) !important; border-left-color:var(--gold) !important; font-size:14px !important; }
.aletheia.ws .al-sc-n { font-size:12px !important; color:var(--ink3) !important; }
/* Session 33 review fixes */
.aletheia.ws .ws-win { flex-direction:row !important; }
.ws-idtab { writing-mode:sideways-lr; background:var(--sel); color:var(--selink); font:600 13px var(--wui); height:100%;
  min-height:120px; width:24px; display:flex; align-items:center; justify-content:flex-end; padding:12px 0; box-sizing:border-box; }
.aletheia.ws .ws-win > .widget-html:first-child { flex:0 0 24px; align-self:stretch; }
.aletheia.ws .ws-win > .widget-html:first-child .widget-html-content { height:100%; }
.aletheia.ws .ws-body canvas[id^="M"] { max-height:calc(100vh - 300px); width:auto; max-width:100%; }
.aletheia.ws input[type=checkbox], .aletheia.ws input[type=range] { accent-color:#6F8FB3 !important; }
.aletheia.ws .ws-wtabs button.ws-on { box-shadow:inset 0 2px 0 #6F8FB3 !important; }
.aletheia.ws .ws-readout { font:13px var(--wnum); color:var(--ink3); white-space:nowrap; min-width:330px; }
.aletheia.ws .ws-readout b { color:var(--ink); font-weight:400; }
.aletheia.ws .ws-mstatus { min-width:0; flex:0 1 auto; }
.aletheia.ws .ws-mstatus .widget-html-content { white-space:nowrap !important; overflow:hidden; text-overflow:ellipsis; max-width:52vw;
  font-size:13px !important; color:var(--ink2) !important; background:none !important; border:0 !important; padding:0 !important; }
.aletheia.ws .ws-mstatus br { display:none; }
.aletheia.ws .ws-title { text-overflow:ellipsis; }
.aletheia.ws .ws-explorer select, .aletheia.ws .ws-explorer select option { font-family:var(--wui) !important; font-size:13px !important; }
.aletheia.ws .al-sc-v { border-left:0 !important; }
/* night: everything red */
.aletheia.ws.night .ws-insp .al-card, .aletheia.ws.night .ws-insp .al-title, .aletheia.ws.night .widget-html-content,
.aletheia.ws.night label, .aletheia.ws.night .ws-explorer * { color:var(--ink) !important; }
.aletheia.ws.night .ws-insp .al-muted, .aletheia.ws.night .ws-readout, .aletheia.ws.night .ws-keys { color:var(--ink2) !important; }
.aletheia.ws.night .al-badge { background:none !important; color:var(--ink) !important; border-color:var(--line2) !important; }
.aletheia.ws.night .al-svc { filter:grayscale(1) sepia(1) hue-rotate(-38deg) saturate(6) brightness(.7); }
/* the emblem is white: first grey, then red */
.aletheia.ws.night .ws-brand img, .aletheia.ws.night .al-loader img { filter:brightness(.5) sepia(1) hue-rotate(-50deg) saturate(7) brightness(.95) !important; opacity:1 !important; }
.aletheia.ws.night .ws-seg button.ws-on, .aletheia.ws.night .ws-seg button.mod-info { background:#2A0B0B !important; color:var(--ink) !important; }
.aletheia.ws.night [title="Drop images here, or click to choose"] * { color:var(--ink2) !important; }
.aletheia.ws.night .ws-wtabs button.ws-on, .aletheia.ws.night .ws-step.on { background:var(--sel) !important; }
@media (max-width:1600px){ .aletheia.ws .ws-tools button.ws-lbl { font-size:0 !important; gap:0; padding:0 8px !important; width:36px !important; justify-content:center; } }
@media (max-width:1360px){ .aletheia.ws .ws-tools button.ws-lbl-keep { font-size:0 !important; gap:0; padding:0 8px !important; width:36px !important; justify-content:center; } }
/* round 2 fixes */
.aletheia.ws .ws-title .widget-html-content { min-width:0; overflow:hidden; white-space:nowrap; text-overflow:ellipsis; display:block; }
.aletheia.ws .ws-wt > .widget-html.ws-title { overflow:hidden; }
.aletheia.ws .al-sc-h { color:var(--ink) !important; }
.aletheia.ws .ws-go .ws-size input { width:96px !important; }
.aletheia.ws .ws-body [id^="V"] div[id^="C"][style*="EC8442"] { display:none !important; }
.aletheia.ws.night { --steel:#8E3330; }
.aletheia.ws.night input[type=checkbox], .aletheia.ws.night input[type=range] { accent-color:#8E3330 !important; filter:none; }
.aletheia.ws.night .ws-wtabs button.ws-on { box-shadow:inset 0 2px 0 #B2433E !important; }
.aletheia.ws.night .ws-pt, .aletheia.ws.night .ws-insp, .aletheia.ws.night .ws-insp * { color:var(--ink) !important; }
.aletheia.ws.night .al-svc, .aletheia.ws.night .al-svc * { color:#B2433E !important; filter:none !important; }
/* Session 33b: instant switching (set in the browser) */
.aletheia.ws[data-win="field"] .ws-body.img { display:none !important; }
.aletheia.ws:not([data-win="field"]) .ws-body.field { display:none !important; }
.aletheia.ws[data-win="field"] .ws-wtabs button.ws-go-field, .aletheia.ws:not([data-win="field"]) .ws-wtabs button.ws-go-image {
  background:var(--img) !important; color:#fff !important; box-shadow:inset 0 2px 0 #6F8FB3 !important; }
.aletheia.ws.night[data-win="field"] .ws-wtabs button.ws-go-field, .aletheia.ws.night:not([data-win="field"]) .ws-wtabs button.ws-go-image {
  color:var(--ink) !important; box-shadow:inset 0 2px 0 #B2433E !important; }
.aletheia.ws .ws-explorer > .ws-pane-options, .aletheia.ws .ws-explorer > .ws-pane-data { display:none !important; }
.aletheia.ws[data-pane="options"] .ws-explorer > .ws-pane-workspace, .aletheia.ws[data-pane="data"] .ws-explorer > .ws-pane-workspace { display:none !important; }
.aletheia.ws[data-pane="options"] .ws-explorer > .ws-pane-options, .aletheia.ws[data-pane="data"] .ws-explorer > .ws-pane-data { display:flex !important; }
.aletheia.ws:not([data-pane]) .ws-vtabs .ws-vt-workspace, .aletheia.ws[data-pane="workspace"] .ws-vtabs .ws-vt-workspace,
.aletheia.ws[data-pane="options"] .ws-vtabs .ws-vt-options, .aletheia.ws[data-pane="data"] .ws-vtabs .ws-vt-data {
  color:var(--ink) !important; background:var(--pane) !important; border-left-color:var(--gold) !important; }
/* the three field views switch in the browser too */
.aletheia.ws[data-view] .ws-v-live, .aletheia.ws[data-view] .ws-v-grid, .aletheia.ws[data-view] .ws-v-inspect { display:none !important; }
.aletheia.ws[data-view="live"] .ws-v-live, .aletheia.ws[data-view="inspect"] .ws-v-inspect { display:flex !important; }
.aletheia.ws[data-view="grid"] .ws-v-grid { display:grid !important; }
.aletheia.ws[data-view] .ws-seg button { background:none !important; box-shadow:none !important; color:var(--ink2) !important; }
.aletheia.ws[data-view="live"] .ws-seg button.ws-to-live, .aletheia.ws[data-view="grid"] .ws-seg button.ws-to-grid,
.aletheia.ws[data-view="inspect"] .ws-seg button.ws-to-inspect { background:rgba(0,0,0,.28) !important; color:var(--ink) !important;
  box-shadow:inset 0 1px 3px rgba(0,0,0,.5) !important; }
/* sharper text on Windows: hinted Segoe UI, no geometric precision */
.aletheia.ws { --wui:"Aletheia Sans","Segoe UI",system-ui,-apple-system,"Helvetica Neue",Arial,sans-serif; text-rendering:optimizeLegibility !important; --ink3:#A7ACB2; }
/* the tools: a light touch of glass (about a quarter strength) */
.aletheia.ws .ws-tools button, .aletheia.ws .ws-acts button, .aletheia.ws .ws-wt button:not(.ws-go-image):not(.ws-go-field) {
  border-radius:7px !important; border:1px solid rgba(255,255,255,.10) !important;
  background:linear-gradient(180deg,rgba(255,255,255,.11),rgba(255,255,255,.035) 55%,rgba(255,255,255,.02)) ,#2A2D31 !important;
  box-shadow:inset 0 1px 0 rgba(255,255,255,.16),inset 0 -1px 0 rgba(0,0,0,.25),0 2px 6px rgba(0,0,0,.35) !important;
  -webkit-backdrop-filter:blur(8px) saturate(140%); backdrop-filter:blur(8px) saturate(140%);
  transition:background-color .12s ease, transform .08s ease, box-shadow .12s ease; }
.aletheia.ws .ws-tools button:hover, .aletheia.ws .ws-acts button:hover {
  background:linear-gradient(180deg,rgba(255,255,255,.16),rgba(255,255,255,.06) 55%,rgba(255,255,255,.03)),#2E3237 !important; }
.aletheia.ws .ws-tools button:active, .aletheia.ws .ws-acts button:active { transform:translateY(1px);
  box-shadow:inset 0 1px 3px rgba(0,0,0,.55) !important; }
.aletheia.ws .ws-tools button.ws-primary, .aletheia.ws .ws-acts button.ws-primary {
  background:linear-gradient(180deg,#50545A,#2B2E32 52%,#383B40) !important;
  border-color:rgba(255,255,255,.22) !important; color:#F3F3F3 !important;
  box-shadow:inset 0 1px 0 rgba(255,255,255,.55),inset 0 -1px 0 rgba(255,255,255,.2),0 2px 6px rgba(0,0,0,.4) !important; }
.aletheia.ws .ws-seg { border-radius:8px !important; border:1px solid rgba(255,255,255,.10) !important;
  background:linear-gradient(180deg,rgba(255,255,255,.07),rgba(255,255,255,.02)),#25282C; }
.aletheia.ws .ws-seg button { border-radius:0 !important; background:none !important; box-shadow:none !important; border:0 !important; }
.aletheia.ws .ws-seg button.mod-info { background:rgba(0,0,0,.28) !important; box-shadow:inset 0 1px 3px rgba(0,0,0,.5) !important; }
.aletheia.ws.night .ws-tools button, .aletheia.ws.night .ws-acts button { background:#1A0707 !important; border-color:#3A1212 !important; box-shadow:none !important; }
.aletheia.ws.night .ws-tools button.ws-primary, .aletheia.ws.night .ws-acts button.ws-primary { background:#8E3330 !important; color:#0B0303 !important; }
.aletheia.ws .ws-credit { gap:6px; flex:none !important; height:auto !important; overflow:visible !important; }
.aletheia.ws .ws-credit > * { flex:none !important; }
.aletheia.ws .ws-credit textarea { min-height:84px !important; height:84px !important; resize:vertical; }
.aletheia.ws .ws-credit .widget-textarea { height:auto !important; }
.aletheia.ws .ws-abq { font:12px/1.4 var(--wui); width:100%; }
.aletheia.ws .ws-abq td, .aletheia.ws .ws-abq th { padding:3px 4px; vertical-align:top; border-bottom:1px solid var(--line); }
.aletheia.ws .ws-abq a { color:var(--gold); }
.aletheia.ws .ws-note { color:var(--ink3); font:12px var(--wui); }
/* survey grid: tiles as cards, a clear empty state */
.aletheia.ws .al-grid { padding:12px; }
.aletheia.ws .al-grid > .widget-html, .aletheia.ws .al-grid > .widget-vbox { background:var(--pane); border:1px solid var(--line);
  border-radius:8px; padding:6px; box-shadow:0 1px 3px rgba(0,0,0,.35); }
.aletheia.ws .al-grid img { width:100% !important; height:auto !important; border-radius:4px; }
.aletheia.ws .al-empty { grid-column:1 / -1; color:var(--ink2); font:14px/1.55 var(--wui); padding:28px 24px; max-width:560px; }
.aletheia.ws .al-empty b { color:var(--ink); font-weight:600; font-size:15px; }
/* a liquid progress bar */
.ws-prog { display:flex; align-items:center; gap:10px; }
.ws-prog-track { position:relative; width:190px; height:10px; border-radius:999px; overflow:hidden;
  background:linear-gradient(180deg,rgba(0,0,0,.45),rgba(255,255,255,.05)); box-shadow:inset 0 1px 2px rgba(0,0,0,.6),0 0 0 1px rgba(255,255,255,.07); }
.ws-prog-fill { position:absolute; left:0; top:0; bottom:0; border-radius:999px; transition:width .45s cubic-bezier(.2,.8,.2,1);
  background:linear-gradient(180deg,rgba(255,246,222,.75),rgba(255,190,150,.2) 45%,rgba(0,0,0,0) 55%),linear-gradient(90deg,#C95F26,#EE8A4B,#F9B080);
  box-shadow:0 0 10px rgba(238,138,75,.45); }
.ws-prog-fill::after { content:""; position:absolute; inset:0; border-radius:999px;
  background:linear-gradient(100deg,transparent 30%,rgba(255,255,255,.55) 48%,transparent 66%); background-size:200% 100%;
  animation:wsShine 1.6s linear infinite; }
@keyframes wsShine { from { background-position:150% 0; } to { background-position:-50% 0; } }
@media (prefers-reduced-motion:reduce) { .ws-prog-fill::after { animation:none; } .ws-prog-fill { transition:none; } }
.ws-pct { font:13px var(--wnum); color:var(--ink2); min-width:38px; }
.aletheia.ws.night .ws-prog-fill { background:linear-gradient(90deg,#6E2622,#B2433E); box-shadow:none; }
.aletheia.ws.night .ws-prog-fill::after { display:none; }
/* ---- Session 48: everything fits one screen ---- */
html:has(.aletheia.ws), body:has(.aletheia.ws) { overflow:hidden !important; height:100%; margin:0; }
.aletheia.ws .ws-go { flex:0 0 auto; overflow:visible !important; }
.aletheia.ws .ws-go > *, .aletheia.ws .ws-go .widget-text { overflow:visible !important; margin:0 !important; width:auto !important; flex:0 0 auto !important; }
.aletheia.ws .ws-go input { width:clamp(194px,15vw,250px) !important; } .aletheia.ws .ws-go .ws-size input { width:84px !important; }
.aletheia.ws .ws-vtabs, .aletheia.ws .ws-wt, .aletheia.ws .ws-wt > *, .aletheia.ws .ws-wtabs { overflow:hidden !important; }
.aletheia.ws .ws-explorer { overflow-x:hidden !important; } .aletheia.ws .ws-explorer .widget-html, .aletheia.ws .ws-explorer .widget-html-content { max-width:100%; }
.ws-steps { margin:0 !important; } .ws-step { border-radius:16px; padding:0 10px !important; }
.aletheia.ws .ws-explorer .ws-pane-in { height:auto !important; flex:none !important; } .aletheia.ws .ws-explorer .ws-pane-in > * { flex:none !important; max-width:100%; }
.ws-step { height:28px; font-size:13px; } .aletheia.ws .ws-explorer .ws-h { padding:9px 0 4px; }
.aletheia.ws .ws-explorer [title="Drop images here, or click to choose"] { padding:9px 11px !important; margin:0 0 6px !important; }
.aletheia.ws .ws-explorer [title="Drop images here, or click to choose"] .t2 { display:-webkit-box; -webkit-line-clamp:1; -webkit-box-orient:vertical; overflow:hidden; }
.aletheia.ws .ws-explorer .ws-credit { gap:4px; }
/* the verdict scrolls by itself, the actions are always in reach */
.aletheia.ws .ws-insp { display:flex !important; flex-direction:column !important; overflow:hidden !important; }
.aletheia.ws .ws-insp > * { flex:none; } .aletheia.ws .ws-insp > *:nth-child(2) { flex:1 1 0; min-height:120px; overflow-y:auto !important; overflow-x:hidden; margin:0; height:auto !important; }
.aletheia.ws .ws-insp > *:nth-child(n+5) { flex:0 1 auto; max-height:46%; min-height:0; overflow:auto; }
.aletheia.ws .ws-acts { padding:10px 14px 12px !important; gap:7px !important; } .aletheia.ws .ws-acts button { margin:0 !important; height:30px !important; }
/* status bar: one line, always */
.aletheia.ws .ws-status > * { margin:0 !important; height:28px !important; overflow:hidden !important; flex:0 1 auto; min-width:0; align-items:center; }
.aletheia.ws .ws-status .widget-html-content { line-height:28px !important; height:28px; } .aletheia.ws .ws-status br { display:none; }
.aletheia.ws .ws-status > *:first-child { flex:0 0 auto; } .aletheia.ws .ws-status > *:last-child { flex:0 0 auto; }
.aletheia.ws .ws-status .al-status { max-width:34vw; }
@media (max-width:1480px) { .aletheia.ws .ws-keys { display:none; } .aletheia.ws .ws-readout { min-width:300px; font-size:12px; } }
.ws-hint { white-space:nowrap; } @media (max-width:1700px) { .ws-hint { display:none; } }
/* one process at a time in the picture window */
.aletheia.ws .ws-secs { flex:none; height:40px; align-items:center; gap:6px; padding:0 10px; background:var(--img); border-bottom:1px solid var(--line); overflow:hidden; }
.aletheia.ws[data-win="field"] .ws-secs { display:none !important; }
.aletheia.ws .ws-secs button { height:28px !important; padding:0 13px !important; font-size:13px !important; flex:0 0 auto; margin:0; width:auto !important; }
.aletheia.ws[data-sec="record"] .ws-body.img > [class*="pv-"]:not(.pv-record), .aletheia.ws[data-sec="finds"] .ws-body.img > [class*="pv-"]:not(.pv-finds) { display:none !important; } .fd-wait { padding:24px 4px; font-size:13px; color:var(--mut,#A3A8AE); }
.aletheia.ws.ws[data-sec="record"] .ws-secs button.ws-sec-record, .aletheia.ws.ws[data-sec="finds"] .ws-secs button.ws-sec-finds { background:linear-gradient(180deg,#F4F6F8,#C9CED5) !important; color:#15171A !important; opacity:1 !important; }
.aletheia.ws.ws.ws.night[data-sec="record"] .ws-secs button.ws-sec-record, .aletheia.ws.ws.ws.night[data-sec="finds"] .ws-secs button.ws-sec-finds { background:#5A1F1C !important; }
.aletheia.ws .ws-secs button:not(.has) { opacity:.42; pointer-events:none; }
.aletheia.ws.ws:not([data-sec]) .ws-secs button.ws-sec-picture, .aletheia.ws.ws[data-sec="picture"] .ws-secs button.ws-sec-picture, .aletheia.ws.ws[data-sec="run"] .ws-secs button.ws-sec-run,
.aletheia.ws.ws[data-sec="measure"] .ws-secs button.ws-sec-measure, .aletheia.ws.ws[data-sec="blink"] .ws-secs button.ws-sec-blink, .aletheia.ws.ws[data-sec="stars"] .ws-secs button.ws-sec-stars {
  background:linear-gradient(180deg,#F4F6F8,#C9CED5) !important; color:#15171A !important; opacity:1 !important; }
.aletheia.ws.ws.ws.night .ws-secs button[class*="ws-sec-"] { background:#1F0909 !important; color:#D9534D !important; }
.aletheia.ws.ws.ws.night[data-sec="picture"] .ws-secs button.ws-sec-picture, .aletheia.ws.ws.ws.night[data-sec="run"] .ws-secs button.ws-sec-run, .aletheia.ws.ws.ws.night[data-sec="measure"] .ws-secs button.ws-sec-measure,
.aletheia.ws.ws.ws.night[data-sec="blink"] .ws-secs button.ws-sec-blink, .aletheia.ws.ws.ws.night[data-sec="stars"] .ws-secs button.ws-sec-stars { background:#5A1F1C !important; }
.ws-step { white-space:nowrap; } .ws-step span.v { flex:0 1 auto; min-width:0; }
.aletheia.ws:not([data-sec]) .ws-body.img > [class*="pv-"]:not(.pv-picture), .aletheia.ws[data-sec="picture"] .ws-body.img > [class*="pv-"]:not(.pv-picture),
.aletheia.ws[data-sec="run"] .ws-body.img > [class*="pv-"]:not(.pv-run), .aletheia.ws[data-sec="measure"] .ws-body.img > [class*="pv-"]:not(.pv-measure),
.aletheia.ws[data-sec="blink"] .ws-body.img > [class*="pv-"]:not(.pv-blink), .aletheia.ws[data-sec="stars"] .ws-body.img > [class*="pv-"]:not(.pv-stars) { display:none !important; }
/* your picture: the magnifier beside it */
.aletheia.ws .ws-win .ws-body.img [id^="V"] { flex-wrap:nowrap !important; gap:14px !important; }
.aletheia.ws .ws-win .ws-body.img [id^="V"] > div:first-child { flex:1 1 auto; min-width:0; }
.aletheia.ws .ws-win .ws-body.img [id^="V"] > div:last-child:not(:first-child) { width:150px !important; flex:0 0 150px; }
.aletheia.ws .ws-win .ws-body.img canvas[id^="L"] { width:150px; height:150px; border-radius:8px; }
.aletheia.ws .ws-win .ws-body canvas[id^="M"] { max-height:calc(100vh - 306px); border-radius:8px !important; }
.ws-next img { max-height:calc(100vh - 262px) !important; border-radius:8px; }
/* measure, stars and emission */
.ms { display:flex; gap:20px; align-items:flex-start; } .ms img { width:min(56%,calc(100vh - 262px)); border-radius:8px !important; }
.ms-t { font-size:13px; line-height:1.75; color:var(--ink); } .ms-t h4 { font:600 15px var(--wsd,var(--wui)); margin:0 0 8px; }
.aletheia.ws .pv-stars [style*="max-width:90vw"] { width:min(100%,calc(100vh - 300px)) !important; min-width:300px; }
.aletheia.ws .pv-stars [style*="flex-wrap:wrap"] { flex-wrap:nowrap !important; } .aletheia.ws .pv-stars [style*="flex-wrap:wrap"] > div:first-child { flex:0 1 auto; width:min(62%,calc(100vh - 300px)); }
.aletheia.ws .pv-stars [style*="flex-wrap:wrap"] > div:last-child { flex:1 1 220px; max-width:400px; max-height:calc(100vh - 270px); overflow:auto; }
.aletheia.ws .pv-stars [style*="flex-wrap:wrap"] > div:first-child > div:first-child { width:100% !important; min-width:0; }
.aletheia.ws .ws-cmpbar { flex:none; margin-bottom:8px; } .aletheia.ws .ws-cmpbar > * { flex:0 0 auto !important; }
/* the field: live sky, survey grid, processing */
.aletheia.ws .ws-body.field { overflow:auto; } .aletheia.ws .ws-body.field > * { margin:0 !important; flex:none; }
.aletheia.ws .ws-v-live [id^="W"] { width:100%; flex-wrap:nowrap; } .aletheia.ws .ws-v-live, .aletheia.ws .ws-v-live > *, .aletheia.ws .ws-v-live .jp-OutputArea, .aletheia.ws .ws-v-live .jp-OutputArea-child,
.aletheia.ws .ws-v-live .jp-OutputArea-output { width:100% !important; max-width:100%; overflow:hidden; }
.aletheia.ws .ws-v-live [id^="W"] > div:first-child { flex:1 1 auto; min-width:0; } .aletheia.ws .ws-v-live [id^="A"][style*="px"] { width:100% !important; height:calc(100vh - 256px) !important; border-radius:8px; overflow:hidden; }
.aletheia.ws .ws-v-live [id^="W"] > div:last-child { flex:0 0 232px; min-width:0 !important; max-height:calc(100vh - 206px); overflow:hidden; }
.aletheia.ws .ws-v-live [id^="W"] label { margin-top:5px !important; font-size:12px !important; } .aletheia.ws .ws-v-live [id^="W"] input[type=range] { width:100% !important; height:16px; margin:1px 0; }
.aletheia.ws .ws-v-live [id^="H"] { width:100%; height:44px !important; margin-top:5px !important; } .aletheia.ws .ws-v-live [id^="W"] > div:last-child select { height:26px !important; padding:0 8px !important; width:100%; }
.aletheia.ws .ws-v-live [id^="I"] { display:-webkit-box; -webkit-line-clamp:3; -webkit-box-orient:vertical; overflow:hidden; margin-top:5px !important; }
.aletheia.ws[data-view="grid"] .ws-v-grid { height:calc(100vh - 176px); gap:8px !important; grid-auto-rows:minmax(0,1fr) !important; grid-template-rows:none !important; overflow:hidden; }
.aletheia.ws .ws-v-grid > * { min-height:0 !important; min-width:0 !important; height:100% !important; width:100% !important; margin:0 !important; overflow:hidden !important; padding:6px 8px !important; }
.aletheia.ws .ws-v-grid > * { position:relative; flex-wrap:nowrap; } .aletheia.ws .ws-v-grid > * > .widget-html { flex:none; height:20px; } .aletheia.ws .ws-v-grid > * > .widget-html * { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; line-height:20px; margin:0; }
.aletheia.ws .ws-v-grid img { flex:1 1 0 !important; min-height:0 !important; height:0 !important; width:100% !important; max-width:100% !important; object-fit:contain !important; margin:0; }
.aletheia.ws .ws-v-grid > * > .widget-hbox { position:absolute; right:10px; bottom:9px; width:auto !important; } .aletheia.ws .ws-v-grid > * > .widget-hbox .widget-html { display:none; }
.aletheia.ws .ws-v-grid > * > .widget-hbox button { height:24px !important; width:auto !important; padding:0 10px !important; font-size:12px !important; margin:0; }
.aletheia.ws .ws-v-inspect, .aletheia.ws .ws-v-inspect > * { overflow:hidden; max-width:100%; flex:none; }
.aletheia.ws .ws-v-inspect > .widget-hbox:nth-child(2) { align-items:flex-start; gap:14px; }
.aletheia.ws .ws-v-inspect > .widget-hbox:nth-child(2) > .widget-vbox:first-child { flex:0 1 auto; min-width:0; }
.aletheia.ws .ws-v-inspect > .widget-hbox:nth-child(2) > .widget-vbox:first-child img { width:auto !important; height:calc(100vh - 322px) !important; max-width:100%; object-fit:contain; border-radius:8px !important; }
.aletheia.ws .ws-v-inspect > .widget-hbox:nth-child(2) > .widget-vbox:last-child { flex:1 1 260px; min-width:0; max-height:calc(100vh - 320px); overflow:hidden; padding:0 !important; }
.aletheia.ws .ws-v-inspect > .widget-hbox:nth-child(2) > .widget-vbox:last-child > * { max-width:100%; min-width:0; flex-wrap:wrap; width:100% !important; } .aletheia.ws .ws-v-inspect .widget-slider { width:100% !important; flex-wrap:nowrap !important; } .aletheia.ws .ws-v-live select { box-sizing:border-box !important; } .aletheia.ws .ws-v-inspect > .widget-hbox:nth-child(2) > .widget-vbox:last-child button { width:auto !important; }
.aletheia.ws .ws-v-inspect > .widget-hbox:nth-child(3) { width:100% !important; height:104px; overflow-x:auto !important; overflow-y:hidden; padding:4px 0 !important; }
.aletheia.ws .ws-v-inspect > .widget-hbox:nth-child(3) img { width:72px !important; height:72px !important; }
.aletheia.ws .ws-v-inspect > .widget-hbox:nth-child(3) .widget-vbox { min-width:78px !important; overflow:hidden; }
.aletheia.ws .ws-v-inspect > .widget-hbox:nth-child(3) button { height:20px !important; font-size:11px !important; padding:0 2px !important; width:76px !important; }
/* the star window and other overlays stay on top */
.aletheia.ws .al-sc-modal { z-index:200; }
/* Session 49: real Windows scroll bars take room, so nothing may depend on them; the page itself never scrolls */
html:has(.aletheia.ws), .aletheia.ws { color-scheme:dark; } .aletheia.ws * { scrollbar-width:thin; scrollbar-color:#4A4F56 transparent; }
.lm-BoxPanel-child:has(.aletheia.ws), .jp-Notebook:has(.aletheia.ws), #rendered_cells:has(.aletheia.ws), .jp-Cell:has(.aletheia.ws), .lm-Widget:has(> .aletheia.ws) { overflow:hidden !important; }
.aletheia.ws .ws-cw-head { overflow:hidden; } .aletheia.ws .ws-body.img [id^="V"] label { white-space:nowrap; font-size:12px; } .aletheia.ws .ws-body.img [id^="V"] > div:first-child > div:first-child { display:flex; flex-wrap:nowrap; align-items:center; gap:10px; }
.aletheia.ws .ws-body.img [id^="V"] label input { margin:0 3px 0 0; vertical-align:-2px; }
.aletheia.ws .ws-win .ws-body canvas[id^="M"] { max-height:calc(100vh - 334px); } .aletheia.ws .ws-body.img { overflow-x:hidden; }
.cw-note { box-sizing:border-box; width:0; min-width:100%; font-size:12px; line-height:1.4; color:var(--ink2); padding:8px 16px 0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.lm-Widget:has(.aletheia.ws), .jp-Cell-outputWrapper:has(.aletheia.ws), .jp-Cell:has(.aletheia.ws), body:has(.aletheia.ws), #rendered_cells:has(.aletheia.ws) { padding:0 !important; margin:0 !important; border:0 !important; }
/* the circle window: the same buttons as your picture, one process at a time */
.aletheia.ws .ws-cw .ws-secs { display:flex !important; } .aletheia.ws .ws-cw.min .ws-secs { display:none !important; }
.aletheia.ws .ws-cw-left { overflow-x:hidden; } .aletheia.ws .ws-cw-left canvas[id^="M"] { max-height:calc(100vh - 356px); width:auto; max-width:100%; border-radius:8px !important; }
.aletheia.ws .ws-cw-left [id^="V"] { flex-wrap:nowrap !important; } .aletheia.ws .ws-cw-left [id^="V"] > div:first-child { flex:1 1 auto; min-width:0; } .aletheia.ws .ws-cw-left [id^="V"] > div:last-child:not(:first-child) { width:150px !important; flex:0 0 150px; } .aletheia.ws .ws-cw-left canvas[id^="L"] { width:150px; height:150px; }
.ws-cw:not([data-csec]) .ws-cw-left > [class*="pv-"]:not(.pv-picture), .ws-cw[data-csec="run"] .ws-cw-left > [class*="pv-"]:not(.pv-run), .ws-cw[data-csec="measure"] .ws-cw-left > [class*="pv-"]:not(.pv-measure), .ws-cw[data-csec="blink"] .ws-cw-left > [class*="pv-"]:not(.pv-blink), .ws-cw[data-csec="stars"] .ws-cw-left > [class*="pv-"]:not(.pv-stars), .ws-cw[data-csec="picture"] .ws-cw-left > [class*="pv-"]:not(.pv-picture) { display:none !important; }
.aletheia.ws.ws .ws-cw[data-csec="picture"] .ws-secs button.cw-sec-picture, .aletheia.ws.ws .ws-cw[data-csec="run"] .ws-secs button.cw-sec-run, .aletheia.ws.ws .ws-cw[data-csec="measure"] .ws-secs button.cw-sec-measure, .aletheia.ws.ws .ws-cw[data-csec="blink"] .ws-secs button.cw-sec-blink, .aletheia.ws.ws .ws-cw[data-csec="stars"] .ws-secs button.cw-sec-stars, .aletheia.ws.ws .ws-cw:not([data-csec]) .ws-secs button.cw-sec-picture { background:linear-gradient(180deg,#F4F6F8,#C9CED5) !important; color:#15171A !important; }
.aletheia.ws.ws.ws.night .ws-cw .ws-secs button { background:#1F0909 !important; color:#D9534D !important; }
/* night, last word (Session 48): no white or orange text or icon anywhere */
.aletheia.ws.ws.ws.night .ws-pt button, .aletheia.ws.ws.ws.night .ws-win button:not(.ws-primary):not([class*="ws-sec-"]), .aletheia.ws.ws.ws.night h3, .aletheia.ws.ws.ws.night h4, .aletheia.ws.ws.ws.night summary,
.aletheia.ws.ws.ws.night .al-card *, .aletheia.ws.ws.ws.night .ws-status *, .aletheia.ws.ws.ws.night .ws-explorer *, .aletheia.ws.ws.ws.night .ws-rail *, .aletheia.ws.ws.ws.night [class*="ws-wt"] button { color:#D9534D !important; }
.aletheia.ws.ws.ws.night svg { color:#D9534D !important; } .aletheia.ws.ws.ws.night .ws-ic, .aletheia.ws.ws.ws.night .ws-ic svg { stroke:#D9534D !important; }
.aletheia.ws.ws.ws.night [title="Drop images here, or click to choose"] svg, .aletheia.ws.ws.ws.night [title="Drop images here, or click to choose"] svg * { stroke:#D9534D !important; }
.aletheia.ws.ws.ws.night .rc-p { background:#2A0B0B !important; }
/* night: images and charts go red too */
.aletheia.ws.night img, .aletheia.ws.night canvas, .aletheia.ws.night svg image, .aletheia.ws.night iframe {
  filter:grayscale(1) sepia(1) hue-rotate(-38deg) saturate(6) brightness(.6); }
@media (max-width:1366px){ .aletheia.ws .ws-explorer { width:236px; } .aletheia.ws .ws-insp { width:330px; } }
""" + "ICONS_CSS" + "\n</style>"

STEP_NAMES = {"SOLVE": "Plate solve", "KNOWN CHECK": "Known check", "SURVEYS": "Surveys", "MEASURE": "Measure",
              "COMPARE": "Compare", "STARS + EMISSION": "Stars and emission", "PACK": "Submission pack"}


_DONE = set()      # Session 45: steps already shown as done (a newly finished one pops once)


def pipeline_vertical(states):
    """The steps, as an explorer list (replaces the Session 28 strip in this screen)."""
    out = []
    for name in app_mod.PIPE_STEPS:
        st, note = states.get(name, ("todo", ""))
        fresh = " fresh" if st == "done" and name not in _DONE else ""
        (_DONE.add if st == "done" else _DONE.discard)(name)
        out.append(f"<div class='ws-step {st}{fresh}'><i></i>{STEP_NAMES.get(name, name.title())}"
                   f"<span class='v'>{app_mod._esc(note)}</span></div>")
    return "<div class='ws-steps'>" + "".join(out) + "</div>"


# ------------------------------------------------------------------------------------------- menus, keys
MENUS = [
    ("File", [("Open an image…", "open"), ("Refresh image list", "refresh"), ("-", ""), ("Your data files…", "tab-data"),
              ("Options…", "tab-options"), ("-", ""), ("Health check", "health"), ("Build the sky library", "library")]),
    ("Image", [("Plate solve", "solve", "S"), ("Measure the nebula", "measure"), ("Compare with surveys", "compare", "B"),
               ("Stars and emission", "stars"), ("-", ""), ("Run everything", "runall", "R"), ("Stop", "stop", "Esc")]),
    ("Catalogues", [("Analyse the position", "analyse", "Enter"), ("Show the full star table", "table"),
                    ("Choose surveys…", "surveys")]),
    ("Stars", [("Central star window", "star"), ("Central star from Gaia only", "gaia")]),
    ("Report", [("Candidate report (PDF)", "report"), ("Submission pack", "pack"), ("Download cutouts (ZIP)", "cutouts"), ("Discovery record", "record"),
                ("-", ""), ("Open the reports folder", "reports")]),
    ("View", [("Your image", "win-image"), ("Field: live sky", "view-live"), ("Field: survey grid", "view-grid"),
              ("Field: processing", "view-inspect"), ("-", ""), ("Night mode", "night", "N"),
              ("Liquid effects on or off", "fx")]),
]


def _chrome_class():
    import anywidget
    import traitlets

    class Chrome(anywidget.AnyWidget):
        """Menu bar, keyboard shortcuts and night mode (the only JavaScript of the workspace)."""
        _esm = r"""
        function render({ model, el }) {
          const menus = model.get("menus");
          el.className = "ws-menubar";
          el.innerHTML = "";
          const logo = document.createElement("div"); logo.className = "ws-brand";
          const word = model.get("word");      // your pixel lettering (config/brand/wordmark.png), or the name in type
          logo.innerHTML = model.get("logo") + (word ? '<span class="ws-word" role="img" aria-label="Aletheia"></span>' : "<b>Aletheia</b>");
          if (word) logo.querySelector(".ws-word").style.setProperty("--word", `url(${word})`); el.appendChild(logo);
          let open = null;
          const close = () => { if (open) { open.classList.remove("open"); open = null; } };
          const send = (act) => {
            if (act === "night") { toggleNight(); return; }
            if (act === "fx") { if (window.aletheiaFx) window.aletheiaFx(); return; }
            if (act === "open") { const d = document.querySelector(".aletheia .al-drop, .aletheia input[type=file]");
              if (d) d.click(); return; }
            model.send({ act });
          };
          menus.forEach(([title, items]) => {
            const m = document.createElement("div"); m.className = "ws-m";
            const b = document.createElement("button"); b.className = "ws-mb"; b.textContent = title;
            const list = document.createElement("div"); list.className = "ws-list";
            items.forEach((it) => {
              if (it[0] === "-") { const s = document.createElement("div"); s.className = "ws-msep"; list.appendChild(s); return; }
              const r = document.createElement("button"); r.className = "ws-mi";
              r.innerHTML = `<span>${it[0]}</span>` + (it[2] ? `<kbd>${it[2]}</kbd>` : "");
              r.onclick = (e) => { e.stopPropagation(); close(); send(it[1]); };
              list.appendChild(r);
            });
            b.onclick = (e) => { e.stopPropagation(); const was = open === m; close(); if (!was) { m.classList.add("open"); open = m; } };
            b.onmouseenter = () => { if (open && open !== m) { close(); m.classList.add("open"); open = m; } };
            m.appendChild(b); m.appendChild(list); el.appendChild(m);
          });
          document.addEventListener("click", close);
          const root = () => el.closest(".aletheia") || document.querySelector(".aletheia");
          function toggleNight(force) {
            const r = root(); if (!r) return;
            const on = force === undefined ? !r.classList.contains("night") : force;
            r.classList.toggle("night", on);
            try { localStorage.setItem("aletheia.night", on ? "1" : "0"); } catch (e) {}
            document.querySelectorAll(".ws-night-btn").forEach((x) => x.classList.toggle("ws-on", on));
          }
          setTimeout(() => { try { if (localStorage.getItem("aletheia.night") === "1") toggleNight(true); } catch (e) {} }, 400);
          window.aletheiaNight = () => toggleNight();
          const setWin = (w) => { const r = root(); if (r) r.dataset.win = w; };
          // Session 48: the process shown in the picture window; a process you open yourself stays open during a run
          const setSec = (x, mine) => { const r = root(); if (!r) return; if (mine) r.dataset.secpin = "1"; else if (r.dataset.secpin) return; r.dataset.sec = x;
            const b = document.querySelector(".ws-body.img"); if (b) b.scrollTop = 0; };
          const setPane = (p) => { const r = root(); if (r) r.dataset.pane = p; };
          setTimeout(() => { const r = root(); if (r) { r.dataset.win = r.dataset.win || "image"; r.dataset.pane = r.dataset.pane || "workspace"; } }, 50);
          if (!window.__aletheiaSwitch) {
            window.__aletheiaSwitch = true;
            document.addEventListener("click", (e) => {
              const tile = e.target.closest ? e.target.closest(".rt[data-go]") : null, go = tile && tile.dataset.go;      // a tile of the run card
              if (go) { const cw = tile.closest(".ws-cw"), in_ = cw && cw.querySelector(".cw-sec-" + go + ".has"); if (in_) { cw.dataset.csec = go; return; }
                const b = document.querySelector(go === "field" ? ".ws-to-grid" : go === "star" ? ".ws-acts .ic-star, .ws-acts .ic-cspn" : ".ws-sec-" + go); if (b) b.click(); return; }
              const t = e.target.closest ? e.target.closest("button") : null; if (!t) return;
              for (const k of ["picture", "run", "measure", "blink", "stars"]) if (t.classList.contains("cw-sec-" + k)) { t.closest(".ws-cw").dataset.csec = k; return; }
              if (t.classList.contains("ws-night-btn")) { toggleNight(); return; }
              for (const v of ["live", "grid", "inspect"]) if (t.classList.contains("ws-to-" + v)) { const r = root(); if (r) r.dataset.view = v; }
              if (t.classList.contains("ws-go-image")) setWin("image");
              else if (t.classList.contains("ws-go-field") || t.classList.contains("ws-to-field")) setWin("field");
              for (const k of ["picture", "finds", "run", "measure", "blink", "stars", "record"]) if (t.classList.contains("ws-sec-" + k)) setSec(k, true);
              for (const k of ["workspace", "options", "data"]) if (t.classList.contains("ws-vt-" + k)) setPane(k);
            }, true);
          }
          model.on("msg:custom", (m) => { if (m && m.win) setWin(m.win); if (m && m.pane) setPane(m.pane);
            if (m && m.view) { const r = root(); if (r) r.dataset.view = m.view; }
            if (m && "busy" in m) { const r = root(); if (r) { if (m.busy && !r.dataset.busy) delete r.dataset.secpin; r.dataset.busy = m.busy || ""; } }
            if (m && m.sec) setSec(m.sec, false); });
          model.on("msg:custom", (m) => { if (m && m.night) toggleNight(); });
          if (!window.__aletheiaKeys) {
            window.__aletheiaKeys = true;
            document.addEventListener("keydown", (e) => {
              const t = e.target; const typing = t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT");
              if (e.key === "Escape") { send("stop"); close(); return; }
              if (typing) { if (e.key === "Enter" && t.closest(".ws-go")) { send("analyse"); } return; }
              if (e.ctrlKey || e.metaKey || e.altKey) return;
              const k = e.key.toLowerCase();
              if (k === "s") send("solve"); else if (k === "r") send("runall"); else if (k === "b") send("compare");
              else if (k === "n") toggleNight();
              else if (k === "/") { e.preventDefault(); const i = document.querySelector(".ws-go input"); if (i) i.focus(); }
            });
          }
        }
        export default { render };
        """
        _css = r"""
        .ws-menubar { display:flex; align-items:center; height:32px; gap:0; }
        .ws-brand { display:flex; align-items:center; gap:8px; margin:0 14px 0 2px; font:600 14px "Segoe UI Variable Text","Segoe UI",system-ui,sans-serif; color:#F3F3F3; }
        .aletheia.night .ws-brand { color:#D9534D; }
        .ws-brand img { width:20px; height:20px; display:block; }
        .ws-m { position:relative; }
        .aletheia.ws .ws-mb { all:unset; height:26px; padding:0 10px; display:flex; align-items:center; cursor:default; border-radius:3px;
          font:14px "Segoe UI Variable Text","Segoe UI",system-ui,sans-serif; color:#C6CACF; }
        .aletheia.ws .ws-mb:hover, .ws-m.open .ws-mb { background:#30343A; color:#fff; }
        .aletheia.night .ws-mb { color:#B2433E; } .aletheia.night .ws-m.open .ws-mb { background:#1F0909; }
        .ws-list { display:none; position:absolute; top:30px; left:0; min-width:260px; background:#26292D; border:1px solid #43474D;
          box-shadow:0 10px 28px rgba(0,0,0,.55); padding:5px 0; z-index:1000; border-radius:3px; }
        .aletheia.night .ws-list { background:#140505; border-color:#3A1212; }
        .ws-m.open .ws-list { display:block; }
        .aletheia.ws .ws-mi { all:unset; box-sizing:border-box; width:100%; height:30px; padding:0 14px 0 16px; display:flex; align-items:center;
          justify-content:space-between; cursor:default; font:14px "Segoe UI Variable Text","Segoe UI",system-ui,sans-serif; color:#F3F3F3; }
        .aletheia.ws .ws-mi:hover { background:#35506E; color:#DCE8F5; }
        .aletheia.night .ws-mi { color:#D9534D; } .aletheia.night .ws-mi:hover { background:#3A1212; }
        .ws-mi kbd { font:12px "Cascadia Mono",Consolas,monospace; color:#9A9FA5; }
        .ws-msep { height:1px; background:#36393E; margin:5px 0; }
        """
        menus = traitlets.List([]).tag(sync=True)
        logo = traitlets.Unicode("").tag(sync=True)
        word = traitlets.Unicode("").tag(sync=True)

        def __init__(self, handler, **kw):
            super().__init__(**kw)
            self.handler = handler
            self.on_msg(lambda _w, content, _b: self.handler(content.get("act")))
    return Chrome


# ------------------------------------------------------------------------------------------- build
def _h(text, icon=None):
    return W.HTML(f"<div class='ws-h'>{icon_svg(icon, 15) if icon else ''}{text}</div>")


def _pt(text, icon=None):
    return W.HTML(f"<div class='ws-pt'>{icon_svg(icon, 16) if icon else ''}{text}</div>")


def _btn(b, desc, icon=None, tip=None, extra=()):
    """Gives one of the app's buttons its workspace name, icon and tooltip (the handlers stay)."""
    b.description = desc
    if icon:
        b.add_class(f"ic-{icon}")
    if tip:
        b.tooltip = tip
    for c in extra:
        b.add_class(c)
    b.layout.width = "auto"
    return b


def apply(ui, base, extra_panels=()):
    """Turns the app's screen into the workspace. ui: the AletheiaApp (server edition)."""
    lay = W.Layout
    app_mod.pipeline_html = pipeline_vertical          # the steps list replaces the strip
    app_mod.progress_html = progress_liquid            # a liquid bar instead of 24 blocks
    css = CSS.replace("ICONS_CSS", icon_css())

    # --- menu bar
    def act(a):
        _act(ui, a)
    chrome = _chrome_class()(act, menus=MENUS, logo=(f"<img src='{app_mod._emblem_uri(base)}' alt=''>"
                                                     if app_mod._emblem_uri(base) else ""),
                             word=app_mod._emblem_uri(base, (255, 255, 255), "wordmark.png") or "")
    ui._ws_chrome = chrome
    import aletheia_record as record
    import aletheia_shells as shells
    import aletheia_glass as glass                     # Session 45: the liquid glass finish
    menu = W.HBox([chrome, W.HTML(layout=lay(flex="1 1 auto")), ui.services])
    menu.add_class("ws-menu")

    # --- toolbar: the app's own buttons, renamed, with icons
    ui.pos.placeholder = "Go to a name, PN G or RA Dec"
    ui.size.placeholder = "Size, arcmin"
    try:
        ui.pos.layout.width, ui.size.layout.width = "250px", "80px"
    except Exception:
        pass
    _btn(ui.go, "Analyse", "analyse", "Check this position against the catalogues and surveys (Enter)")
    ui.go.button_style = ""
    ui.mine_hint.tooltip = "Optional: an object name or the RA Dec of anything in the picture makes solving faster"
    ui.mine_width.tooltip = "Optional: the width of the whole picture; with neither, the whole sky is searched"
    ui.size.add_class("ws-size")
    go = W.HBox([ui.pos, ui.size, ui.go])
    go.add_class("ws-go")
    _btn(ui.mine_solve, "Solve", "solve", "Plate solve the chosen image (S)", ("ws-lbl-keep",))
    _btn(ui.mine_measure_btn, "Measure", "measure", "Centre, size and angle of the nebula", ("ws-lbl",))
    _btn(ui.mine_cmp_btn, "Compare", "compare", "Blink, fade and difference your image against the surveys (B)", ("ws-lbl",))
    _btn(ui.mine_neb_btn, "Stars", "stars", "Star removal and emission maps", ("ws-lbl",))
    _btn(ui.gaia_btn, "Central star", "cspn", "Central star from Gaia at the typed position", ("ws-lbl",))
    _btn(ui.mine_all_btn, "Run all", "run", "Run everything on the clicked spot (R)", ("ws-primary",))
    _btn(ui.mine_stop, "Stop", "stop", "Stop now (Esc)")
    for b, d, tip in ((ui.live_btn, "Live sky", "A zoomable sky at the analysed position, from the surveys you chose. "
                                                  "Drag to pan, scroll to zoom, switch surveys at the top."),
                      (ui.grid_btn, "Survey grid", "Every survey you chose, side by side at the same scale and centre, "
                                                   "so you can see at a glance where the nebula shows and where not."),
                      (ui.insp_btn, "Processing", "One survey at a time with stretch, smoothing and H-alpha minus red "
                                                  "difference, to bring out faint nebulosity.")):
        _btn(b, d, None, tip)
    views = W.HBox([ui.live_btn, ui.grid_btn, ui.insp_btn])
    views.add_class("ws-seg")
    night = W.Button(description="Night", tooltip="Red night mode for the telescope (N)")
    night.add_class("ic-night")
    night.add_class("ws-night-btn")
    night.add_class("ws-lbl")
    # Session 43: Night is handled only in the browser (no round trip to Python), so it works at once even
    # while a long job is running
    s1, s2, s3 = (W.HTML() for _ in range(3))
    for s in (s1, s2, s3):
        s.add_class("ws-sep")
    tools = W.HBox([go, s1, ui.mine_solve, ui.mine_measure_btn, ui.mine_cmp_btn, ui.mine_neb_btn, ui.gaia_btn, s2,
                    ui.mine_all_btn, ui.mine_stop, W.HTML(layout=lay(flex="1 1 auto")), views, s3, night])
    tools.add_class("ws-tools")

    # --- explorer (left), with vertical tabs: Workspace / Options / Data
    ui.mine_hint.placeholder = "Rough position (optional)"
    ui.mine_width.placeholder = "Image width, e.g. 0.5 deg (optional)"
    credit = _credit_box(ui, base)
    workspace = W.VBox([
        _h("Images", "image"), ui.mine_uploader, ui.mine_files,
        ui.mine_hint, ui.mine_width,
        _h("Steps", "known"), ui.pipe,
        _h("Image credit", "report"), credit])
    workspace.add_class("ws-pane-in")
    try:
        cut_zone = list(ui.options.children)
    except Exception:
        cut_zone = []
    options = W.VBox([_h("Searching", "options"), ui.mine_auto, *cut_zone,
                      _h("Compare and emission", "compare"), ui.mine_cmp_mode, ui.mine_cmp_up, ui.mine_neb_mode,
                      _h("Results", "table"), ui.show_marks,
                      _h("AstroBin", "surveys"), _astrobin_box(ui, base),
                      _h("Star-first search", "stars"), _starfirst_box(ui, base),
                      _h("Maintenance", "health"), W.HBox([ui.lib_btn, ui.health_btn], layout=lay(gap="8px", flex_flow="row wrap"))])
    _btn(ui.lib_btn, "Sky library", "library")
    _btn(ui.health_btn, "Health check", "health")
    data = W.VBox(list(extra_panels) or [_h("Your data files", "table")])
    panes = {"workspace": workspace, "options": options, "data": data}
    tabs = {}
    for key, label in (("workspace", "Workspace"), ("options", "Options"), ("data", "Data")):
        tb = W.Button(description=label, tooltip=label)
        tabs[key] = tb
    vtabs = W.VBox(list(tabs.values()))
    vtabs.add_class("ws-vtabs")
    explorer = W.VBox(list(panes.values()))
    explorer.add_class("ws-explorer")

    # Session 33b: switching tabs and windows happens in the browser at once (no wait for Python)
    for k, p in panes.items():
        p.add_class(f"ws-pane-{k}")
    for k, tb in tabs.items():
        tb.add_class(f"ws-vt-{k}")

    def show_tab(key):
        chrome.send({"pane": key})
    ui._ws_tab = show_tab

    # --- the work window (centre): your image, or the field
    img_tab = W.Button(description="Your image", tooltip="Your solved image")
    img_tab.add_class("ic-image")
    field_tab = W.Button(description="Field", tooltip="The analysed position: live sky, survey grid, processing")
    field_tab.add_class("ic-field")
    wtabs = W.HBox([img_tab, field_tab])
    wtabs.add_class("ws-wtabs")
    title = W.HTML()
    title.add_class("ws-title")
    ui._ws_title = title
    wt = W.HBox([wtabs, title, ui.table_btn, ui.hires_btn])
    wt.add_class("ws-wt")
    _btn(ui.table_btn, "Star table", "table")
    _btn(ui.hires_btn, "Sharper surveys", "download")
    ui.hires_btn.button_style = ""
    ui.mine_files.description = ""
    ui.mine_files.layout.width = "100%"
    # Session 44b: the Blink settings beside Blink itself (shown once a comparison is on screen)
    cmp_bar = W.HBox([W.HTML("<span class='ws-note'>Blink</span>"), ui.mine_cmp_mode, ui.mine_cmp_up],
                     layout=lay(gap="8px", align_items="center", display="none"))
    cmp_bar.add_class("ws-cmpbar")
    ui._ws_cmp_bar = cmp_bar
    # Session 47: the chosen picture while it is not solved yet (the solved one and its results stay behind it)
    nxt = W.HTML()
    nxt.add_class("ws-next")
    ui.mine_find_say.layout.display = "none"
    img_body = W.VBox([nxt, ui.mine_rec_out, ui.mine_find_out, ui.mine_find_say, ui.mine_all_out, ui.mine_meas_out, cmp_bar, ui.mine_cmp_out, ui.mine_neb_out, ui.mine_out])
    img_body.add_class("ws-body")
    # Session 48: one process at a time, each fitting the window; Run all shows each as it finishes
    for w, k in ((ui.mine_find_out, "finds"), (ui.mine_rec_out, "record"), (ui.mine_all_out, "run"), (ui.mine_meas_out, "measure"), (cmp_bar, "blink"), (ui.mine_cmp_out, "blink"),
                 (ui.mine_neb_out, "stars"), (ui.mine_out, "picture")):
        w.add_class(f"pv-{k}")
    secs = {}
    for k, label, tip in (("picture", "Picture", "Your picture with the sky grid, pins and the circle tool"),
                          ("finds", "Finds", "Small round glows Aletheia found in your picture by itself"),
                          ("run", "Run all", "Every step of Run all, and how each one went"),
                          ("measure", "Measure", "Size, centre and angle of the nebula"),
                          ("blink", "Blink", "Blink and fade your picture with every survey of this field"),
                          ("stars", "Stars and emission", "Star removal and emission maps"),
                          ("record", "Record", "The discovery record: every find, check and judgement, which cannot be changed unseen")):
        secs[k] = W.Button(description=label, tooltip=tip)
        secs[k].add_class("ws-sec")
        secs[k].add_class(f"ws-sec-{k}")
    ui._ws_find_btn = secs["finds"]
    sec_bar = W.HBox(list(secs.values()))
    sec_bar.add_class("ws-secs")
    full = lambda out: bool(out.outputs)

    def sec_state():
        have = dict(picture=ui.mine_sol is not None, finds=full(ui.mine_find_out), record=full(ui.mine_rec_out), run=full(ui.mine_all_out), measure=full(ui.mine_meas_out),
                    blink=full(ui.mine_cmp_out), stars=full(ui.mine_neb_out))
        for k, b in secs.items():
            (b.add_class if have[k] else b.remove_class)("has")
    for out in (ui.mine_rec_out, ui.mine_find_out, ui.mine_all_out, ui.mine_meas_out, ui.mine_cmp_out, ui.mine_neb_out, ui.mine_out):
        out.observe(lambda _c: sec_state(), names="outputs")
    field_body = W.VBox([ui.table, ui.info, ui.live, ui.grid, ui.inspect])
    field_body.add_class("ws-body")
    field_body.add_class("field")
    idtab = W.HTML("<div class='ws-idtab'>image</div>")
    ui._ws_idtab = idtab
    win = W.HBox([idtab, W.VBox([wt, sec_bar, img_body, field_body], layout=lay(flex="1 1 auto", min_width="0"))])
    win.add_class("ws-win")
    # Session 44b: circles analysed on their own open in windows over the picture (minimise, close)
    circles = W.VBox([])
    circles.add_class("ws-circles")
    ui._circle_layer = circles
    center = W.VBox([win, circles])
    center.add_class("ws-center")

    img_body.add_class("img")
    img_tab.add_class("ws-go-image")
    field_tab.add_class("ws-go-field")
    for b in (ui.live_btn, ui.grid_btn, ui.insp_btn, ui.go):
        b.add_class("ws-to-field")
    for w, b, k in ((ui.live, ui.live_btn, "live"), (ui.grid, ui.grid_btn, "grid"), (ui.inspect, ui.insp_btn, "inspect")):
        w.add_class(f"ws-v-{k}")
        b.add_class(f"ws-to-{k}")

    ui._next_view = _next_viewer(ui, base, nxt, img_body)

    def show_win(which):
        chrome.send({"win": "image" if which == "image" else "field"})
        _title(ui)
    ui._ws_win = show_win

    # the old two-mode switch now chooses the window
    def mode(which):
        if which == "image" and ui.mine.layout.display == "none":
            try:
                ui._mine_toggle()          # fills the drop zone and the image list once
            except Exception:
                pass
        ui.mine.layout.display = "none"
        show_win("image" if which == "image" else "field")
    ui._mode = mode
    _orig_view = ui._view

    def view(which):
        chrome.send({"view": which})
        _orig_view(which)
    ui._view = view

    # --- inspector (right)
    _btn(ui.report_btn, "Candidate report (PDF)", "report", extra=("ws-primary", "ws-wide"))
    _btn(ui.pack_btn, "Submission pack", "pack")
    _btn(ui.star_btn, "Star window", "cspn")
    _btn(ui.download, "Cutouts (ZIP)", "download")
    _btn(ui.surveys_btn, "Choose surveys", "surveys")
    acts = W.HBox([ui.report_btn, ui.pack_btn, ui.star_btn, ui.download, ui.surveys_btn])
    acts.add_class("ws-acts")
    insp = W.VBox([_pt("Verdict and evidence"), ui.summary, _pt("Actions", "report"), acts, ui.pack_box, ui.sidebar])
    insp.add_class("ws-insp")
    ui.sidebar.layout.width, ui.sidebar.layout.min_width, ui.sidebar.layout.padding = "auto", "0", "8px 14px"

    # --- status bar
    keys = W.HTML("<div class='ws-keys'><kbd>S</kbd>solve<kbd>R</kbd>run all<kbd>B</kbd>blink<kbd>N</kbd>night"
                  "<kbd>/</kbd>go to<kbd>Esc</kbd>stop</div>")
    readout = W.HTML("<div class='ws-readout'></div>")
    ui.mine_status.add_class("ws-mstatus")
    status = W.HBox([readout, ui.loader, ui.status, ui.mine_status, ui.bar, W.HTML(layout=lay(flex="1 1 auto")), keys])
    status.add_class("ws-status")

    main = W.HBox([vtabs, explorer, center, insp])
    main.add_class("ws-main")
    # Session 40: the old layout must not show the same output areas a second time (hidden): every picture's
    # script then ran twice, so Circle, Blink and other toggles switched on and straight off again
    outs = {id(w) for w in (ui.mine_rec_out, ui.mine_find_out, ui.mine_all_out, ui.mine_meas_out, ui.mine_cmp_out, ui.mine_neb_out, ui.mine_out,
                            ui.mine_uploader)}

    def prune(box):
        if not hasattr(box, "children"):
            return
        box.children = tuple(c for c in box.children if id(c) not in outs)
        for c in box.children:
            prune(c)
    prune(ui.mine)
    hidden = W.VBox([ui.mine, ui.search_panel, ui.options], layout=lay(display="none"))
    kids = [W.HTML(app_mod.APP_CSS + css + '<style>' + shells.CSS + record.CSS + '</style>' + glass.css()), glass.install(ui, base), menu, tools, main, status, ui.sc_box, hidden]   # base skin, then ours
    ui.ui.children = tuple(kids)
    ui.ui.add_class("ws")
    ui.summary.value = ("<div class='al-cards'><div class='al-card'><div class='al-title'>Nothing analysed yet</div>"
                        "<div class='al-muted'>Open an image and Solve it, then click the nebula; or type a position "
                        "in the Go to field and press Analyse. The verdict and the evidence appear here.</div></div></div>")

    # the window title follows what is on screen
    old_refresh = ui._pipe_refresh

    def refresh():
        old_refresh()
        _title(ui)
    ui._pipe_refresh = refresh
    for w in (ui.status, ui.mine_status, ui.summary, ui.sc_body):   # Session 33b: plain written sentences
        w.observe(lambda ch, w=w: _tidy_widget(w, ch), names="value")
    mode("image")
    ui._pipe_refresh()
    ui._record_show()
    return ui


def _astrobin_box(ui, base):
    """Session 39: AstroBin images you look at yourself. A bookmark copies what an AstroBin page shows, you paste
    it here, and images you download into the inbox are checked automatically (aletheia_abclip)."""
    import threading
    import aletheia_abclip as abc
    import aletheia_astrobin as ab
    import aletheia_sweep as swp
    import aletheia_upload as up
    cfg = ab.settings(base)

    def reports():
        try:
            return ui._reports_dir()
        except Exception:
            return None
    page = None
    try:   # the bookmark page, where Windows can open it
        rd = reports() or (Path(base) / "results")
        rd.mkdir(parents=True, exist_ok=True)
        page = rd / "Send to Aletheia (bookmark).html"
        page.write_text(abc.bookmark_page(), encoding="utf-8")
    except Exception:
        pass
    win = ui._win_path(page) if page and hasattr(ui, "_win_path") else str(page)
    inbox = abc.inbox_dir(base)
    try:
        inbox.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    steps = W.HTML(
        "<div class='ws-note' style='line-height:1.5'>"
        f"<b>1.</b> Once: open <b>{win}</b> and drag the button to your bookmarks bar.<br>"
        "<b>2.</b> On AstroBin, click <b>Send to Aletheia</b> on an image page (or a search page) and paste here.<br>"
        f"<b>3.</b> Images you download go in <b>{ui._win_path(inbox) if hasattr(ui, '_win_path') else inbox}</b>: "
        "they are checked automatically.</div>")
    paste = W.Textarea(placeholder="Paste what the bookmark copied (or AstroBin links)")
    paste.layout.width = "100%"
    add = W.Button(description="Add to queue")
    add.add_class("ic-run")
    check = W.Button(description="Check inbox now")
    hours = W.BoundedFloatText(value=float(cfg.get("min_hours", 7)), min=0, max=200, step=1,
                               description="Min hours")
    hours.tooltip = "Images with less total integration are kept in the queue but marked below your limits."
    auto = W.Checkbox(value=bool(cfg.get("inbox_auto", True)), description="Check new inbox images automatically",
                      indent=False)
    msg = W.HTML()
    table = W.HTML(ab.queue_html(base))
    running = {"on": False}

    def say(t):
        msg.value = f"<span class='ws-note'>{tidy(str(t))}</span>"

    def save_cfg(_=None):
        p = Path(base) / "config" / "astrobin.json"
        try:
            c = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            c = {}
        c.update(min_hours=float(hours.value), inbox_auto=bool(auto.value))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(c, indent=1), encoding="utf-8")
    hours.observe(save_cfg, names="value")
    auto.observe(save_cfg, names="value")

    def do_add(_):
        items = abc.parse_clip(paste.value)
        if not items:
            say("Nothing recognised. Paste what the Send to Aletheia bookmark copied, or AstroBin links.")
            return
        say("Adding (and listing what is catalogued in each field)...")

        def work():
            say(abc.add(base, items))
            table.value = ab.queue_html(base)
            paste.value = ""
        threading.Thread(target=work, daemon=True).start()
    add.on_click(do_add)

    def solve(path, hint):
        return up.plate_solve(path, ui._api_key(), lambda m: None, cache_dir=Path(base) / "results" / "solved",
                              hint=hint, scales_file=Path(base) / "config" / "plate_scales.json",
                              index_dirs=ui._index_dirs())

    def do_check(_):
        if running["on"] or (getattr(ui, "_ab_watch", None) and ui._ab_watch[1]["on"]):
            say("Already checking the inbox")
            return
        running["on"] = True
        check.disabled = True

        def work():
            try:
                say(abc.check_inbox(base, solve, ui.registry, progress=say, reports_dir=reports()))
            except Exception as exc:
                say(f"Stopped: {type(exc).__name__}: {exc}")
            table.value = ab.queue_html(base)
            check.disabled = False
            running["on"] = False
        threading.Thread(target=work, daemon=True).start()
    check.on_click(do_check)
    if not getattr(ui, "_ab_watch", None):
        def say_and_refresh(t):
            say(t)
            table.value = ab.queue_html(base)
        ui._ab_watch = abc.watch(base, solve, ui.registry, say_and_refresh, reports)
    btns = W.HBox([add, check])
    btns.layout.flex_flow, btns.layout.gap = "row wrap", "8px"
    box = W.VBox([steps, paste, btns, hours, auto, msg, table])
    box.add_class("ws-credit")
    return box


def _starfirst_box(ui, base):
    """Session 42: the star-first search (aletheia_starfirst), steps 1 to 5, each in the background."""
    import threading
    import aletheia_starfirst as sf
    mode = W.ToggleButtons(options=[("Whole sky", "sky"), ("Galactic band", "band"), ("Area", "area")], value="sky")
    mode.tooltip = "Whole sky: north and south, about 1,700 tiles, nearest the galactic plane first (resumable)"
    tmin = W.BoundedIntText(value=25000, min=10000, max=200000, step=1000, description="Teff from (K)")
    tmin.tooltip = "Stars cooler than this are left out. Lower it (e.g. 18000) to include cooler stars as well."
    lfrom = W.BoundedFloatText(value=60, min=0, max=360, description="l from")
    lto = W.BoundedFloatText(value=140, min=0, max=360, description="l to")
    bmax = W.BoundedFloatText(value=20, min=3, max=60, description="|b| up to")
    area = W.Text(placeholder="Centre (RA Dec or a name) and radius in deg, e.g. 01 16 44 +60 00 52 5 or M31 4")
    top = W.BoundedIntText(value=40, min=5, max=500, description="Check top")
    for w in (lfrom, lto, bmax, area, top, tmin):
        w.layout.width = "100%"
    b1 = W.Button(description="1  Learn the profile")
    b2 = W.Button(description="2  Find hot stars")
    b4 = W.Button(description="4  Test on known PNe")
    b5 = W.Button(description="3+5  Shells and queue")
    b5.add_class("ic-run")
    stopb = W.Button(description="Stop")
    msg = W.HTML()
    summary = W.HTML()
    busy = {"on": False, "stop": False}

    def say(t):
        msg.value = f"<span class='ws-note'>{tidy(str(t))}</span>"

    def reports():
        try:
            return ui._reports_dir()
        except Exception:
            return None

    def show_summary():
        L = []
        p = sf.load_profile(base)
        if p:
            L += sf.profile_lines(p)[1:4]
        st = sf._load_json(sf.folder(base, "stars") / "candidates.json", [])
        if st:
            L.append(f"{len(st)} hot-star candidates so far ({sum(1 for x in st if not x.get('known_nearby'))} "
                     "with no known PN nearby)")
        bm = sf._load_json(sf.folder(base, "test") / "summary.json", {})
        if bm.get("ok"):
            L += sf.benchmark_lines(bm)[:1] + sf.benchmark_lines(bm)[-1:]
        summary.value = "<div class='ws-note' style='line-height:1.45'>" + "<br>".join(L) + "</div>"
    show_summary()

    def tiles():
        if mode.value == "sky":
            return sf.tiles_sky()
        if mode.value == "band":
            return sf.tiles_band(lfrom.value, lto.value, (2.0, float(bmax.value)))
        import aletheia_astrobin as ab
        txt = area.value.strip()
        a = ab.parse_area(txt) if txt else None
        if not a or a["kind"] != "position":
            raise ValueError("type a centre and a radius, e.g. 01 16 44 +60 00 52 5")
        return sf.tiles_area(a["coord"], a["radius_deg"])

    def run(job):
        if busy["on"]:
            say("Already running: press Stop first")
            return
        busy.update(on=True, stop=False)

        def work():
            try:
                out = job()
                if out:
                    say(out)
            except Exception as exc:
                say(f"Stopped: {type(exc).__name__}: {exc}")
            sf.copy_to_reports(base, reports())
            show_summary()
            busy["on"] = False
        threading.Thread(target=work, daemon=True).start()
    stopping = lambda: busy["stop"]
    b1.on_click(lambda _: run(lambda: "Profile saved. " + " ".join(sf.profile_lines(sf.build_profile(base, progress=say))[1:2])))
    b2.on_click(lambda _: run(lambda: f"Step 2 done: {len(sf.find_stars(base, tiles(), progress=say, stop=stopping, teff_min=float(tmin.value)))} "
                                      "candidates in all (Reports/Star-first/stars/candidates.csv)"))
    b4.on_click(lambda _: run(lambda: " ".join(sf.benchmark_lines(sf.benchmark(base, progress=say, stop=stopping)))))
    b5.on_click(lambda _: run(lambda: sf.queue(base, top=int(top.value), progress=say, stop=stopping,
                                               reports_dir=reports())))

    def do_stop(_):
        busy["stop"] = True
        say("Stopping after the current star or tile...")
    stopb.on_click(do_stop)
    btns = W.VBox([W.HBox([b1, b2]), W.HBox([b4, b5]), stopb])
    for h in btns.children[:2]:
        h.layout.flex_flow, h.layout.gap = "row wrap", "8px"
    box = W.VBox([W.HTML("<div class='ws-note'>Hot stars that look like PN central stars, at a PN-like distance, and "
                         "tied to no known PN or nebula; then a faint [O III] or H-alpha shell around them. Run the "
                         "steps in order; each is saved and can resume.</div>"),
                  mode, lfrom, lto, bmax, area, tmin, top, btns, msg, summary])
    box.add_class("ws-credit")
    return box


def _credit_box(ui, base):
    """Session 35: who took the chosen image. Saved per image in data/image_credits.json and used in the
    report, the dossier and the draft emails."""
    import aletheia_credits as cr
    who = W.Text(placeholder="Photographer (as they want to be credited)")
    link = W.Text(placeholder="Link to the original (AstroBin, website)")
    perm = W.Dropdown(options=[""] + cr.PERMISSION, value="")
    perm.tooltip = "Has the photographer agreed to their image being used for this discovery?"
    note = W.HTML()
    for w in (who, link, perm):
        w.layout.width = "100%"
    state = {"busy": False}

    def current():
        return str(ui.mine_files.value or "")

    def show(_=None):
        state["busy"] = True
        rec = cr.get(base, current())
        who.value, link.value = rec.get("photographer", ""), rec.get("link", "")
        perm.value = rec.get("permission", "") if rec.get("permission", "") in perm.options else ""
        note.value = ""
        state["busy"] = False

    def save(_=None):
        if state["busy"] or not current():
            return
        cr.put(base, current(), photographer=who.value, link=link.value, permission=perm.value)
        note.value = "<span class='ws-note'>Saved for this image</span>" if (who.value or link.value) else ""
    ui.mine_files.observe(show, names="value")
    who.observe(save, names="value")
    link.observe(save, names="value")
    perm.observe(save, names="value")
    who.continuous_update = link.continuous_update = False
    show()
    box = W.VBox([who, link, perm, note])
    box.add_class("ws-credit")
    return box


def progress_liquid(a, b, step=""):
    """Session 33b: a smooth, liquid progress bar with the percentage."""
    b = max(0.0, min(100.0, float(b)))
    return (f"<div class='ws-prog'><div class='ws-prog-track'><div class='ws-prog-fill' style='width:{b:.1f}%'></div></div>"
            f"<span class='ws-pct'>{b:.0f}%</span></div>")


def tidy(html):
    """Messages read as written sentences: a semicolon between clauses becomes a full stop and a capital
    (only in the text, never inside HTML tags or styles)."""
    import re
    parts = re.split(r"(<[^>]*>)", str(html))
    out = []
    for p in parts:
        if p.startswith("<"):
            out.append(p)
            continue
        p = re.sub(r";\s+([a-z])", lambda m: ". " + m.group(1).upper(), p)
        p = re.sub(r";\s+", ". ", p)
        out.append(p)
    return "".join(out)


def _tidy_widget(w, ch):
    v = ch.get("new") or ""
    if ";" not in v:
        return
    t = tidy(v)
    if t != v:
        w.value = t


def _next_viewer(ui, base, box, body):
    """Session 47: shows a chosen picture that is not solved yet, at once. The reading happens beside everything else."""
    import threading
    state = {"want": None}

    def picture(path):
        import aletheia_upload as up
        if path.suffix.lower() in (".jpg", ".jpeg", ".png"):
            from PIL import Image
            Image.MAX_IMAGE_PIXELS = None
            im = Image.open(path)
            im.draft("RGB", (1400, 1400))
            im = im.convert("RGB")
            im.thumbnail((1400, 1400))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=85)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        import aletheia_glass as glass
        grey, rgb, _h = up.read_image(path)
        f = max(1, max(grey.shape) // 1400)
        return glass.preview_uri(up.reduce(grey, f), up.reduce(rgb, f).clip(0, 255).astype("uint8") if rgb is not None else None, 1400)

    def view(name, path, solved):
        key = (name, str(path) if path else None)
        if state["want"] == key:
            _title(ui)
            return
        state["want"] = key
        _title(ui)
        if path is None:                       # solved (or nothing chosen): the real viewer
            body.remove_class("is-next")
            box.value = ""
            return
        say = "Not solved yet. Press <b>Solve</b>, or <b>Run all</b> for every step."
        if solved:
            say += f" The results on the right belong to {app_mod._esc(solved)}."
        box.value = f"<div class='ws-nextsay'>{say}</div>"
        body.add_class("is-next")

        def work():
            try:
                uri = picture(path)
            except Exception as exc:
                uri, err = None, " ".join(str(exc).split())[:160]
            if state["want"] != key:           # another picture was chosen meanwhile
                return
            box.value = (f"<div class='ws-nextsay'>{say}</div>" + (f"<img src='{uri}' alt='{app_mod._esc(name)}'>" if uri else
                         f"<div class='ws-nextsay'>This picture could not be shown: {app_mod._esc(err)}</div>"))
        threading.Thread(target=work, daemon=True, name="aletheia-next-picture").start()
    return view


def _title(ui):
    t = getattr(ui, "_ws_title", None)
    if t is None:
        return
    bits = []
    try:
        name = str(ui.mine_files.value or "")
        if name:
            bits.append(f"<b>{app_mod._esc(name)}</b>")
        sol = getattr(ui, "mine_sol", None)
        if sol is not None and Path(str(sol["path"])).name != Path(name).name:
            sol = None                       # Session 47: another picture is chosen now
        if sol is not None:
            try:
                from astropy.wcs.utils import proj_plane_pixel_scales
                import numpy as np
                sc = float(np.mean(proj_plane_pixel_scales(sol["wcs"]))) * 3600
                bits.append(f"<span class='n'>{sc:.2f}″/px</span>")
            except Exception:
                pass
            m = str(sol.get("method", ""))
            if m:
                bits.append(app_mod._esc(m.split("(")[0].strip()))
        else:
            bits.append("not solved yet" if name else "no image chosen")
        r = getattr(ui, "result", None)
        if r is not None:
            c = r["coord"]
            bits.append(f"<span class='n'>field {c.ra.to_string('h', sep=' ', precision=1)} "
                        f"{c.dec.to_string(sep=' ', precision=0, alwayssign=True)}</span>")
    except Exception:
        pass
    t.value = " · ".join(bits)
    try:
        stem = str(ui.mine_files.value or "image").rsplit(".", 1)[0].replace(" ", "_")[:28]
        ui._ws_idtab.value = f"<div class='ws-idtab'>{app_mod._esc(stem)}</div>"
    except Exception:
        pass


ACTIONS = {
    "solve": "mine_solve", "measure": "mine_measure_btn", "compare": "mine_cmp_btn", "stars": "mine_neb_btn",
    "runall": "mine_all_btn", "analyse": "go", "table": "table_btn", "surveys": "surveys_btn", "star": "star_btn",
    "gaia": "gaia_btn", "report": "report_btn", "pack": "pack_btn", "cutouts": "download", "health": "health_btn",
    "library": "lib_btn", "refresh": "mine_refresh",
}


def _act(ui, a):
    """A menu item or a key: presses the same button the toolbar has."""
    try:
        if a == "stop":
            ui._request_stop()
            return
        if a in ACTIONS:
            b = getattr(ui, ACTIONS[a])
            if not b.disabled:
                if a in ("solve", "measure", "compare", "stars", "runall"):
                    ui._ws_win("image")
                b.click()
            return
        if a == "record":
            ui._rec_all = True
            ui._record_show()
            ui._ws_win("image")
            ui._sec("record")
            return
        if a == "reports":
            ui._open_reports()
            return
        if a.startswith("tab-"):
            ui._ws_tab(a[4:])
            return
        if a == "win-image":
            ui._ws_win("image")
            return
        if a.startswith("view-"):
            ui._ws_win("field")
            ui._view(a[5:])
            return
    except Exception as exc:
        try:
            import aletheia_health as hl
            hl.log_problem(f"workspace: {a}", exc)
        except Exception:
            pass
