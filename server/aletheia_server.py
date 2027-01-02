"""
aletheia_server: the private server edition (Session 31). The full Aletheia, served as a web page by Voila
from your own server (an Oracle Always Free machine), for the two of you only.

Compared with Colab:
  - Everything lives in one folder on the server (ALETHEIA_HOME, normally /opt/aletheia/data), laid out like
    My Drive > Aletheia: config, data, uploads, results, library, index. Nothing is copied at each start.
  - Opening the page is fast: the slow jobs (planetarynebulae.net copy, sky library, health check) run on
    the server by themselves (`python -m aletheia_server maintain`, after installing and every Sunday).
  - Clicks on your image, drawn circles and dropped files reach Aletheia through an invisible Bridge widget
    (Colab used its own channel).
  - "Your data files" at the bottom: upload own_catalogue.csv, designated_objects.csv or the saved ranking
    model once; they are kept on the server.
Logins and https are handled in front of this page by Caddy (see install.sh); this page never sees passwords.
"""
import csv
import datetime as dt
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("ALETHEIA_HOME", "/opt/aletheia/data"))
SUBDIRS = ("config", "data", "uploads", "results", "library", "index")
REGISTRY_DAYS = 7
# files you may upload in "Your data files", and where each one goes
DATA_FILES = {"own_catalogue.csv": "data", "designated_objects.csv": "data", "planetarynebulae_net.csv": "data",
              "hash_pn.csv": "data",
              "rank_model.json": "config", "ranking_accuracy.json": "config", "benchmark.json": "config",
              "dossier.json": "config"}


def ensure_base(base=BASE):
    base = Path(base)
    for sub in SUBDIRS:
        (base / sub).mkdir(parents=True, exist_ok=True)
    code = base / "code"                     # the health check expects Aletheia/code, as on Drive
    if code.is_symlink() and code.resolve() != HERE:
        code.unlink()
    if not code.exists():
        try:
            code.symlink_to(HERE, target_is_directory=True)
        except OSError:
            pass
    brand = base / "config" / "brand"
    if not brand.exists():
        import base64
        from brand_data import BRAND
        brand.mkdir(parents=True, exist_ok=True)
        for name, data in BRAND.items():
            (brand / f"{name}.png").write_bytes(base64.b64decode(data))
    seed = HERE / "seed_config"
    if seed.exists():
        for f in seed.iterdir():
            if not (base / "config" / f.name).exists():
                shutil.copy2(f, base / "config" / f.name)
    return base


def load_csv(path):
    path = Path(path)
    return list(csv.DictReader(path.open(encoding="utf-8-sig"))) if path.exists() else []


def registry(base=BASE):
    """The survey list (CDS MocServer), kept for a week so the page opens faster."""
    import aletheia_panels as pn
    f = Path(base) / "results" / "registry.json"
    try:
        if f.exists() and time.time() - f.stat().st_mtime < REGISTRY_DAYS * 86400:
            reg = json.loads(f.read_text())
            if [r["key"] for r in reg] == [r[0] for r in pn.REGISTRY]:      # a survey was added: make the list anew
                return reg
    except Exception:
        pass
    reg = pn.resolve_surveys()
    try:
        tmp = f.with_suffix(".part")
        tmp.write_text(json.dumps(reg))
        tmp.replace(f)
    except Exception:
        pass
    return reg


def _app_class():
    """The Colab screen, with the server's own folders instead of Colab's local disk plus Google Drive."""
    import aletheia_app as app

    class ServerApp(app.AletheiaApp):
        def _lib_dirs(self):
            return self.base / "library", None

        def _index_dirs(self):
            # Session 32: the whole-sky index files live on a big drive (config/index_folder.txt, or the
            # usual folder on E:), not on the system disk
            try:
                cfg = (self.base / "config" / "index_folder.txt").read_text().strip()
            except OSError:
                cfg = ""
            for cand in (cfg, "/mnt/e/Document aletheia/astrometry-index"):
                if cand and Path(cand).is_dir():
                    return Path(cand), None
            return self.base / "index", None

        def _services(self):
            import importlib.util
            import aletheia_library as lib
            try:
                key = bool(self._api_key())
            except Exception:
                key = False
            engine = importlib.util.find_spec("astrometry") is not None
            # the third light means "your files are kept": on the server they always are
            html = app.services_html(self.base, key, engine, True, lib.has("known") and lib.has("simbad_pn"))
            try:   # Session 31b: ASTAP, the offline solver that needs no position
                import aletheia_astap as astp
                ok = astp.available()
            except Exception:
                ok = False
            astap_dot = (f"<span><span style='color:{'#8CC084' if ok else '#5A6066'}'>●</span> ASTAP</span>")
            try:   # Session 31c: which catalogue site is in use
                import aletheia_mirrors as mr
                col, lab = mr.light()
                cds_dot = f"<span title='{mr.summary()}'><span style='color:{col}'>●</span> {lab}</span>"
            except Exception:
                cds_dot = ""
            try:   # Session 32: Gaia from the PixInsight files on this computer
                import aletheia_xpsd as xp
                cat = xp.catalogues()
                tip = (cat.describe() if cat.has_gaia else
                       "No PixInsight Gaia files found (put their folder in config/xpsd_folders.txt)")
                colour = "#8CC084" if cat.has_gaia else "#5A6066"
                gaia_dot = f"<span title='{tip}'><span style='color:{colour}'>●</span> GAIA</span>"
            except Exception:
                gaia_dot = ""
            return html.replace("DRIVE", "STORAGE").replace("</div>", astap_dot + cds_dot + gaia_dot + "</div>", 1)
    return ServerApp


def _bridge_class():
    import anywidget
    import traitlets

    class Bridge(anywidget.AnyWidget):
        """Browser -> Python calls: window.aletheiaBridge(name, args) returns a promise with the answer."""
        _esm = """
        function render({ model, el }) {
          let next = 0;
          const waiting = new Map();
          model.on("msg:custom", (m) => {
            const w = waiting.get(m.id);
            if (!w) return;
            waiting.delete(m.id);
            if (m.ok) w.res(m.result); else w.rej(new Error(m.error));
          });
          window.aletheiaBridge = (name, args) => new Promise((res, rej) => {
            const id = ++next;
            waiting.set(id, { res, rej });
            model.send({ id, name, args });
          });
          el.style.display = "none";
        }
        export default { render };
        """
        ready = traitlets.Bool(True).tag(sync=True)

        def __init__(self, handlers, **kw):
            super().__init__(**kw)
            self.handlers = handlers
            self.on_msg(self._on_msg)

        def _on_msg(self, _widget, content, _buffers):
            mid = content.get("id")
            try:
                fn = self.handlers[content.get("name")]
                out = fn(*(content.get("args") or []))
                out = out if isinstance(out, (str, int, float, bool, type(None))) else str(out)
                self.send({"id": mid, "ok": True, "result": out})
            except Exception as exc:
                self.send({"id": mid, "ok": False, "error": f"{type(exc).__name__}: {' '.join(str(exc).split())[:200]}"})
    return Bridge


def save_data_file(base, name, content):
    """One uploaded data file into its place (written through a temporary name). Returns the path."""
    name = Path(str(name)).name
    if name.lower().startswith("hash") and name.lower().endswith(".csv"):   # any HASH export becomes hash_pn.csv
        name = "hash_pn.csv"
    if name not in DATA_FILES:
        raise ValueError(f"{name} is not one of: {', '.join(DATA_FILES)}")
    dest = Path(base) / DATA_FILES[name] / name
    data = bytes(content)
    if name.endswith(".csv"):
        rows = list(csv.DictReader(data.decode("utf-8-sig").splitlines()))
        if not rows:
            raise ValueError(f"{name} has no rows")
    else:
        json.loads(data.decode("utf-8"))
    if dest.exists():
        shutil.copy2(dest, dest.with_name(dest.stem + "_previous" + dest.suffix))
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def data_panel(base, ui=None):
    """'Your data files': upload once, kept on the server."""
    import ipywidgets as W
    up = W.FileUpload(accept=".csv,.json", multiple=True, description="Choose files")
    note = W.HTML()

    def have():
        rows = []
        for name, sub in DATA_FILES.items():
            p = Path(base) / sub / name
            if p.exists():
                rows.append(f"{name} ({dt.datetime.fromtimestamp(p.stat().st_mtime):%d %b %Y})")
        return ("On the server: " + ", ".join(rows)) if rows else "No data files uploaded yet."

    def on_up(change):
        msgs = []
        files = change["new"]
        items = files if isinstance(files, (list, tuple)) else [dict(name=k, **v) for k, v in files.items()]
        for f in items:
            try:
                p = save_data_file(base, f["name"], f["content"])
                msgs.append(f"saved {p.name}")
            except Exception as exc:
                msgs.append(f"<span style='color:#E5484D'>{f.get('name')}: {' '.join(str(exc).split())[:120]}</span>")
        if ui is not None and any(m.startswith("saved own_catalogue") for m in msgs):
            ui.own = load_csv(Path(base) / "data" / "own_catalogue.csv")
        note.value = "&nbsp;" + ", ".join(msgs) + ". Reload the page to use them everywhere.<br>&nbsp;" + have()
    up.observe(on_up, names="value")
    note.value = "&nbsp;" + have()
    head = W.HTML("<div class='al-sec' style='margin-top:18px'>Your data files</div><div class='al-help'>Upload "
                  "once, kept on the server: " + ", ".join(DATA_FILES) + ". Images go in the drop box above.</div>")
    box = W.VBox([head, W.HBox([up]), note])
    box.add_class("al-panel")
    return box


def start(base=BASE, show=True, **app_kwargs):
    """The web page's only cell. Returns the screen object (for testing)."""
    t0 = time.time()
    base = ensure_base(base)
    import aletheia_health as hl
    import aletheia_library as lib
    import aletheia_scorecard as sc
    hl.set_base(base)
    try:   # Session 31c: SIMBAD / VizieR mirrors when Strasbourg is down (checked in the background)
        import aletheia_mirrors as mr
        mr.install(base)
    except Exception as exc:
        hl.log_problem("server: mirrors", exc)
    try:
        lib.use(base / "library" / lib.DB_NAME)
    except Exception as exc:
        hl.log_problem("server: sky library", exc)
    own = load_csv(base / "data" / "own_catalogue.csv")
    if "registry" not in app_kwargs:
        app_kwargs["registry"] = registry(base)
    ui = _app_class()(base, own, **app_kwargs)
    ui.web = True
    try:
        sc.load_benchmark(base)
    except Exception:
        pass
    ui.mine_refresh.layout.display = "none"           # files arrive through the drop zone
    ui.upload_where = "Aletheia/uploads on your server (kept until you delete it)"
    try:
        ui.mine.children[0].value = ui.mine.children[0].value.replace(
            "saved in My Drive &gt; Aletheia &gt; uploads), or put it in that folder and press Refresh list",
            "kept on your server in Aletheia/uploads)")
    except Exception:
        pass
    bridge = _bridge_class()(ui.callbacks)
    ui.bridge = bridge
    panel = data_panel(base, ui)
    try:   # Session 33: the workspace screen (the old layout stays as the fallback)
        import aletheia_workspace as ws
        ws.apply(ui, base, extra_panels=[panel])
        ui.ui.children = tuple(ui.ui.children) + (bridge,)
    except Exception as exc:
        hl.log_problem("server: workspace", exc)
        ui.ui.children = tuple(ui.ui.children) + (panel, bridge)
    if show:
        from IPython.display import HTML, display
        display(HTML("<style>body, .jp-Notebook, #rendered_cells, .voila-container { background:#1A1B1D !important; }"
                     ".jp-OutputArea-output { background:transparent !important; }"
                     "body { margin:0 !important; overflow:hidden; } .voila-container, #rendered_cells, .jp-Cell, "
                     ".jp-OutputArea, .jp-OutputArea-child, .jp-OutputArea-output { padding:0 !important; margin:0 !important; "
                     "max-width:none !important; } .jp-OutputPrompt { display:none !important; }</style>"))
        display(ui.ui)
    try:
        (base / "results" / "page_opens.log").open("a").write(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} "
                                                             f"page ready in {time.time() - t0:.1f} s\n")
    except Exception:
        pass
    return ui


# ------------------------------------------------------------------------------------------- maintenance
def maintain(base=BASE, library=True, library_minutes=60, progress=print):
    """The slow jobs, run on the server by itself (after installing and every Sunday night):
    1. the planetarynebulae.net copy (only when missing or incomplete), 2. the sky library (only the
    missing steps), 3. the health check. Writes results/maintenance_<date>.md."""
    import aletheia_health as hl
    base = ensure_base(base)
    hl.set_base(base)
    lines = [f"# Aletheia server maintenance ({dt.datetime.now():%Y-%m-%d %H:%M})", ""]

    def say(t):
        progress(t)
        lines.append(t)
    try:   # Session 31c: use a mirror for the downloads below if Strasbourg is down
        import aletheia_mirrors as mr
        mr.install(base, wait=True)
        say(f"Catalogue sites: {mr.summary()}")
        say("")
    except Exception as exc:
        say(f"Catalogue sites could not be checked ({type(exc).__name__})")
    say("## 1. planetarynebulae.net copy")
    try:
        import aletheia_crossmatch as xm
        import aletheia_pnnet as pp
        out = base / "data" / "planetarynebulae_net.csv"
        old = load_csv(out)
        if len(old) >= 1000 and not hl.garbled(old):
            say(f"- copy is complete ({len(old)} objects): not read again")
        else:
            say("- reading the site (about 5 minutes, one page every 1.5 s)")
            rows, notes = pp.fetch_all(delay=1.5, progress=progress)
            for n in notes:
                say(f"- {n}")
            if rows and len(rows) >= len(old):
                if out.exists():
                    out.replace(out.with_name("planetarynebulae_net_previous.csv"))
                pp.save_csv(rows, out)
                say(f"- saved {len(rows)} objects (was {len(old)}); loaded: {xm.load_extra(out)}")
            else:
                say(f"- kept the existing copy ({len(old)} objects; new reading had {len(rows)})")
    except Exception as exc:
        hl.log_problem("server maintenance: list copy", exc)
        say(f"- failed: {type(exc).__name__}: {' '.join(str(exc).split())[:160]}")
    if library:
        say("")
        say("## 2. Sky library")
        try:
            import aletheia_library as lib
            report = lib.build((base / "library", None), progress, limit_s=60 * library_minutes)
            bad = [f"{s}: {r}" for s, r in report if not isinstance(r, int)]
            say(f"- {lib.summary()}; added {sum(r for _, r in report if isinstance(r, int)):,} entries"
                + (f"; {len(bad)} step(s) to try again next time" if bad else ""))
        except Exception as exc:
            hl.log_problem("server maintenance: sky library", exc)
            say(f"- failed: {type(exc).__name__}: {' '.join(str(exc).split())[:160]}")
    say("")
    say("## 3. Health check")
    try:
        own = load_csv(base / "data" / "own_catalogue.csv")
        mods = sorted(m for m in sys.modules if m.startswith("aletheia_"))
        results, summary = hl.run_all(base, own, on_drive=True, modules=mods, progress=progress)
        for line in hl.report_lines(results, summary):
            say(line)
        hl.save(base, results, summary)
    except Exception as exc:
        hl.log_problem("server maintenance: health check", exc)
        say(f"- failed: {type(exc).__name__}: {' '.join(str(exc).split())[:160]}")
    out = base / "results" / f"maintenance_{dt.date.today():%Y%m%d}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        registry(base)
    except Exception:
        pass
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Aletheia server jobs")
    ap.add_argument("job", choices=["maintain", "check"])
    ap.add_argument("--no-library", action="store_true")
    a = ap.parse_args()
    if a.job == "maintain":
        print(maintain(library=not a.no_library))
    else:   # quick check that the page can be built (used by the installer)
        ui = start(show=False)
        print("OK: the Aletheia screen builds;", type(ui).__name__)
