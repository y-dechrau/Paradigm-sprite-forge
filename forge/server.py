"""The app: a small local web server plus the window that shows it.

Only this PC can reach it (it listens on 127.0.0.1). The window is a
Microsoft Edge "app" window when available, otherwise the default browser.
"""
from __future__ import annotations

import base64
import io
import json
import mimetypes
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

from . import __version__, anim, engine, paths
from .studio import KINDS, PAINTED_STYLES, STYLES, Jobs, Studio

WEB = Path(__file__).resolve().parent.parent / "web"
PORT = int(os.environ.get("PSF_PORT", "47615"))
APP_ID = "paradigm-sprite-forge"


def _decode_image(data_url: str | None) -> Image.Image | None:
    if not data_url:
        return None
    b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGBA")


class App:
    def __init__(self):
        self.studio = Studio()
        self.jobs = Jobs()
        self.downloader = engine.Downloader()
        self.last_ping = time.time()
        self.pinged = False

    def maybe_switch_engine(self):
        """Once the AI is downloaded, start using it without a restart."""
        if self.studio.engine.name == "demo" and os.environ.get("PSF_DEMO") != "1" and engine.models_present():
            new = engine.make_engine()
            if new.name == "ai":
                self.studio.engine = new

    def status(self) -> dict:
        self.maybe_switch_engine()
        return {
            "app": APP_ID,
            "version": __version__,
            "engine": self.studio.engine.name,
            "gpu": engine.gpu_info(),
            "models": self.downloader.progress(),
            "settings": self.studio.settings,
            "library": paths.to_display_path(self.studio.lib.root),
            "styles": {k: v[0] for k, v in STYLES.items()},
            "painted_styles": sorted(PAINTED_STYLES),
            "kinds": {k: {"label": v["label"], "size": v["size"], "colors": v["colors"]} for k, v in KINDS.items()},
            "presets": {k: {"label": p.label, "frames": p.frames, "fps": p.fps, "ai": p.uses_ai}
                        for k, p in anim.PRESETS.items()},
        }


class Handler(BaseHTTPRequestHandler):
    app: App = None  # set in serve()
    server_version = "SpriteForge"

    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    # -- helpers -------------------------------------------------------
    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _error(self, msg: str, code=400):
        self._json({"error": msg}, code)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

    def _download(self, data: bytes, filename: str, ctype: str):
        self._send(200, data, ctype, {"Content-Disposition": f'attachment; filename="{filename}"'})

    def _local_only(self) -> bool:
        # refuse requests made from other web pages (only our own window may call us)
        origin = self.headers.get("Origin")
        host = self.headers.get("Host", "")
        ok_hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        if host not in ok_hosts:
            return False
        if origin and urllib.parse.urlparse(origin).netloc not in ok_hosts:
            return False
        return True

    # -- GET -----------------------------------------------------------
    def do_GET(self):
        if not self._local_only():
            return self._error("forbidden", 403)
        app = self.app
        url = urllib.parse.urlparse(self.path)
        parts = [urllib.parse.unquote(p) for p in url.path.strip("/").split("/") if p]
        qs = urllib.parse.parse_qs(url.query)
        try:
            if not parts:
                return self._static("index.html")
            if parts[0] == "static":
                return self._static("/".join(parts[1:]))
            if parts[0] == "lib" and len(parts) >= 3:
                p = app.studio.lib.folder(parts[1]) / "/".join(parts[2:])
                if app.studio.lib.root.resolve() not in p.resolve().parents or not p.is_file():
                    return self._error("not found", 404)
                return self._send(200, p.read_bytes(), mimetypes.guess_type(str(p))[0] or "application/octet-stream")
            if parts[0] != "api":
                return self._error("not found", 404)
            what = parts[1] if len(parts) > 1 else ""
            if what == "status":
                return self._json(app.status())
            if what == "ping":
                app.last_ping, app.pinged = time.time(), True
                return self._json({"ok": True})
            if what == "jobs" and len(parts) == 3:
                return self._json(app.jobs.get(parts[2]))
            if what == "library":
                return self._json(app.studio.lib.list())
            if what == "asset" and len(parts) == 3:
                return self._json(app.studio.lib.load(parts[2]))
            if what == "pose" and len(parts) == 3:  # pose guide previews
                frames = anim.pose_frames(parts[2], anim.PRESETS[parts[2]].frames)
                strip = Image.new("RGB", (256 * len(frames), 256))
                for i, pts in enumerate(frames):
                    strip.paste(anim.draw_pose(pts).resize((256, 256)), (i * 256, 0))
                buf = io.BytesIO()
                strip.save(buf, "PNG")
                return self._send(200, buf.getvalue(), "image/png")
            if what == "export" and len(parts) == 4:
                aid, fmt = parts[2], parts[3]
                a = app.studio.lib.load(aid)
                base = "".join(c if c.isalnum() else "_" for c in a["name"])[:40] or "sprite"
                if fmt == "unitypackage":
                    return self._download(app.studio.export_unitypackage(aid), f"{base}.unitypackage",
                                          "application/octet-stream")
                if fmt == "sheet.png":
                    png, _ = app.studio.export_sheet(aid)
                    return self._download(png, f"{base}_sheet.png", "image/png")
                if fmt == "sheet.json":
                    _, js = app.studio.export_sheet(aid)
                    return self._download(js.encode(), f"{base}_sheet.json", "application/json")
                if fmt == "gif":
                    anim_name = (qs.get("anim") or [None])[0]
                    return self._download(app.studio.export_gif(aid, anim_name),
                                          f"{base}_{anim_name or 'sprite'}.gif", "image/gif")
                if fmt == "png":
                    p = app.studio.lib.folder(aid) / "sprite.png"
                    return self._download(p.read_bytes(), f"{base}.png", "image/png")
            return self._error("not found", 404)
        except FileNotFoundError:
            return self._error("That item no longer exists.", 404)
        except Exception as e:
            return self._error(f"{type(e).__name__}: {e}", 500)

    def _static(self, rel: str):
        p = (WEB / rel).resolve()
        if WEB.resolve() not in p.parents and p != WEB.resolve() or not p.is_file():
            return self._error("not found", 404)
        ctype = mimetypes.guess_type(str(p))[0] or "application/octet-stream"
        if p.suffix == ".js":
            ctype = "text/javascript"
        self._send(200, p.read_bytes(), ctype + ("; charset=utf-8" if ctype.startswith("text") else ""))

    # -- POST ----------------------------------------------------------
    def do_POST(self):
        if not self._local_only():
            return self._error("forbidden", 403)
        app = self.app
        st = app.studio
        parts = [p for p in urllib.parse.urlparse(self.path).path.strip("/").split("/") if p]
        try:
            b = self._body()
            what = parts[1] if len(parts) > 1 and parts[0] == "api" else ""
            if what == "create":
                ref = _decode_image(b.get("reference"))
                jid = app.jobs.submit("create", st.create, b["kind"], b.get("desc", ""), b.get("style", "pixel"),
                                      size=b.get("size"), colors=b.get("colors"), count=int(b.get("count", 1)),
                                      seed=b.get("seed") or None, reference=ref, outline=b.get("outline"))
                return self._json({"job": jid})
            if what == "remix":
                jid = app.jobs.submit("remix", st.remix, b["id"], b.get("change", ""),
                                      strength=float(b.get("strength", 0.5)))
                return self._json({"job": jid})
            if what == "animate":
                jid = app.jobs.submit("animate", st.animate, b["id"], b["preset"], frames=b.get("frames"),
                                      use_ai=bool(b.get("use_ai", False)), likeness=float(b.get("likeness", 0.6)),
                                      strength=float(b.get("strength", 0.45)))
                return self._json({"job": jid})
            if what == "tileset":
                jid = app.jobs.submit("tileset", st.tileset, b.get("base", ""), b.get("top", ""),
                                      b.get("style", "pixel"), size=int(b.get("size", 32)),
                                      colors=int(b.get("colors", 10)), roughness=float(b.get("roughness", 0.35)),
                                      seed=b.get("seed") or None)
                return self._json({"job": jid})
            if what == "asset" and len(parts) == 4:
                aid, action = parts[2], parts[3]
                if action == "delete":
                    st.lib.delete(aid)
                    return self._json({"ok": True})
                if action == "rename":
                    a = st.lib.load(aid)
                    a["name"] = (b.get("name") or a["name"]).strip()[:60]
                    st.lib.save(a)
                    return self._json(a)
                if action == "side_views":
                    jid = app.jobs.submit("side_views", st.side_views, aid, sheets=int(b.get("sheets", 3)))
                    return self._json({"job": jid})
                if action == "adopt_view":
                    return self._json({"id": st.adopt_view(aid, int(b["index"]), bool(b.get("flip")))})
                if action == "add_left":
                    return self._json(st.add_left_versions(aid))
                if action == "delete_animation":
                    st.delete_animation(aid, b["preset"])
                    return self._json(st.lib.load(aid))
                if action == "frame":
                    img = _decode_image(b["png"])
                    if b.get("preset"):
                        st.set_frame(aid, b["preset"], int(b["index"]), img)
                    else:
                        st.lib.put_image(aid, "sprite.png", img)
                    return self._json({"ok": True})
                if action == "send_to_unity":
                    written = st.send_to_unity(aid, b.get("project"))
                    return self._json({"ok": True, "written": written})
                if action == "open_folder":
                    _open_folder(st.lib.folder(aid))
                    return self._json({"ok": True})
            if what == "import":
                if b.get("files"):
                    jid = app.jobs.submit("import", st.import_uploads, b["files"])
                else:
                    jid = app.jobs.submit("import", st.import_path, b["path"])
                return self._json({"job": jid})
            if what == "jobs" and len(parts) == 4 and parts[3] == "cancel":
                app.jobs.cancel(parts[2])
                return self._json({"ok": True})
            if what == "settings":
                st.save_settings(b)
                return self._json(st.settings)
            if what == "setup" and len(parts) == 3 and parts[2] == "download":
                app.downloader.start()
                return self._json(app.downloader.progress())
            if what == "open_library":
                _open_folder(st.lib.root)
                return self._json({"ok": True})
            if what == "quit":
                self._json({"ok": True})
                threading.Thread(target=lambda: (time.sleep(0.3), os._exit(0)), daemon=True).start()
                return
            return self._error("not found", 404)
        except (KeyError, ValueError, FileNotFoundError) as e:
            return self._error(str(e) if not isinstance(e, KeyError) else f"missing {e}")
        except Exception as e:
            return self._error(f"{type(e).__name__}: {e}", 500)


def _open_folder(p: Path):
    if paths.is_wsl():
        subprocess.Popen(["explorer.exe", paths.to_display_path(p)])
    elif os.name == "nt":
        os.startfile(str(p))  # noqa: S606 - opens Explorer on the user's own folder
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(p)])
    else:
        subprocess.Popen(["xdg-open", str(p)])


def _already_running(port: int) -> bool:
    try:
        import urllib.request
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=2) as r:
            return json.loads(r.read()).get("app") == APP_ID
    except Exception:
        return False


def open_window(url: str):
    """Show the app in its own window (Edge app mode), or the default browser."""
    if os.name == "nt":
        candidates = [
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft/Edge/Application/msedge.exe",
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Microsoft/Edge/Application/msedge.exe",
        ]
        for c in candidates:
            if c.exists():
                profile = paths.app_data() / "window"
                subprocess.Popen([str(c), f"--app={url}", f"--user-data-dir={profile}",
                                  "--window-size=1400,900", "--no-first-run"])
                return
    if paths.is_wsl():
        # open Windows' Edge from Linux; Windows forwards localhost to WSL
        for c in ("/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
                  "/mnt/c/Program Files/Microsoft/Edge/Application/msedge.exe"):
            if Path(c).exists():
                subprocess.Popen([c, f"--app={url}", "--window-size=1400,900"], stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
        subprocess.Popen(["cmd.exe", "/c", "start", "", url], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return
    webbrowser.open(url)


def serve(open_ui: bool = True, port: int = PORT):
    if _already_running(port):
        if open_ui:
            open_window(f"http://127.0.0.1:{port}/")
        return
    app = App()
    Handler.app = app
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"Paradigm Sprite Forge {__version__} is running at {url}")
    print("Engine:", app.studio.engine.name, "| Library:", app.studio.lib.root)
    if open_ui:
        threading.Timer(0.5, open_window, args=(url,)).start()

        def watchdog():
            # close when the window has been shut for a while (and nothing is being made)
            while True:
                time.sleep(10)
                busy = any(j["status"] in ("waiting", "running") for j in app.jobs.jobs.values())
                dl = app.downloader.thread and app.downloader.thread.is_alive()
                if app.pinged and not busy and not dl and time.time() - app.last_ping > 240:
                    os._exit(0)
                # give the AI's memory back when nothing has been made for 10 minutes
                done = [j.get("finished", 0) for j in app.jobs.jobs.values()]
                eng = app.studio.engine
                if (not busy and done and time.time() - max(done) > 600
                        and getattr(eng, "pipe", None) is not None and hasattr(eng, "unload")):
                    eng.unload()
        threading.Thread(target=watchdog, daemon=True).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


def main():
    # When started from the desktop icon there is no console window, so keep
    # a log file instead (useful if something ever goes wrong).
    if sys.stdout is None or sys.stderr is None:
        log = open(paths.app_data() / "log.txt", "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = log
    serve(open_ui="--no-window" not in sys.argv)


if __name__ == "__main__":
    main()
