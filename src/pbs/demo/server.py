"""Small loopback-only HTTP host; no web framework or online assets."""

import argparse
import json
import logging
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from pbs.demo.model import fixture_summary, forecast_scenes, model_card, open_loop_forecasts
from pbs.demo.portal import RUNS
from pbs.demo.portal_catalog import EXPERIMENTS
from pbs.demo.service import get_config, simulate

STATIC = Path(__file__).with_name("static")
SHOWCASE_DATA = Path(__file__).with_name("showcase_data.json")
ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
    "/presentation": ("presentation.html", "text/html"),
    "/presentation/": ("presentation.html", "text/html"),
    "/presentation.css": ("presentation.css", "text/css"),
    "/presentation.js": ("presentation.js", "text/javascript"),
    "/presentation-events.js": ("presentation-events.js", "text/javascript"),
    "/experiments": ("portal.html", "text/html"),
    "/showcase": ("portal.html", "text/html"),
    "/portal.css": ("portal.css", "text/css"),
    "/portal-i18n.js": ("portal-i18n.js", "text/javascript"),
    "/portal.js": ("portal.js", "text/javascript"),
    "/portal-charts.js": ("portal-charts.js", "text/javascript"),
    "/portal-results.js": ("portal-results.js", "text/javascript"),
    "/portal-live-grid.js": ("portal-live-grid.js", "text/javascript"),
    "/portal-lane-card.js": ("portal-lane-card.js", "text/javascript"),
    "/portal-playback.js": ("portal-playback.js", "text/javascript"),
    "/portal-road.js": ("portal-road.js", "text/javascript"),
    "/portal-model.js": ("portal-model.js", "text/javascript"),
    "/portal-showcase.js": ("portal-showcase.js", "text/javascript"),
}


class DemoHandler(BaseHTTPRequestHandler):
    def send_data(self, code, body, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def json_response(self, code, value):
        self.send_data(code, json.dumps(value, allow_nan=False).encode(), "application/json")

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/config":
            self.json_response(200, get_config())
        elif path == "/api/showcase-data":
            if SHOWCASE_DATA.is_file():
                self.send_data(200, SHOWCASE_DATA.read_bytes(), "application/json")
            else:
                self.json_response(404, {"error": "Run examples/build_showcase_data.py first."})
        elif path == "/api/model":
            self.json_response(
                200, {**model_card(), "scenes": forecast_scenes(), "fixtures": fixture_summary()}
            )
        elif path == "/api/portal":
            self.json_response(200, [experiment.public() for experiment in EXPERIMENTS.values()])
        elif path.startswith("/api/portal/"):
            self.portal_response(path)
        elif path in ASSETS:
            filename, mime = ASSETS[path]
            self.send_data(200, (STATIC / filename).read_bytes(), mime)
        else:
            self.json_response(404, {"error": "Not found."})

    def portal_response(self, path, *, start=False):
        experiment_id, _, asset = path.removeprefix("/api/portal/").partition("/")
        experiment = EXPERIMENTS.get(experiment_id)
        if experiment is None or (start and asset):
            self.json_response(404, {"error": "Experiment not found."})
        elif asset == "snapshot":
            self.json_response(200, RUNS.status(experiment, snapshot=True))
        elif not asset:
            result = RUNS.start(experiment) if start else RUNS.status(experiment)
            self.json_response(202 if start else 200, result)
        else:
            snapshot = asset.startswith("snapshot/")
            asset = asset.removeprefix("snapshot/")
            artifact = (
                RUNS.artifact(experiment, unquote(asset.removeprefix("files/")), snapshot=snapshot)
                if asset.startswith("files/")
                else None
            )
            if artifact is None:
                self.json_response(404, {"error": "Artifact not found."})
            else:
                data, mime = artifact
                self.send_data(200, data, mime)

    def do_POST(self):
        if self.path.startswith("/api/portal/"):
            origin = self.headers.get("Origin")
            same_origin = not origin or origin == f"http://{self.headers.get('Host')}"
            if not same_origin or self.headers.get("X-PBS-Portal") != "1":
                self.json_response(403, {"error": "Use the local experiment portal."})
            else:
                self.portal_response(self.path, start=True)
            return
        handlers = {"/api/simulate": simulate, "/api/forecast": forecast}
        if self.path not in handlers:
            self.json_response(404, {"error": "Not found."})
            return
        # No cross-origin requests that could consume local simulation resources.
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{self.headers.get('Host')}":
            self.json_response(403, {"error": "Use the local demo page to run a simulation."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                raise ValueError("Send a JSON parameter object of at most 4096 bytes.")
            config = json.loads(self.rfile.read(length))
            result = handlers[self.path](config)
        except (ValueError, TypeError, UnicodeError) as exc:
            self.json_response(400, {"error": str(exc)})
            return
        except Exception:
            logging.exception("Demo simulation failed")
            self.json_response(500, {"error": "Simulation failed. Check the terminal and retry."})
            return
        self.json_response(200, result)


def forecast(config):
    """Open-loop forecasts for one presentation scene: {"scene_id": key from /api/model}."""
    if not isinstance(config, dict) or set(config) - {"scene_id"}:
        raise ValueError("Send {\"scene_id\": ...} only.")
    scene_id = config.get("scene_id", "synthetic")
    if scene_id not in forecast_scenes():
        raise ValueError(f"Unknown scene_id: {scene_id}")
    return open_loop_forecasts(scene_id)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local 2.5D cut-in comparison demo")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--portal", action="store_true", help="open the experiment catalog")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("Port must be between 0 and 65535 (0 selects a free port).")
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), DemoHandler)
    except OSError as exc:
        parser.exit(1, f"Cannot start demo: {exc}. Try --port {args.port + 1}.\n")
    url = f"http://127.0.0.1:{server.server_port}"
    entry = f"{url}/experiments" if args.portal else url
    print(f"Cut-in demo: {entry}\nPress Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(entry,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        RUNS.close()
