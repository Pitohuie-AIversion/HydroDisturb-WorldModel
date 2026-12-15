"""Serve a read-only, grouped view of TensorBoard event logs."""

import argparse
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOGDIR = PROJECT_ROOT / "artifacts/dc-re350k-stage12/tensorboard_combined"
ASSETS = Path(__file__).with_name("tensorboard_panels")
FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/panels.css": ("panels.css", "text/css; charset=utf-8"),
    "/panels.js": ("panels.js", "text/javascript; charset=utf-8"),
    "/catalog.js": ("catalog.js", "text/javascript; charset=utf-8"),
    "/charts.js": ("charts.js", "text/javascript; charset=utf-8"),
}
TENSORBOARD_ROUTES = {
    "/data/runs",
    "/data/plugin/scalars/tags",
    "/data/plugin/scalars/scalars",
    "/data/plugin/images/tags",
    "/data/plugin/images/images",
    "/data/plugin/images/individualImage",
}


class PanelsHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, tensorboard_port, show_source):
        self.tensorboard_port = tensorboard_port
        self.show_source = show_source
        super().__init__(*args)

    def do_GET(self):
        target = urlsplit(self.path)
        if target.path in FILES:
            filename, content_type = FILES[target.path]
            self.respond((ASSETS / filename).read_bytes(), content_type)
            return
        if target.path == "/api/source":
            port = str(self.tensorboard_port) if self.show_source else ""
            self.respond(port.encode(), "text/plain")
            return
        route = target.path.removeprefix("/api")
        if not target.path.startswith("/api/") or route not in TENSORBOARD_ROUTES:
            self.send_error(404)
            return
        url = f"http://127.0.0.1:{self.tensorboard_port}{route}"
        if target.query:
            url += "?" + target.query
        try:
            with build_opener(ProxyHandler({})).open(url, timeout=10) as response:
                self.respond(response.read(), response.headers.get("Content-Type", "application/octet-stream"))
        except HTTPError as error:
            self.send_error(error.code, "TensorBoard request failed")
        except (URLError, TimeoutError):
            self.send_error(502, f"TensorBoard is unavailable on port {self.tensorboard_port}")

    def respond(self, data, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # The browser canceled a request for the previous panel.

    def log_message(self, _format, *_args):
        pass


def launch_tensorboard(logdir):
    from tensorboard import program

    board = program.TensorBoard()
    board.configure(["tensorboard", "--logdir", str(logdir), "--host", "127.0.0.1", "--port", "0"])
    return urlsplit(board.launch()).port


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=16008, help="Panel port (default: 16008)")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--logdir", type=Path, default=DEFAULT_LOGDIR, help=f"Event log directory (default: {DEFAULT_LOGDIR})")
    backend.add_argument("--tensorboard-port", type=int, help="Use an already running local TensorBoard")
    args = parser.parse_args()
    use_existing = args.tensorboard_port is not None
    if not 0 < args.port < 65536:
        parser.error("--port must be between 1 and 65535.")
    if use_existing and (not 0 < args.tensorboard_port < 65536 or args.tensorboard_port == args.port):
        parser.error("--tensorboard-port must be between 1 and 65535 and differ from --port.")

    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), PanelsHandler) as server:
            if use_existing:
                tensorboard_port = args.tensorboard_port
                source = f"TensorBoard :{tensorboard_port}"
            else:
                logdir = args.logdir.expanduser().resolve()
                if not logdir.is_dir():
                    parser.error(f"Event log directory does not exist: {logdir}")
                tensorboard_port = launch_tensorboard(logdir)
                source = f"events in {logdir}"
            server.RequestHandlerClass = partial(
                PanelsHandler, tensorboard_port=tensorboard_port, show_source=use_existing,
            )
            print(f"Training panels: http://localhost:{args.port} ({source})", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except ModuleNotFoundError as error:
        if error.name != "tensorboard":
            raise
        parser.error("TensorBoard is required. Run with the project .venv or install the [tensorboard] extra.")
    except OSError as error:
        parser.exit(1, f"Could not serve the panels on 127.0.0.1:{args.port}: {error}\n")


if __name__ == "__main__":
    main()
