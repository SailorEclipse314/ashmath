"""The link between a plot and its page: a small web server that only your own computer
can reach, and only with the secret key in the page's address."""

import json
import os
import secrets
import struct
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ..core.state import LIBRARY
from .axes import AXIS_FUNCTIONS
from .layers import _Bytes, COLOR_MAPS

__all__ = []

_PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "page")
_FILES = {"": ("index.html", "text/html"), "style.css": ("style.css", "text/css")}
_FILES.update((name, (name, "text/javascript"))
              for name in ("main.js", "flat.js", "space.js", "heat.js", "domain.js", "ticks.js", "colors.js"))
_RULES = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
          "img-src 'self' data: blob:; base-uri 'none'; form-action 'none'")
_MOST = 1 << 20            # bytes that the page may send at once


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def log_message(self, *args):
        pass

    def _allowed(self):
        """The part of the address after the key, or None. Other web pages can't guess the key,
        and the check of the host stops tricks with names that lead to this computer."""
        host = self.headers.get("Host", "").rsplit(":", 1)[0]
        start = f"/{self.server.key}/"
        if host in ("127.0.0.1", "localhost") and self.path.startswith(start):
            return self.path[len(start):]
        self._send(404, "text/plain", b"not found")
        return None

    def _send(self, code, kind, data):
        self.send_response(code)
        self.send_header("Content-Type", kind if "octet" in kind else kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", _RULES)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if code >= 400:
            self.close_connection = True      # something may be left unread
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self._allowed()
        if path is None:
            return
        if path == "events":
            self._events()
        elif path in _FILES:
            name, kind = _FILES[path]
            with open(os.path.join(_PAGE, name), "rb") as file:
                self._send(200, kind, file.read())
        else:
            self._send(404, "text/plain", b"not found")

    def do_POST(self):
        path = self._allowed()
        if path is None:
            return
        server = self.server
        work = {"about": server.about, "points": server.points, "fit": server.fit, "scale": server.scale, "add": server.add,
                "shown": server.shown}.get(path)
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            length = -1
        if work is None or not 0 <= length <= _MOST:
            self._send(400, "text/plain", b"bad request")
            return
        try:
            kind, data = work(json.loads(self.rfile.read(length) or b"{}"))
        except Exception as problem:          # shown in the page
            self._send(500, "text/plain", f"{type(problem).__name__}: {problem}".encode())
            return
        self._send(200, kind, data)

    def _events(self):
        """Stays open as long as the page does, and says when the plot changes."""
        server = self.server
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        server.pages(1)
        try:
            while not server.done.is_set():
                self.wfile.write(f"data: {server.plot._version}\n\n".encode())
                self.wfile.flush()
                server.done.wait(0.3)
        except OSError:                       # the page was closed
            pass
        finally:
            server.pages(-1)


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, plot):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.plot, self.key = plot, secrets.token_urlsafe(24)
        self.lock, self.done = threading.Lock(), threading.Event()
        self.open_pages, self.last_closed = 0, None
        self.waiting = False
        self.news = None                      # how it went in the page
        threading.Thread(target=self.serve_forever, args=(0.1,), daemon=True).start()

    @property
    def address(self):
        return f"http://127.0.0.1:{self.server_address[1]}/{self.key}/"

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], OSError):     # a page that went away is fine
            super().handle_error(request, client_address)

    def pages(self, change):
        with self.lock:
            self.open_pages += change
            if change < 0:
                self.last_closed = time.monotonic()

    def open(self, browser):
        shown = browser and webbrowser.open(self.address)
        print(f"The plot is {'in your browser' if shown else 'ready'}: {self.address}", flush=True)

    def wait(self):
        """Until the page is closed. Loading it again takes a moment, so that doesn't count."""
        self.waiting = True
        try:
            while not self.done.wait(0.2):
                if self.open_pages == 0 and self.last_closed is not None \
                        and time.monotonic() - self.last_closed > 3:
                    break
        except KeyboardInterrupt:
            pass
        self.stop()

    def stop(self):
        self.done.set()
        self.shutdown()
        self.server_close()

    # ---- what the page asks for ----

    def _use(self, sliders):
        """Take over the values of the page's sliders."""
        for name, value in sliders.items():
            slider = self.plot.sliders.get(name)
            if slider is not None and isinstance(value, (int, float)):
                slider._value = float(value)      # not .value: the page already knows

    def _restyle(self, styles):
        """Take over the styles of the page that change which points it needs."""
        for k, style in styles.items():
            if 0 <= int(k) < len(self.plot.layers):
                layer = self.plot.layers[int(k)]
                layer._set({name: value for name, value in style.items()
                            if name in ("filled", "show", "scale", "density", "coloring", "surface", "lines") and name in layer._defaults})

    def about(self, asked):
        """Everything but the points."""
        with self.lock:
            plot = self.plot
            version = plot._version
            ranges, equal = plot._start()
            settings = dict(plot._settings)
            for d, axis in enumerate(plot._scales):
                label = "xyz"[d] + "_label"
                if axis and settings[label] == "xyz"[d]:
                    settings[label] = axis.name("xyz"[d])
            seen = [l for l in plot.layers if l._style["visible"]]
            names = [("Re", "Im") + ("t",) * (l.kind == "curve") if l.complex else l.axis_names for l in seen]
            if names and None not in names:
                for d, usual in enumerate("xyz"[:plot.dimensions]):
                    found = {n[d] for n in names if len(n) > d}
                    if len(found) == 1 and settings[usual + "_label"] == usual:
                        settings[usual + "_label"] = found.pop()
            round_ = settings["polar_grid"]
            if round_ is None:
                round_ = bool(seen) and all(l.system in ("polar", "log-polar") for l in seen)
            settings["polar_grid"] = round_ and plot.dimensions == 2 and not any(plot._scales)
            data = {"version": version, "dimensions": plot.dimensions, "ranges": ranges,
                    "equal": equal, "angle": plot._angle, "settings": settings,
                    "layers": [l.about() for l in plot.layers], "maps": COLOR_MAPS,
                    "scales": [a.about() if a else {"factor": 1, "f": None} for a in plot._scales],
                    "functions": AXIS_FUNCTIONS,
                    "sliders": [{"name": s.name, "value": s.value, "low": s.low, "high": s.high,
                                 "step": s.step, "loop": s.loop} for s in plot.sliders.values()]}
            return "application/json", json.dumps(data).encode()

    def points(self, view):
        """The points of the layers that are asked for: the length of a JSON text, that text,
        and then all the numbers."""
        with self.lock:
            self._use(view.get("sliders", {}))
            self._restyle(view.get("styles", {}))
            view["axes"] = self.plot._axes_now()
            out, layers = _Bytes(), []
            view["ranges"] = [(float(a), float(b)) for a, b in view["ranges"]]
            if len(view["ranges"]) != self.plot.dimensions or not all(a < b for a, b in view["ranges"]):
                raise ValueError("wrong ranges")
            for k in view["layers"]:
                if not 0 <= k < len(self.plot.layers):
                    continue                      # it was just removed
                layer = self.plot.layers[k]
                for f in [getattr(layer, "function", None)] + (getattr(layer, "pieces", None) or []):
                    if f is not None:
                        f.quick = self.waiting
                try:
                    layers.append(dict(layer.points(view, out), layer=k))
                except Exception as problem:
                    layers.append({"layer": k, "problem": f"{type(problem).__name__}: {problem}"})
        text = json.dumps(layers).encode()
        text += b" " * (-len(text) % 4)           # so that the numbers start at a multiple of 4
        return "application/octet-stream", b"".join([struct.pack("<I", len(text)), text] + out.pieces)

    def fit(self, asked):
        with self.lock:
            self._use(asked.get("sliders", {}))
            self._restyle(asked.get("styles", {}))
            ranges, equal = self.plot._fitted([(float(a), float(b)) for a, b in asked["ranges"]])
            return "application/json", json.dumps({"ranges": ranges, "equal": equal}).encode()

    def scale(self, asked):
        """Another scale for an axis, chosen in the page: its factor and maybe a function."""
        with self.lock:
            f = asked["f"]
            if f == "custom":                     # the one it has
                f = self.plot._scales[asked["axis"]].f
            elif f is not None:
                if f not in AXIS_FUNCTIONS:
                    raise ValueError("wrong function")
                f = LIBRARY[f]
            self.plot.scale(**{"xyz"[asked["axis"]]: (float(asked["factor"]), f)})
            return "application/json", b"{}"

    def add(self, asked):
        """A new solution of layer k, from a place in the page."""
        with self.lock:
            axes = self.plot._axes_now()
            place = [axes.number(d, float(v)) for d, v in enumerate(asked["place"])]
            self.plot.layers[asked["layer"]].add(*place)
            return "application/json", json.dumps(place).encode()

    def shown(self, news):
        """The page says how many layers it drew, or what went wrong."""
        self.news = news
        if news.get("problem"):
            print(f"The plot's page has a problem: {ascii(news['problem'])[1:-1]}", flush=True)
        return "application/json", b"{}"
