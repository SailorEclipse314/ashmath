"""The link between a plot and its page: a small web server that only your own computer
can reach, and only with the secret key in the page's address."""

import ast
import json
import os
import secrets
import struct
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ..core.float_functions import log10
from ..core.num import Num
from ..core.state import LIBRARY
from .axes import _DeepAxes, AXIS_FUNCTIONS
from .drawing import _Function
from .layers import _Bytes, COLOR_MAPS
from .movable import _MovablePoint

__all__ = []

_PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "page")
_FILES = {"": ("index.html", "text/html"), "style.css": ("style.css", "text/css")}
_FILES.update((name, (name, "text/javascript"))
              for name in ("main.js", "flat.js", "space.js", "heat.js", "tape.js", "domain.js", "fractal.js", "ticks.js", "colors.js", "decimal.js", "export.js", "values.js"))
_RULES = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
          "img-src 'self' data: blob:; base-uri 'none'; form-action 'none'")
_TOGETHER = "default-src 'none'; style-src 'self'; frame-src http://127.0.0.1:*; img-src data:; base-uri 'none'"
_MOST = 1 << 20            # bytes that the page may send at once


def _deep_points(layer, view, base, out):
    """The points of a layer in a view so small that it takes more digits than floats have."""
    functions = layer._deep_functions()
    if functions is None or not all(isinstance(f, _Function) for f in functions):
        return {"far": True}
    old, done = Num.precision, []
    small = min(b - a for a, b in view["ranges"])
    Num.precision = max(old, 25 + int(max(0, log10(max(1, *(abs(float(b)) for b in base))) - log10(small))))
    try:
        for f in functions:
            f.go_deep(base)
            done.append(f)
        return layer.points(view, out)
    except Exception as problem:
        return {"problem": f"{type(problem).__name__}: {problem}"}
    finally:
        for f in done:
            f.go_deep(None)
        Num.precision = old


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

    def _send(self, code, kind, data, rules=_RULES):
        self.send_response(code)
        self.send_header("Content-Type", kind if "octet" in kind else kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", rules)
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
        elif path == "beside":
            self._send(200, "text/html", self.server.together().encode(), _TOGETHER)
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
        answers = server.answers
        work = {"about": answers.about, "points": answers.points, "fit": answers.fit, "scale": answers.scale,
                "add": answers.add, "event": answers.event, "run": answers.run, "program": answers.program,
                "html": answers.html, "playing": answers.playing, "shown": server.shown}.get(path)
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            length = -1
        if work is None or not 0 <= length <= _MOST:
            self._send(400, "text/plain", b"bad request")
            return
        try:
            asked = json.loads(self.rfile.read(length) or b"{}")
            with self.server.answers.lock:
                if self.server.done.is_set():
                    raise RuntimeError("the plot is closed")
                kind, data = work(asked)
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
            last, said = None, 0.0
            while not server.done.is_set():
                now = server.plot._version, server.plot._shape
                if now != last or time.monotonic() - said > 0.3:
                    self.wfile.write(f"data: {now[0]} {now[1]}\n\n".encode())
                    self.wfile.flush()
                    last, said = now, time.monotonic()
                # A plot beside this one should follow its sliders at once.
                server.done.wait(0.3 if len(server.plot._group.plots) == 1 else 0.03)
        except OSError:                       # the page was closed
            pass
        finally:
            server.pages(-1)


class _Asked:
    """What the page asks for. Each of these gives (kind of data, bytes)."""

    def __init__(self, plot):
        self.plot, self.lock = plot, threading.Lock()
        self.wrong = ""                       # what the inputs of a simulation can't be
        self.waiting = False                  # does the user's program only wait for the page?
        self._names, self._own = {}, set()    # for code from the page

    def _use(self, sliders):
        """Take over the values of the page's sliders."""
        for name, value in sliders.items():
            slider = self.plot.sliders.get(name)
            if slider is not None and isinstance(value, (int, float)) and slider._value != value:
                slider._value = float(value)      # not .value: this page already knows
                for plot in self.plot._group.plots:
                    if plot is not self.plot:
                        plot._version += 1
        for plot in self.plot._group.plots:
            if plot._simulation is not None:
                self.wrong = plot._simulation._follow_page()

    def _restyle(self, styles):
        """Take over the styles of the page that change which points it needs."""
        for k, style in styles.items():
            if 0 <= int(k) < len(self.plot.layers):
                layer = self.plot.layers[int(k)]
                wanted = ("coloring", "trap", "max_steps", "cycle", "shift") if layer.kind == "fractal" else \
                    ("points",) if layer.kind == "copies" else \
                    ("full", "cells") if layer.kind == "tape" else \
                    ("filled", "show", "scale", "density", "coloring", "surface", "lines")
                layer._set({name: value for name, value in style.items()
                            if name in wanted and name in layer._defaults})

    def about(self, asked):
        """Everything but the points."""
        with self.lock:
            plot = self.plot
            version, shape = plot._version, plot._shape
            ranges, equal = plot._start()
            settings, plain = dict(plot._settings), [plot._settings[d + "_label"] for d in "xyz"]
            for d, axis in enumerate(plot._scales):
                label = "xyz"[d] + "_label"
                if axis and settings[label] == "xyz"[d]:
                    settings[label] = axis.name("xyz"[d])
            seen = [l for l in plot.layers if l._style["visible"]]
            # A point to drag may be a complex number too.
            others = [l for l in seen if not isinstance(l, _MovablePoint)] if any(l.kind == "fractal" for l in seen) else seen
            names = [("Re", "Im") + ("t",) * (l.kind == "curve") if l.complex else l.axis_names for l in others]
            if names and None not in names:
                for d, usual in enumerate("xyz"[:plot.dimensions]):
                    found = {n[d] for n in names if len(n) > d}
                    if len(found) == 1 and settings[usual + "_label"] == usual:
                        settings[usual + "_label"] = found.pop()
            round_ = settings["polar_grid"]
            if round_ is None:
                round_ = bool(seen) and all(l.system in ("polar", "log-polar") for l in seen)
            settings["polar_grid"] = round_ and plot.dimensions == 2 and not any(plot._scales)
            data = {"beside": plot._group.plots.index(plot), "version": version, "shape": shape,
                    "events": list(plot._events), "paused": plot._paused, "dimensions": plot.dimensions, "ranges": ranges,
                    "base": plot._base,
                    "equal": equal, "angle": plot._angle, "settings": settings,
                    "layers": [l.about() for l in plot.layers], "maps": COLOR_MAPS,
                    "scales": [dict(a.about(), plain=text, name=settings["xyz"[d] + "_label"]) if a else {"factor": 1, "f": None}
                               for d, (a, text) in enumerate(zip(plot._scales, plain))],
                    "functions": AXIS_FUNCTIONS,
                    "sliders": [{"name": s.name, "value": s.value, "low": s.low, "high": s.high,
                                 "step": s.step, "speed": s.speed, "end": s.end, "box": s.box, "endless": s._endless, "unit": s.unit, "choices": s.choices, "group": s.group, "point": s.how == "point"} for s in plot.sliders.values()]}
            return "application/json", json.dumps(data).encode()

    def points(self, view):
        """The points of the layers that are asked for: the length of a JSON text, that text,
        and then all the numbers."""
        with self.lock:
            self._use(view.get("sliders", {}))
            self._restyle(view.get("styles", {}))
            view["axes"], base = self.plot._axes_now(), None
            out, layers = _Bytes(), []
            view["ranges"] = [(float(a), float(b)) for a, b in view["ranges"]]
            if len(view["ranges"]) != self.plot.dimensions or not all(a < b for a, b in view["ranges"]):
                raise ValueError("wrong ranges")
            if view.get("base"):                  # too far in for floats
                base = [Num(b) for b in view["base"]]
                view["axes"], view["deep"] = _DeepAxes(base), True
            for k in view["layers"]:
                if not 0 <= k < len(self.plot.layers):
                    continue                      # it was just removed
                layer = self.plot.layers[k]
                if base is not None:
                    layers.append(dict(_deep_points(layer, view, base, out), layer=k))
                    continue
                for f in [getattr(layer, "function", None)] + (getattr(layer, "pieces", None) or []):
                    if f is not None:
                        f.quick = self.waiting
                try:
                    layers.append(dict(layer.points(view, out), layer=k))
                except Exception as problem:
                    layers.append({"layer": k, "problem": f"{type(problem).__name__}: {problem}"})
            layers.append(self._axes(view, base))
        text = json.dumps(layers).encode()
        text += b" " * (-len(text) % 4)           # so that the numbers start at a multiple of 4
        return "application/octet-stream", b"".join([struct.pack("<I", len(text)), text] + out.pieces)

    def _axes(self, view, base):
        """What the page needs to know about the axes: where they are cut, and the places of round
        numbers on those that show a function."""
        axes, more = view["axes"], {"layer": -1}
        if self.plot._window is not None and base is None:      # a view that moves along
            more["ranges"] = self.plot._window()
        if any(self.plot._cuts):
            more["cuts"] = self.plot._cuts_now()
        if base is None and any(axes.axes):
            more["ticks"] = [axes.ticks(d, a - (b - a) / 2, b + (b - a) / 2) if axes.axes[d] else None
                             for d, (a, b) in enumerate(view["ranges"])]
        return more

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

    def _state(self, **more):
        """What may have changed after the user's code ran. shape goes up when it takes more than new
        values for the sliders."""
        plot = self.plot
        return "application/json", json.dumps(dict(
            more, version=plot._version, shape=plot._shape, wrong=self.wrong,
            sliders={s.name: s.value for s in plot.sliders.values()},
            playing={s.name: [s.speed, s.end, s.box] for s in plot.sliders.values() if s.how != "point"})).encode()

    def playing(self, asked):
        """The page has another speed for a slider, another end, or a box instead of it."""
        with self.lock:
            slider = self.plot.sliders[asked["name"]]
            changed, slider._changed = slider._changed, lambda: None      # this page already knows
            try:
                slider.speed, slider.end, slider.box = asked["speed"], asked["end"], asked["box"]
            finally:
                slider._changed = changed
            for plot in self.plot._group.plots:
                if plot is not self.plot:
                    plot._version += 1
            return self._state()

    def event(self, asked):
        """Something happened in the page, so the user's function for that runs."""
        with self.lock:
            plot, event = self.plot, asked["event"]
            self._use(asked.get("sliders", {}))
            if event == "drag":                   # a point goes to a place in the page
                axes, point = plot._axes_now(), plot.layers[asked["point"]]
                if getattr(point, "grab", None):          # a body of a simulation, None when it is let go
                    place = asked["place"]
                    self._now(point.grab, int(asked["which"]), place and [
                        float(axes.number(d, float(v))) for d, v in enumerate(place)])
                    return self._state()
                for d, slider in enumerate(point.numbers_of):
                    v = axes.number(d, float(asked["place"][d]))
                    if abs(v) < 1e300:
                        self._use({slider.name: v})
                event = "slider"
            f = plot._events.get(event)
            if f is not None:
                if event == "click":
                    axes = plot._axes_now()
                    given = [Num(axes.number(d, float(v))) for d, v in enumerate(asked["place"])]
                elif event == "slider" and "point" in asked:
                    point = plot.layers[asked["point"]]
                    given = [point.name, point.value]
                elif event == "slider":
                    given = [asked["name"], plot.sliders[asked["name"]].value]
                elif event == "restart":
                    given = []
                else:
                    given = [float(asked["seconds"])]
                plot._filming = bool(asked.get("film"))
                self._now(f, *given)
            return self._state()

    def _now(self, f, *given):
        self.plot._running = True
        try:
            return f(*given)
        finally:
            self.plot._running = False

    def run(self, asked):
        """Run Python from the page's code box. The answer has what it printed, the value of the last
        line, or the mistake."""
        plot = self.plot
        if not plot._settings["code_box"]:
            raise PermissionError("the code box is switched off")
        with self.lock:
            self._use(asked.get("sliders", {}))
            names, said = self._names, []
            # What the program has now, but what the box made itself comes first.
            for new in (LIBRARY, plot._program, plot.sliders):
                names.update((k, v) for k, v in new.items() if k not in self._own and not k.startswith("__"))
            names.setdefault("__name__", "code_box")
            if "p" not in self._own:
                names["p"] = plot

            def show(*values, sep=" ", end="\n", file=None, flush=False):
                if file is None:
                    said.append((" " if sep is None else sep).join(map(str, values)) + ("\n" if end is None else end))
                else:
                    print(*values, sep=sep, end=end, file=file, flush=flush)
            names["print"], before, good = show, dict(names), True
            try:
                tree = ast.parse(asked["code"], "code box")
                last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
                self._now(exec, compile(tree, "code box", "exec"), names)
                if last is not None:
                    value = self._now(eval, compile(ast.Expression(last.value), "code box", "eval"), names)
                    if value is not None:
                        said.append(repr(value))
            except (Exception, SystemExit) as problem:
                good = False
                lines = [part.lineno for part in traceback.extract_tb(problem.__traceback__)
                         if part.filename == "code box"]
                said.append(f"{f'Line {lines[-1]}: ' if lines else ''}{type(problem).__name__}: {problem}")
            self._own |= {k for k, v in names.items() if k not in before or before[k] is not v}
            text = "".join(said).rstrip("\n")
            return self._state(good=good, text=text if len(text) < 20000 else text[:20000] + "\n...")

    def program(self, asked):
        """The plot as Python."""
        with self.lock:
            self._use(asked.get("sliders", {}))
            return "text/plain", self.plot._written().encode()

    def html(self, asked):
        """The plot as a web page, as it looks in this one."""
        with self.lock:
            return "text/html", self.plot._page(20, asked).encode()


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64        # the page asks for all its files at once, and Windows turns away what doesn't fit in the usual 5

    def __init__(self, plot):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.plot, self.key = plot, secrets.token_urlsafe(24)
        self.answers, self.lock, self.done = _Asked(plot), threading.Lock(), threading.Event()
        self.answers.lock = plot._group.lock      # plots beside each other take turns
        self.open_pages, self.last_closed = 0, None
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

    def together(self):
        """A page with all the plots beside each other, each in a frame of its own."""
        plots = [p for p in self.plot._group.plots if p._server is not None]
        frames = "\n".join(f'<iframe src="{p._server.address}" title="Plot {k + 1}"></iframe>'
                           for k, p in enumerate(plots))
        return ('<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<title>ashmath plots</title>\n'
                '<link rel="icon" href="data:,">\n<link rel="stylesheet" href="style.css">\n</head>\n'
                f'<body class="together">\n{frames}\n</body>\n</html>\n')

    def open(self, browser):
        many = len(self.plot._group.plots) > 1
        address = self.address + ("beside" if many else "")
        shown = browser and webbrowser.open(address)
        print(f"The plot{'s are' if many else ' is'} {'in your browser' if shown else 'ready'}: {address}", flush=True)

    def wait(self, servers):
        """Until the page is closed. Loading it again takes a moment, so that doesn't count. servers has
        those of the plots beside this one too."""
        for server in servers:
            server.answers.waiting = True
        try:
            while not self.done.wait(0.2):
                if self.open_pages == 0 and self.last_closed is not None \
                        and time.monotonic() - self.last_closed > 3:
                    break
        except KeyboardInterrupt:
            pass

    def stop(self):
        self.done.set()
        self.shutdown()
        self.server_close()
        # An answer that is still being worked out has changed Num.precision for a while.
        if self.answers.lock.acquire(timeout=30):
            self.answers.lock.release()

    def shown(self, news):
        """The page says how many layers it drew, or what went wrong."""
        self.news = news
        if news.get("problem"):
            print(f"The plot's page has a problem: {ascii(news['problem'])[1:-1]}", flush=True)
        return "application/json", b"{}"
