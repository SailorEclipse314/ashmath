"""Saving a plot: as the Python that makes it again, or as a web page that works by itself."""

import ast
import base64
import builtins
import functools
import inspect
import json
import linecache
import os
import re
import struct
import textwrap
import zlib

from ..calculus.piecewise import _Piecewise
from ..calculus.series import inf
from ..core.expressions import _as_expr, _as_program, _Condition, _text, Expr
from ..core.num import Num
from ..core.state import _comparing, _drawing, _Live, _naming, _tracing, LIBRARY
from ..core.vector import Vector
from ..topology.real_sets import RealSet
from .coordinates import Coordinates
from .drawing import _parts
from .flows import _names
from .layers import Layer
from .movable import _MovablePoint

__all__ = []


# ---------------------------------------------------------------------------
# As Python
# ---------------------------------------------------------------------------

def _kept(method):
    """A method of Plot that adds something. The plot remembers how it was called."""
    @functools.wraps(method)
    def keeping(self, *args, **kwargs):
        self._depth += 1                       # one such method may use another
        try:
            made = method(self, *args, **kwargs)
        finally:
            self._depth -= 1
        if not self._depth:
            layers = made if isinstance(made, list) else [made]
            self._group.calls.append((self, method.__name__, args, kwargs, layers, [dict(l._style) for l in layers]))
        return made
    return keeping


def _does(code):
    """What compiled code does, without where it was written."""
    return code.co_code, code.co_names, [_does(c) if hasattr(c, "co_code") else (type(c), c) for c in code.co_consts
                                         if not isinstance(c, str) or "<locals>" not in c and "<lambda>" not in c]


class _Writer:
    """Writes the values that a plot was given as Python. self.before has definitions to put first, and
    self.me the name of the plot."""

    def __init__(self):
        self.before, self.me = [], "p"

    def value(self, v):
        if isinstance(v, _Live):
            return v._written_name
        if v is None or isinstance(v, (bool, int, str)):
            return repr(v)
        if isinstance(v, float):
            return repr(v) if abs(v) < float("inf") else f'float("{v}")'
        if isinstance(v, complex):
            return repr(v)
        if isinstance(v, Num):
            return repr(int(v)) if v.is_integer() and abs(v) < 1e15 else f"Num('{v}')"
        if isinstance(v, _MovablePoint):
            return v.name
        if isinstance(v, Layer):
            return self.function(v.f)
        if isinstance(v, _Piecewise):
            pieces = [f"({self.value(f)}, {self.value(where)})" for f, where in v.pieces]
            if v.otherwise is not None:
                pieces.append(f"otherwise={self.value(v.otherwise)}")
            return f"piecewise({', '.join(pieces)})"
        if isinstance(v, (Vector, tuple, list)):
            text = ", ".join(map(self.value, v))
            return f"Vector({text})" if isinstance(v, Vector) and v and not isinstance(v[0], Vector) else \
                f"({text}{',' if len(v) == 1 else ''})" if isinstance(v, tuple) else f"[{text}]"
        if isinstance(v, (set, frozenset)):
            return f"{type(v).__name__}([{', '.join(sorted(map(self.value, v)))}])"
        if isinstance(v, dict):
            return "{" + ", ".join(f"{self.value(k)}: {self.value(x)}" for k, x in v.items()) + "}"
        if isinstance(v, RealSet):
            return repr(v)
        if hasattr(v, "_made_by"):                    # an object of geometry
            maker, inputs = v._made_by()
            if isinstance(maker, tuple):
                maker = f"{self.value(maker[0])}.{maker[1]}"
            return f"{maker}({', '.join(map(self.value, inputs))})"
        if v is inf:
            return "inf"
        if isinstance(v, Coordinates) or not callable(v):
            raise ValueError(f"{v!r} can't be written as Python")
        return self.function(v)

    def function(self, f, equation=False):
        """f as a name from ashmath, or as a formula, or else as it was defined. equation: is it that
        of p.pde, whose last input gives derivatives?"""
        name = getattr(f, "__name__", "")
        if LIBRARY.get(name) is f:
            return name
        names = _names(f)
        inputs = [Expr("x", k) for k in range(len(names))]
        shown = list(names)
        if equation:
            def D(*key):
                shown.append(f"{names[-1]}({', '.join(map(repr, key))})")
                return Expr("x", len(shown) - 1)
            inputs[-1] = D
        for switch in (_tracing, _naming, _drawing, _comparing, _as_program):
            switch[0] += 1
        try:
            result = f(*inputs)
            trees = [v if isinstance(v, _Condition) else _as_expr(v) for v in _parts(result)]
            if any(t is None for t in trees):
                raise TypeError
            texts = [t._text(shown) if isinstance(t, _Condition) else _text(t, shown)[0] for t in trees]
        except Exception:
            return self.source(f)
        finally:
            for switch in (_tracing, _naming, _drawing, _comparing, _as_program):
                switch[0] -= 1
        # A slider is a function without inputs here.
        texts = [re.sub(r"\b([^\W\d]\w*)\(\)", lambda m: m[1] if m[1] not in LIBRARY else m[0],
                        t) for t in texts]
        # Whole numbers don't need Num, but 1/3 would be a float.
        text = texts[0] if len(texts) == 1 and not isinstance(result, (list, tuple, Vector)) else \
            f"[{', '.join(texts)}]"
        return f"lambda {', '.join(names)}: {text}"

    def source(self, f):
        """A function with a def, if it needs nothing from the program around it."""
        code = getattr(f, "__code__", None)
        problem = ValueError(f"{getattr(f, '__name__', f)!r} can't be written as a formula, for example "
                             "because it has an if statement. Use piecewise, or a function made with def "
                             "that uses only its inputs and ashmath")
        if code is None or code.co_name == "<lambda>" or code.co_freevars or f.__defaults__:
            raise problem
        used = set(code.co_names) - set(dir(__builtins__) if not isinstance(__builtins__, dict) else __builtins__)
        if any(LIBRARY.get(n) is not f.__globals__.get(n, LIBRARY.get(n)) or
               n not in LIBRARY and n in f.__globals__ for n in used):
            raise problem
        try:
            text = textwrap.dedent(inspect.getsource(f)).rstrip()
        except (OSError, TypeError):
            raise problem from None
        if text not in self.before:
            self.before.append(text)
        return f.__name__

    def drawn(self, f):
        """A function for p.draw. Its inputs are points and sliders, so it can't become a formula. This
        looks up how it was written."""
        code = getattr(f, "__code__", None)
        if code is None or code.co_name != "<lambda>":
            return self.source(f)
        text = "".join(linecache.getlines(code.co_filename, f.__globals__))
        try:
            found = [n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Lambda) and n.lineno == code.co_firstlineno
                     and tuple(a.arg for a in n.args.args) == code.co_varnames[:code.co_argcount]]
        except SyntaxError:
            found = []
        # Two on the same line are told apart by what they do.
        texts = {}
        for n in found:
            part = ast.get_source_segment(text, n)
            same = next(c for c in compile(f"({part})", "", "eval").co_consts if hasattr(c, "co_code"))
            if _does(same) == _does(code):
                texts[part] = n
        words = [m for n in texts.values() for m in ast.walk(n.body) if isinstance(m, ast.Name)]
        names = {m.id for m in words} - {m.id for m in words if isinstance(m.ctx, ast.Store)} - set(code.co_varnames)
        if len(texts) != 1 or code.co_freevars or f.__defaults__ or any(
                n not in dir(builtins) and (n not in LIBRARY or LIBRARY[n] is not f.__globals__.get(n, LIBRARY[n])) for n in names):
            raise ValueError("a function for p.draw can't be saved if it uses more than its inputs and ashmath, or if it "
                             "wasn't written in a file. Try to make it with def")
        return texts.popitem()[0]

    def call(self, name, args, kwargs):
        if name == "draw":
            words = [self.drawn(v) if callable(v) and hasattr(v, "__code__") else self.value(v) for v in args]
            return f"{self.me}.draw({', '.join(words + [f'{k}={self.value(v)}' for k, v in kwargs.items()])})"
        words = [self.function(args[0], True) if name == "pde" and k == 0 and callable(v) else self.value(v)
                 for k, v in enumerate(args)]
        words += [f"{k}={self.value(v)}" for k, v in kwargs.items()]
        return f"{self.me}.{name}({', '.join(words)})"


def _program(group, usual):
    """The Python that makes these plots. usual has the settings of a new plot."""
    write, lines, plots = _Writer(), [], group.plots
    names = ["p" if k == 0 else f"p{k + 1}" for k in range(len(plots))]
    for name, plot in zip(names, plots):
        three = "" if plot.dimensions == 2 else f"dimensions={plot.dimensions}"
        lines.append(f"{name} = {'Plot' if name == 'p' else 'p.beside'}({three})")
    made = set()
    for name, slider in group.sliders.items():
        if slider.how != "slider":           # p.pde or p.point made it, and does so again
            continue
        speed = f", speed={slider.speed!r}" if slider.speed != 1 else ""
        if slider._endless:
            lines.append(f'{name} = p.input_box("{name}", {slider.value!r}{speed})')
        else:
            inside = min(max(slider.value, slider.low), slider.high)          # it may have grown out of it
            end = f', end="{slider.end}"' if slider.end != "back" else ""
            lines.append(f'{name} = p.slider("{name}", {inside!r}, low={slider.low!r}, high={slider.high!r}, '
                         f"step={slider.step!r}{speed}{end})")
            lines += [f"{name}.box = True"] * slider.box + [f"{name}.value = {slider.value!r}"] * (inside != slider.value)
        made.add(name)
    for write.me, plot in zip(names, plots):
        changes = {k: v for k, v in plot._settings.items() if v != usual[k]}
        if changes:
            lines.append(write.call("settings", (), changes))
        scales = {"xyz"[d]: axis.factor if axis.f is None else axis.f if not isinstance(axis.factor, _Live)
                  and axis.factor == 1 else (axis.factor, axis.f) for d, axis in enumerate(plot._scales) if axis}
        if scales:
            lines.append(write.call("scale", (), scales))
    places, last = dict.fromkeys(names, 0), []
    for plot, name, args, kwargs, layers, styles in group.calls:
        left = [l in plot.layers for l in layers]
        if not any(left) and name != "point":            # others may still use that point
            continue
        me = write.me = names[plots.index(plot)]
        if name == "point":
            point = layers[0]
            now = [s.value for s in point.numbers_of]
            kwargs = {k: v for k, v in kwargs.items() if k not in ("name", "place")}
            args = (point.name, now[0] if len(now) == 1 else tuple(now)) + args[2:]
            lines.append(f"{point.name} = {write.call(name, args, kwargs)}")
            # Formulas have the names of its coordinates, like A_x.
            lines += [f"{s.name} = {point.name}.{s.name[-1]}" for s in point.numbers_of]
        else:
            lines.append(write.call(name, args, kwargs))
        for k, (layer, style) in enumerate(zip(layers, styles)):
            place = places[me]
            if not left[k]:                          # one of several was removed
                lines.append(f"{me}.remove({me}.layers[{place}])")
                continue
            for start in layer.more:
                last.append(f"{me}.layers[{place}].{layer._add_name}({', '.join(map(write.value, start))})")
            new = {k: v for k, v in layer._style.items() if style.get(k) != v}
            if new:
                lines.append(write.call(f"layers[{place}].style", (), new))
            places[me] += 1
    lines += last                    # they may use points that were made later
    for name, slider in group.sliders.items():
        if name not in made and slider.how != "point":
            now = [("value", slider.value, slider.low), ("speed", slider.speed, 1), ("end", slider.end, "loop"), ("box", slider.box, False)]
            lines += [f'p.sliders["{name}"].{what} = {v!r}' for what, v, usual_ in now if v != usual_]
    for write.me, plot in zip(names, plots):
        lines += _view(plot, write)
    before = "".join(f"\n\n{text}\n" for text in write.before)
    return "from ashmath import *\n" + before + "\n" + ("\n" if before else "") + "\n".join(lines) + "\n"


def _view(plot, write):
    """The lines for what is seen of a plot."""
    lines = []
    if plot._base is not None:
        ranges = {"xyz"[d]: tuple(str(Num(b) + Num(v)) for v in r)
                  for d, (b, r) in enumerate(zip(plot._base, plot._ranges))}
    else:
        ranges = {"xyz"[d]: r for d, r in enumerate(plot._ranges) if r is not None}
    if plot.dimensions == 3 and plot._angle != (-60.0, 25.0):
        ranges["angle"] = plot._angle
    if ranges:
        lines.append(write.call("view", (), ranges))
    cuts = {"xyz"[d]: c[1] if c[0] is None else c for d, c in enumerate(plot._cuts) if c is not None}
    if cuts:
        lines.append(write.call("cut", (), cuts))
    return lines


# ---------------------------------------------------------------------------
# As a web page
# ---------------------------------------------------------------------------

_PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "page")
_MODULES = ("colors", "ticks", "decimal", "values", "domain", "fractal", "heat", "tape", "flat", "space", "export", "main")  # used by later ones
_RULES = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; "
          "base-uri 'none'; form-action 'none'")
_MOST = 40 << 20             # bytes of points, before they are packed


def _read(name):
    with open(os.path.join(_PAGE, name), encoding="utf-8") as file:
        return file.read()


def _together():
    """All of the page's JavaScript as one script. Each file becomes a function that returns
    what it exports."""
    parts = []
    for name in _MODULES:
        text = _read(name + ".js")
        text = re.sub(r'import \* as (\w+) from "\./(\w+)\.js";', r"const \1 = modules.\2;", text)
        text = re.sub(r'import \{([^}]*)\} from "\./(\w+)\.js";',
                      lambda m: f"const {{{m[1].replace(' as ', ': ')}}} = modules.{m[2]};", text)
        found = re.findall(r"^export (?:async )?(?:function|const|let|class) (\w+)", text, re.M)
        text = re.sub(r"^export ", "", text, flags=re.M)
        parts.append(f"modules.{name} = (() => {{\n{text}\nreturn {{ {', '.join(found)} }};\n}})();")
    return '"use strict";\nconst modules = {};\n' + "\n".join(parts)


def _standalone(about, points, view, steps):
    """One HTML file with the plot in it.

    about is what the page gets at the start, points(view) gives the numbers to draw, view has the
    ranges, and steps is for how many places of each slider to keep the numbers."""
    def packed(data):
        return base64.b64encode(zlib.compress(data, 9)).decode()
    size = view["size"]
    shape, ranges = size[1] / size[0], [list(r) for r in view["ranges"]]
    if about["dimensions"] == 2:               # more than what's seen at first, for dragging
        kinds = {layer["kind"] for layer in about["layers"]}
        more = 0.25 if kinds & {"heatmap", "domain", "fractal", "copies"} else 1.0
        ranges = [[a - (b - a) * more, b + (b - a) * more] for a, b in ranges]
        size = [v * (1 + 2 * more) for v in size]
    whole = dict(view, ranges=ranges, size=size, still=True)
    first = points(dict(whole, rough=False))
    frames, total = {"": packed(first)}, len(first)
    sliders = about["sliders"] = about["sliders"] if steps else []
    for slider in sliders:
        if slider.get("point") or slider.get("endless"):   # that would take a lot of numbers, so it stays where it is
            continue
        low, high = slider["low"], slider["high"]
        frames[slider["name"]] = []
        for k in range(steps):
            now = dict(view["sliders"], **{slider["name"]: low + (high - low) * k / max(1, steps - 1)})
            data = points(dict(whole, sliders=now, rough=True))
            total += len(data)
            if total > _MOST:
                raise ValueError(f"with {steps} steps for each slider this file gets too large. Use fewer, like "
                                 "p.save(\"plot.html\", steps=10)")
            frames[slider["name"]].append(packed(data))
    still = {"about": about, "frames": frames, "shape": shape}
    text = json.dumps(still).replace("<", "\\u003c")
    page = _read("index.html")
    page = page.replace('<link rel="stylesheet" href="style.css">', f"<style>\n{_read('style.css')}</style>")
    page = page.replace('<meta charset="utf-8">',
                        f'<meta charset="utf-8">\n<meta http-equiv="Content-Security-Policy" content="{_RULES}">')
    page = page.replace('<script type="module" src="main.js"></script>', "")
    title = about["settings"]["title"] or "ashmath plot"
    title = title.replace("&", "&amp;").replace("<", "&lt;")
    page = page.replace("<title>ashmath plot</title>", f"<title>{title}</title>")
    script = f'<script id="still" type="application/json">{text}</script>\n<script>\n{_together()}\n</script>\n'
    return page.replace("</body>", script + "</body>")


def _unpacked(data):
    """(what each layer has, all their numbers) from an answer to the page. For tests."""
    size = struct.unpack("<I", data[:4])[0]
    return json.loads(data[4:4 + size]), data[4 + size:]
