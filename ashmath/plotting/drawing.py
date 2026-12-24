"""Turning Python functions into something C++ can draw.

A function is called once with symbols in place of numbers, as in
core/compiled.py, and the steps it takes then run in C++ with ordinary floats. If
that can't be done, because it has an if statement or uses lambertw, C++ calls back
to Python for every point. That gives the same picture, only slower.
"""

import re
from array import array

from ..core.compiled import _steps
from ..core.expressions import Expr, _as_expr, _evaluate, _text, _var_names
from ..core.num import Num
from ..core.state import LIBRARY, _drawing, _naming, _tracing
from ..core.vector import Vector, VectorFunction
from ..statistics.drawn import _written

try:
    from .._native import Drawer
except ImportError:            # not built, or built from older code
    Drawer = None

__all__ = []

_NONE = float("nan")


def _need_core():
    if Drawer is None:
        raise RuntimeError(
            "plots need ashmath's C++ core, which isn't built. Run pip install -e . in ashmath's "
            "folder. On Windows that needs the free Visual Studio Build Tools, with \"Desktop "
            "development with C++\" ticked")


def _names_of(f):
    """The names of the variables of f."""
    if isinstance(f, VectorFunction):
        names = [_var_names(c)[0] for c in f if LIBRARY.get(getattr(c, "__name__", None)) is not c]
        return names[:1] or ["t"]
    names = getattr(f, "names", None)          # a Curve or a Surface
    return list(names) if isinstance(names, tuple) else _var_names(f)


def _parts(value):
    return list(value) if isinstance(value, (Vector, list, tuple)) else [value]


def _is_complex_path(f, places):
    """Does f(t) return one number instead of a point? places has some t to try."""
    if isinstance(f, VectorFunction):
        return False
    for t in places:
        try:
            return len(_parts(f(Num(t)))) == 1
        except (ArithmeticError, ValueError):
            pass
    return False


class _Function:
    """f, a function of n numbers, ready to be drawn.

    before is how many of its inputs come first in each point: 1 for y = f(x), whose
    points are (x, f(x)). sliders are those of the plot, by name."""

    def __init__(self, f, n, coordinates, sliders, before=0):
        _need_core()
        self.f, self.n, self.before, self.sliders = f, n, before, sliders
        self.names = _names_of(f)
        self.outputs = coordinates - before
        self.quick = False              # may Num.precision be lowered?
        trees = self._written_out()
        self.trees = trees
        self.drawer = None
        if trees is not None:
            self._check(len(trees))
            self._check_sliders(trees)
            self.drawer = self._in_cpp(trees)
        self.fast = self.drawer is not None
        if not self.fast:
            self.drawer = Drawer(self._many, coordinates, None)

    def _check(self, count):
        if count == self.outputs:
            return
        if self.outputs == 1:
            raise ValueError("the function must return a number")
        raise ValueError(f"the function must return the {self.outputs} coordinates of a point, "
                         f"like [{', '.join('xyz'[:self.outputs])}], not {count}")

    def _written_out(self):
        """The formulas of its outputs, or None if that can't be done."""
        _tracing[0] += 1
        _naming[0] += 1
        _drawing[0] += 1
        try:
            trees = [_as_expr(v) for v in _parts(self.f(*[Expr("x", k) for k in range(self.n)]))]
            return None if any(t is None for t in trees) else trees
        except Exception:
            return None                 # if it's a real mistake, trying a point will show it
        finally:
            _tracing[0] -= 1
            _naming[0] -= 1
            _drawing[0] -= 1

    def _check_sliders(self, trees):
        seen, waiting = set(), list(trees)
        while waiting:
            t = waiting.pop()
            if id(t) in seen:
                continue
            seen.add(id(t))
            waiting.extend(a for a in t.args if isinstance(a, Expr))
            if t.op != "u":
                continue
            name, inputs = t.args[:2]
            if inputs:
                raise ValueError(f"{name} is an unknown function, so it has no values to plot. "
                                 f"Choose what it is first, like formula(f).replace({name}=sin)")
            if name not in self.sliders:
                raise ValueError(f"the slider {name} belongs to another plot")

    def _in_cpp(self, trees):
        order = {name: k for k, name in enumerate(self.sliders)}
        try:
            steps, ends = _float_steps([Expr("x", k) for k in range(self.before)] + trees, order,
                                       self.n)
            # New sliders would move the places of the old ones, so the count is kept.
            self.used = len(order)
            return Drawer(steps, ends, self.n + len(order))
        except (KeyError, ValueError, OverflowError):
            return None

    def slider_values(self):
        """What C++ needs to know about the sliders."""
        return [s.value for s in list(self.sliders.values())[:self.used]] if self.fast else []

    def go_deep(self, base):
        """Count from base instead of from 0, a Num for each coordinate of the plot, for a view so
        small that floats can't tell its places apart. None goes back. Num.precision must have
        enough digits meanwhile."""
        if base is None:
            self.drawer, self.fast = self._usual
            return
        self._usual = self.drawer, self.fast
        trees = self._written_out()              # again, for numbers with more digits
        if trees is not None:
            trees = [_filled(t, self.sliders, {}) for t in trees]

        def many(data):
            given, out = array("d"), array("d")
            given.frombytes(data)
            for i in range(0, len(given), self.n):
                x = [b + Num(v) for b, v in zip(base, given[i:i + self.n])]
                try:
                    memo = {}
                    values = _parts(self.f(*x)) if trees is None else [_evaluate(t, x, memo) for t in trees]
                    if self.before:              # those are places too
                        values = [Num(v) - b for v, b in zip(values, base[self.before:])]
                except (ArithmeticError, ValueError):
                    values = [None] * self.outputs
                out.extend(given[i:i + self.before])
                out.extend(_float(v) for v in values)
            return out.tobytes()
        self.drawer, self.fast = Drawer(many, self.before + self.outputs, None), False

    def _value(self, x):
        """The outputs at one point, in Python."""
        x = [Num(v) for v in x]
        if self.trees is None:
            return _parts(self.f(*x))
        memo = {}
        return [_evaluate(t, x, memo) for t in self._with_numbers()]

    def _with_numbers(self):
        """The formulas with the sliders as they are now."""
        now = tuple(s.value for s in self.sliders.values())
        if getattr(self, "_filled_for", None) != now:
            self._filled = [_filled(t, self.sliders, {}) for t in self.trees]
            self._filled_for = now
        return self._filled

    def _many(self, data):
        """For C++: many points at once, from bytes of floats to bytes of floats."""
        given, out = array("d"), array("d")
        given.frombytes(data)
        old = Num.precision
        if self.quick:
            Num.precision = min(old, 20)
        try:
            for i in range(0, len(given), self.n):
                x = given[i:i + self.n]
                try:
                    values = self._value(x)
                except (ArithmeticError, ValueError):
                    values = [None] * self.outputs
                self._check(len(values))
                out.extend(x[:self.before])
                out.extend(_float(v) for v in values)
        finally:
            Num.precision = old
        return out.tobytes()

    def try_at(self, *x):
        """Show the user's mistakes now, and not when the page asks for points."""
        if self.trees is None:
            self._many(array("d", x).tobytes())

    def text(self):
        """How the plot's legend shows it."""
        if self.trees is None:
            name = getattr(self.f, "__name__", "")
            return f"{name}({', '.join(self.names)})" if name.isidentifier() else "function"
        texts = [_text(t, self.names)[0] for t in self.trees]
        text = texts[0] if len(texts) == 1 else f"({', '.join(texts)})"
        return _tidy(text, self.sliders)


def _tidy(text, sliders):
    """A formula as the legend shows it."""
    for name in sliders:
        text = text.replace(f"{name}()", name)
    text = re.sub(r"Num\('([^']*)'\)", _short, text)
    text = re.sub(r"(\d+\.\d{6,}(?:[eE][-+]?\d+)?)", _short, text)
    text = text.replace("pi()", "pi").replace("**", "^")
    return text if len(text) <= 60 else text[:57] + "..."


def _short(found):
    """A Num in a text as an ordinary number, with no more digits than one wants to read."""
    try:
        return f"{float(found[1]):.6g}"
    except ValueError:                          # a complex one
        return f"({found[1]})"


class _Solution:
    """The base of pdes._Moving: values on a grid that change with time."""


class _Data:
    """Numbers on a grid, in rows from the lowest y to the highest, used like a _Function."""

    fast, trees = True, None

    def __init__(self, rows, x, y, smooth):
        _need_core()
        rows = [[_float(v) for v in row] for row in rows]
        if not rows or not rows[0] or len({len(row) for row in rows}) != 1:
            raise ValueError("data must be rows that are equally long, like [[1, 2], [3, 4]]")
        self.columns, self.rows = len(rows[0]), len(rows)
        numbers = array("d")
        for row in rows:
            numbers.extend(row)
        self.drawer = Drawer.table(self.columns, self.rows, x + y, smooth, numbers.tobytes())

    def slider_values(self):
        return []

    def text(self):
        return f"{self.rows} by {self.columns} data"


def _float_steps(trees, order, n):
    """The steps for a Drawer. order gives each slider's place after the n variables."""
    def special(t):
        if t.op == "u":
            return "var", n + order[t.args[0]], None, None
        if t.op in ("pi", "e", "euler_gamma"):
            return "c", None, None, complex(LIBRARY[t.op]())
        if t.op == "c":
            return "c", None, None, complex(t.args[0])
        return None
    memo = {}
    steps, ends = _steps([_ready(t, memo) for t in trees], special)
    # The names of the functions are steps themselves here.
    return [(name, a, b, None) if kind == "call" else (kind, a, b, name)
            for kind, a, b, name in steps], ends


def _ready(t, memo):
    """Formula t with atan2(y, x) in place of arg(x + i*y), which needs slower complex numbers,
    and with the distributions written out."""
    if id(t) not in memo:
        start = t                     # memo keeps it, because the id could be used again
        while t.op == "of":
            t = _written(t)
        op, args = t.op, t.args
        if op == "f" and args[0] == "arg" and args[1].op == "+":
            x, y = args[1].args
            if y.op == "*" and y.args[0].op == "c" and y.args[0].args[0] == Num(0, 1):
                op, args = "atan2", (y.args[1], x)
        new = Expr(op, *[_ready(a, memo) if isinstance(a, Expr) else a for a in args])
        memo[id(start)] = start, new
        return new
    return memo[id(t)][1]


def _filled(t, sliders, memo):
    """Formula t with numbers in place of the sliders."""
    if id(t) not in memo:
        if t.op == "u":
            new = Expr("c", Num(sliders[t.args[0]].value))
        else:
            new = Expr(t.op, *[_filled(a, sliders, memo) if isinstance(a, Expr) else a
                               for a in t.args])
        memo[id(t)] = new
    return memo[id(t)]


def _float(v):
    """v as a float, or NaN if it isn't real."""
    if v is None:
        return _NONE
    if not isinstance(v, (int, float)):
        v = Num(v)
        if not v.is_real():
            return _NONE
    try:
        return float(v)
    except OverflowError:
        return _NONE
