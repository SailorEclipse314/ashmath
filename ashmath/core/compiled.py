"""Turning functions into formulas that run in C++.

integral, nsum, find_root and others call the function you give them many
times. _compiled(f, n) gives a stand-in for f that does the same work inside
C++. It calls f once with symbols in place of numbers (like derivative() does)
to see which steps it takes. Where that can't be done, for example if f has an
if statement, or if the C++ core isn't built, it returns f itself.
"""

from .state import _tracing
from .num import Num
from .expressions import Expr, _as_expr, _diff

try:
    from .._native import Formula
except ImportError:            # not built, or built from older code
    Formula = None

__all__ = []


_OPERATIONS = {"+": "add", "-": "sub", "*": "mul", "/": "div", "**": "power",
               "atan2": "atan2", "gamma_part": "gamma_part", "beta_part": "beta_part"}  # only for plots
_PARTS = ("real", "imag", "conjugate", "abs")


def _steps(trees, special=None):
    """These Exprs as (steps, positions of the answers).

    special(t) may give a step for a part t of its own, or None."""
    steps, places = [], {}

    def place(t):
        if t.key in places:
            return places[t.key]
        op, args = t.op, t.args
        step = special(t) if special else None
        if step is not None:
            pass
        elif op == "x":
            step = ("var", args[0], None, None)
        elif op == "c":
            step = ("c", args[0], None, None)
        elif op in ("pi", "e"):
            step = (op, None, None, None)
        elif op == "neg":
            step = ("neg", place(args[0]), None, None)
        elif op == "root":
            step = ("root", place(args[0]), None, args[1])
        elif op == "f" and args[0] in _PARTS:
            step = (args[0], place(args[1]), None, None)
        elif op == "f":
            step = ("call", place(args[1]), None, args[0])
        else:
            step = (_OPERATIONS[op], place(args[0]), place(args[1]),
                    place(args[2]) if len(args) > 2 else None)
        steps.append(step)
        places[t.key] = len(steps) - 1
        return places[t.key]
    ends = [place(t) for t in trees]
    return steps, ends


class _Compiled:
    """A stand-in for f that runs in C++.

    Numbers that f works out for itself, like Num(1)/3, are only as good as
    Num.precision was at the time, so f is read again if that goes up.
    slopes > 0 means the first or second derivative of f instead.
    """

    def __init__(self, f, n, slopes=0):
        self.f, self.n, self.slopes = f, n, slopes
        self.read()

    def read(self):
        """Work out the formula. Raises an exception if that can't be done."""
        _tracing[0] += 1
        try:
            tree = _as_expr(self.f(*[Expr("x", k) for k in range(self.n)]))
            for _ in range(self.slopes):
                tree = _diff(tree, {})
        finally:
            _tracing[0] -= 1
        steps, ends = _steps([tree])
        if self.slopes and any(kind in _PARTS or kind == "call" and name == "arg" for kind, _, _, name in steps):
            raise ValueError("abs and the like have special cases")
        self.formula, self.precision = Formula(steps, ends, self.n), Num.precision

    def current(self):
        """The formula, good for Num.precision as it is now."""
        if Num.precision > self.precision:
            self.read()
        return self.formula

    def __call__(self, *x):
        return self.current()(*x)


def _compiled(f, n):
    """f, a function of n numbers, as a _Compiled if possible, else f itself."""
    if Formula is None or _tracing[0]:
        return f
    try:
        return _Compiled(f, n)
    except Exception:
        return f


def _compiled_slopes(f):
    """(f, f', f'') as _Compiled functions, or None if that can't be done."""
    if Formula is None or _tracing[0]:
        return None
    try:
        return tuple(_Compiled(f, 1, slopes) for slopes in range(3))
    except Exception:
        return None
