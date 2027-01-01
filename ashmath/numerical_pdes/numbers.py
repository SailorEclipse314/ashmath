"""The functions that you give, as fast functions of floats, and small helpers for the other files here."""

from ..calculus.float_code import _float_function, _NoCode, _outputs, _slopes_of
from ..core import float_functions as floats
from ..core.expressions import _arity
from ..core.num import Num
from ..core.precision import _whole_number
from ..core.vector import _is_function, Vector

__all__ = []


def _real(x, what):
    """A number as a float."""
    x = Num(x)
    if not x.is_real():
        raise ValueError(f"{what} must be real")
    out = float(x)
    if not floats.isfinite(out):
        raise ValueError(f"{what} must be finite")
    return out


def _positive(x, what):
    x = _real(x, what)
    if x <= 0:
        raise ValueError(f"{what} must be above 0")
    return x


def _count(n, what, least=1):
    n = _whole_number(n, what)
    if n < least:
        raise ValueError(f"{what} must be {least} or more")
    return n


def _out(x, digits=15):
    """A float as a Num."""
    if x - x != 0:
        raise OverflowError("the numbers got too large")
    return Num(f"{x:.{digits}g}")


def _pair(p):
    p = tuple(p)
    if len(p) != 2:
        raise ValueError("a point needs two coordinates")
    return _real(p[0], "a coordinate"), _real(p[1], "a coordinate")


def _flat(v):
    return [w for u in v for w in _flat(u)] if isinstance(v, (list, tuple, Vector)) or hasattr(v, "entries") else [v]


class _Given:
    """What someone gave as a number or a function of the n names, such as (x, y). Call it with n floats, and get a float, or a list if `parts` isn't 1.

    constant is the value if it doesn't change."""

    def __init__(self, f, names, what, parts=(1,)):
        self.f, self.names, self.what, self.parts, self.constant, self.fast, self.trees = f, names, what, parts, None, None, None
        n = len(names)
        if hasattr(f, "entries"):                         # a Matrix
            f = [list(row) for row in f.entries]
        if not _is_function(f) or isinstance(f, (list, tuple, Vector)) and not any(_is_function(v) for v in _flat(f)):
            values = [_real(v, what) for v in _flat(f)]
            self._check(len(values))
            self.constant = values[0] if len(values) == 1 else values
            return
        if isinstance(f, (list, tuple, Vector)):
            some = _flat(f)
            self.f = f = lambda *x: [v(*x) if _is_function(v) else v for v in some]
        elif _arity(f) != n:
            raise ValueError(f"{what} must be a number or a function of {' and '.join([', '.join(names[:-1]), names[-1]] if n > 1 else names)}")
        self.trees = _outputs(lambda *x: _flat([f(*x)]), n)
        if self.trees is not None:
            self._check(len(self.trees))
            try:
                self.fast = _float_function(self.trees, n)
            except _NoCode:
                self.trees = None

    def _check(self, count):
        if count not in self.parts:
            raise ValueError(f"{self.what} must give {' or '.join(map(str, self.parts))} number{'s' * (self.parts != (1,))}, not {count}")

    def __call__(self, *x):
        if self.constant is not None:
            return self.constant
        if self.fast is not None:
            try:
                out = self.fast(*x)
                return out[0] if len(out) == 1 else out
            except (ArithmeticError, ValueError):                 # such as sqrt(-1e-17), or sin(x)/x at 0: once more with all digits
                pass
        out = [_real(v, self.what) for v in _flat([self.f(*map(Num, x))])]
        self._check(len(out))
        return out[0] if len(out) == 1 else out

    def slopes(self):
        """The derivatives by each input, as a function of floats that gives a list of rows. Differences are used if there is no formula."""
        n = len(self.names)
        if self.constant is not None:
            rows = [[0.0] * n for _ in _flat([self.constant])]
            return lambda *x: rows
        if self.trees is not None:
            try:
                f = _float_function([t for row in _slopes_of(self.trees, n) for t in row], n)
                return lambda *x: [f(*x)[k:k + n] for k in range(0, n * len(self.trees), n)]
            except Exception:                                     # a part without a derivative that floats can do
                pass

        def about(*x):
            columns = []
            for k in range(n):
                h = 1e-5 * max(1.0, abs(x[k]))
                up, down = [_flat([self(*x[:k], x[k] + s * h, *x[k + 1:])]) for s in (1, -1)]
                columns.append([(a - b) / (2 * h) for a, b in zip(up, down)])
            return [list(row) for row in zip(*columns)]
        return about
