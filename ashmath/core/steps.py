"""Turning a function into a list of steps, for proofs that run in C++."""

from contextlib import contextmanager

from .state import _proving, _proving_complex
from .num import Num
from .interval import Interval
from .complex_interval import ComplexInterval
from .taylor import _Taylor

try:
    from .._native import Analytic
    Analytic.laurent_on_circle
except (ImportError, AttributeError):    # not built, or built from older code
    Analytic = None

__all__ = []


# ---------------------------------------------------------------------------
# f is called once, with a _Symbol in place of z. Everything done to it is
# written down as a step (kind, place, place, extra), where the places say which
# earlier steps it works on. Rounded numbers would spoil the proof, so the
# constants are boxes: sqrt(2) and pi() in f give a ComplexInterval.
# ---------------------------------------------------------------------------

class _Tape:
    def __init__(self):
        self.steps = []
        self.mirrored = True        # is f(conj(z)) = conj(f(z))? So if all constants are real

    def add(self, kind, a=None, b=None, extra=None):
        self.steps.append((kind, a, b, extra))
        return _Symbol(self, len(self.steps) - 1)


class _Symbol(_Taylor):
    """What f gets instead of a number. You never make these."""

    __slots__ = ("tape", "place")
    __hash__ = None

    def __init__(self, tape, place):
        self.tape, self.place = tape, place

    def __repr__(self):
        return "<z inside a proof>"

    def _step(self, kind, extra=None):
        return self.tape.add(kind, self.place, extra=extra)

    def _other(self, other):
        """other as a step, or None."""
        if isinstance(other, _Symbol):
            return other
        if isinstance(other, (int, float, complex, Num, Interval, ComplexInterval)):
            try:
                value = ComplexInterval(other)
            except ValueError:                  # inf or nan
                return None
            if not value.is_real():
                self.tape.mirrored = False
            return self.tape.add("c", extra=_ends(value))
        return None

    # ---- arithmetic ----

    def __neg__(self):
        return self * -1

    def __add__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self.tape.add("add", self.place, other.place)

    __radd__ = __add__

    def __sub__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self + -other

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self.tape.add("mul", self.place, other.place)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self.tape.add("div", self.place, other.place)

    def __rtruediv__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other / self

    def __pow__(self, other):
        if not isinstance(other, _Symbol):
            if self._other(other) is None:
                return NotImplemented
            n = ComplexInterval(other)
            if n.width == 0 and n.is_real():
                n = n.real.lower
                if n.is_integer():
                    return self._step("power", extra=int(n))
                if n == Num("0.5"):
                    return self.sqrt()
        return (self._other(other) * self.ln()).exp()

    def __rpow__(self, other):
        if self._other(other) is None:
            return NotImplemented
        return (self * ComplexInterval(other).ln()).exp()

    def __abs__(self):
        raise TypeError("abs has no complex derivative, so it can't be used here")

    # ---- functions ----

    def root(self, n):
        if not isinstance(n, int) or n < 1:
            raise ValueError("n must be a whole number, 1 or more")
        return self if n == 1 else self.sqrt() if n == 2 else (self.ln() / n).exp()

    def log(self, base=10):
        if isinstance(base, _Symbol):
            return self.ln() / base.ln()
        return self.ln() / ComplexInterval(base).ln()

    def _special(self, name, a=(), b=(), derivative=0):
        """One of the special functions in cpp/special_series.cpp. a and b are numbers."""
        a, b = ([ComplexInterval(x) for x in numbers] for numbers in (a, b))
        if not all(x.is_real() for x in a + b):
            self.tape.mirrored = False
        return self._step("special", (name, [_ends(x) for x in a], [_ends(x) for x in b],
                                      derivative))

    # ---- comparing ----

    def _compared(self, *_):
        raise TypeError("f can't make a choice that depends on z, as with if z == 0")

    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = __bool__ = _compared


def _function_step(name):
    return lambda self: self._step(name)


for _name in ("sqrt exp ln sin cos tan cot sec csc sinh cosh tanh asin atan "
              "asinh acosh atanh").split():
    setattr(_Symbol, _name, _function_step(_name))
del _name
_Symbol.acos = lambda self: ComplexInterval(Interval.pi() / 2) - self.asin()


def _ends(z):
    return z.real._ends, z.imag._ends


@contextmanager
def _reading(digits):
    """Within this, functions of ordinary numbers give boxes with this many digits."""
    old = Num.precision
    _proving[0] += 1
    _proving_complex[0] += 1
    Num.precision = digits
    try:
        yield
    finally:
        Num.precision = old
        _proving[0] -= 1
        _proving_complex[0] -= 1


def _made(tape, y):
    """The function that ends with step y, in C++."""
    if Analytic is None:
        raise RuntimeError("this needs ashmath's C++ core, which isn't built. Install a C++ "
                           "compiler and run pip install -e . again (see README.md)")
    return Analytic(tape.steps[:y.place + 1])
